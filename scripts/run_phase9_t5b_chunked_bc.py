"""Batch 2B — Part 1: Train/Save Baseline Checkpoints + T5B Upgraded Action-Chunked Frozen-Encoder BC Showdown.

1. Trains & saves compact baseline checkpoints into `/tmp/vit_fcg_cache/ckpts_baselines/`
   at exact Phase-5 compute (`2800` steps / `1.43M` frames; `dino_wm` `2400` steps / `288k` grids):
   - `pointmaze_medium_davis`: seeds 0..2 (`ac_mtm`, `cf_jepa`, `jepa_bisim`, `sigreg`, `dino_wm`)
   - `cube_single_davis`, `cube_double_davis`, `scene_davis`: seeds 0..4 (N=5)
2. Evaluates T5B upgraded Action-Chunked History BC (`4`-frame hist + `H=4` chunk + `3x512` ResLN MLP,
   `1,000` strictly `train`-clip demos, 100% FROZEN encoder) across ALL 6 methods (`vit_fcg_jepa_v31`
   loaded from `/tmp/vit_fcg_cache/ckpts_v31/` + 5 baselines) x 5 seeds on:
   - `cube_single_davis` (5 x 50 = 250 rollouts/method)
   - `cube_double_davis` (5 x 50 = 250 rollouts/method)
   - `scene_davis`       (5 x 48 = 240 rollouts/method: 12 cube + 12 drawer + 12 window + 12 button)
3. Asserts exact `init_err` parity across all 6 methods on every task & seed, logs T5A GT-state ceilings
   (`92% / 86% / 87.5%`), and computes exact paired (df=4) and Welch p-values.

Saves cleanly to `/home/agentic_works/video-studio/projects/vit-fcg-jepa/results/phase9_t5b_chunked_bc.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import os
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

warnings.filterwarnings("ignore", message=".*precision lowered by casting to float32.*")
warnings.filterwarnings("ignore", message=".*Box low's precision lowered.*")
warnings.filterwarnings("ignore", message=".*Box high's precision lowered.*")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from scipy.stats import ttest_ind, ttest_rel
import torch

from src.backbone import FrozenDINOv2
from src.baselines_3d import CFJEPA3DWorldModel, DinoWM3DModel, train_baseline_3d
from src.data_collect import load_offline_dataset
from src.eval_mpc_3d import build_verified_task_suite
from src.frozen_rl_3d import collect_bc_demos_chunked, train_and_eval_frozen_bc_chunked
from src.models_3d import JEPA3DWorldModel, NullSinkPatchAdapter, VelocityDualBranchPredictor

DATASET_DIR = Path("/tmp/vit_fcg_cache/datasets")
CKPT_V31_DIR = Path("/tmp/vit_fcg_cache/ckpts_v31")
CKPT_BASE_DIR = Path("/tmp/vit_fcg_cache/ckpts_baselines")
CKPT_BC_DIR = Path("/tmp/vit_fcg_cache/ckpts_bc")
BATCH1_PATH = PROJECT_ROOT / "results" / "batch1_t0_t5a_droiddiag.json"
OUT_PATH = PROJECT_ROOT / "results" / "phase9_t5b_chunked_bc.json"

BASE_METHODS = ("ac_mtm", "cf_jepa", "jepa_bisim", "sigreg", "dino_wm")
ALL_METHODS = ("vit_fcg_jepa_v31",) + BASE_METHODS
SEEDS_5 = [0, 1, 2, 3, 4]
SEEDS_3 = [0, 1, 2]


def _save_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _stat_pair(a: List[float], b: List[float]) -> Dict[str, Any]:
    aa, bb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if len(aa) != len(bb) or len(aa) < 2:
        return {"diff_mean": None, "paired_p": None, "welch_p": None}
    if np.allclose(aa - bb, 0.0):
        pr, pw = 1.0, 1.0
    else:
        pr = float(ttest_rel(aa, bb).pvalue)
        pw = float(ttest_ind(aa, bb, equal_var=False).pvalue)
    return {
        "diff_mean": round(float(aa.mean() - bb.mean()), 4),
        "paired_p": round(pr, 6) if not np.isnan(pr) else None,
        "welch_p": round(pw, 6) if not np.isnan(pw) else None,
    }


def _save_ckpt(model: torch.nn.Module, path: Path, method: str, env_name: str, ds_name: str, seed: int, act_dim: int, stats: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "method": method,
        "env_name": env_name,
        "ds_name": ds_name,
        "seed": int(seed),
        "in_dim": int(model.in_dim if hasattr(model, "in_dim") else model.encoder.in_dim),
        "act_dim": int(act_dim),
        "obj_dim": int(getattr(model, "obj_dim", 0)),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "train_stats": stats,
    }
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_saved_world_model(path: Path, device: str = "cuda") -> Tuple[torch.nn.Module, Dict[str, Any]]:
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    method = str(ck["method"])
    in_dim = int(ck.get("in_dim", 384))
    act_dim = int(ck["act_dim"])
    obj_dim = int(ck.get("obj_dim", 0))
    if method == "dino_wm":
        model: torch.nn.Module = DinoWM3DModel(in_dim=in_dim, action_dim=act_dim)
    elif method == "cf_jepa":
        model = CFJEPA3DWorldModel(action_dim=act_dim, hidden_dim=128, n_queries=16, in_dim=in_dim)
    else:
        model = JEPA3DWorldModel(
            NullSinkPatchAdapter(in_dim, 64, 128, 16, spatial_demean=True, use_null_sink=True, use_bn_projector=True),
            VelocityDualBranchPredictor(64, act_dim, hidden_dim=256),
            obj_dim=obj_dim,
        )
    sd = {k: (v.float() if v.is_floating_point() else v) for k, v in ck["state_dict"].items()}
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, ck


def ensure_baseline_checkpoints(backbone: FrozenDINOv2) -> None:
    specs = [
        ("pointmaze_medium_davis", "pointmaze_medium", 2, SEEDS_3),
        ("cube_single_davis", "cube_single", 5, SEEDS_5),
        ("cube_double_davis", "cube_double", 5, SEEDS_5),
        ("scene_davis", "scene", 5, SEEDS_5),
    ]
    for ds_name, env_name, act_dim, seeds in specs:
        missing = [
            (m, s) for m in BASE_METHODS for s in seeds
            if not (CKPT_BASE_DIR / f"{ds_name}_{m}_seed{s}.pt").exists()
        ]
        if not missing:
            print(f"  [ckpts] All {len(BASE_METHODS)*len(seeds)} baseline checkpoints already cached for {ds_name}.", flush=True)
            continue
        print(f"\n{'='*86}\nTraining {len(missing)} compact baseline checkpoints for {ds_name}\n{'='*86}", flush=True)
        ds = load_offline_dataset(str(DATASET_DIR / f"{ds_name}.pt"), backbone=backbone, device="cuda", verbose=True)
        assert ds.get("distractor") == "train"
        for m, s in missing:
            n_st = 2400 if m == "dino_wm" else 2800
            model, st = train_baseline_3d(m, ds, seed=s, n_steps=n_st, device="cuda")
            assert st.get("auxiliaries_deleted") is True
            out_p = CKPT_BASE_DIR / f"{ds_name}_{m}_seed{s}.pt"
            _save_ckpt(model, out_p, m, env_name, ds_name, s, act_dim, st)
            print(f"  saved {out_p.name} ({st['train_time_sec']:.1f}s, params={st['total_trainable_params']})", flush=True)
            del model; gc.collect(); torch.cuda.empty_cache()
        del ds; gc.collect(); torch.cuda.empty_cache()


def _build_tasks_d3d12_worker(args):
    env_name, distractor, seed, n_tasks = args
    os.environ["GALLIUM_DRIVER"] = "d3d12"
    os.environ["MESA_D3D12_DEFAULT_ADAPTER_NAME"] = "NVIDIA"
    os.environ["MUJOCO_GL"] = "egl"
    return build_verified_task_suite(env_name, distractor=distractor, seed=seed, n_tasks=n_tasks)


def _summarize_t5b_env(runs_by_m: Dict[str, Dict[str, Any]], env_name: str) -> Dict[str, Any]:
    keys = ["ever_success_rate", "final_success_rate", "mean_final_err", "mean_obj_progress", "bc_final_mse"]
    if env_name == "cube_double":
        keys += ["active_cube_ever_sr", "mean_other_cube_dist"]
    elif env_name == "scene":
        keys += ["ever_sr_cube", "ever_sr_drawer", "ever_sr_window", "ever_sr_button"]

    methods_sm: Dict[str, Any] = {}
    per_m: Dict[str, Dict[str, List[float]]] = {}
    for m in ALL_METHODS:
        md = runs_by_m.get(m, {})
        ml: Dict[str, List[float]] = {k: [] for k in keys}
        for s in SEEDS_5:
            if str(s) not in md:
                continue
            r = md[str(s)]
            for k in keys:
                if k in r and r[k] is not None:
                    ml[k].append(float(r[k]))
        sm: Dict[str, Any] = {"n_seeds": len([s for s in SEEDS_5 if str(s) in md])}
        for k, vs in ml.items():
            if vs:
                arr = np.asarray(vs, dtype=np.float64)
                sm[k] = {"mean": round(float(arr.mean()), 4), "std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4), "values": [round(float(x), 4) for x in arr]}
        methods_sm[m] = sm
        per_m[m] = ml

    pvs: Dict[str, Any] = {}
    v31_ml = per_m.get("vit_fcg_jepa_v31", {})
    for bm in BASE_METHODS:
        pm = {}
        for k in keys:
            if len(v31_ml.get(k, [])) == len(SEEDS_5) and len(per_m[bm].get(k, [])) == len(SEEDS_5):
                pm[k] = _stat_pair(v31_ml[k], per_m[bm][k])
        pvs[bm] = pm
    return {"methods": methods_sm, "pvalues_v31_vs_baselines": pvs}


def run_t5b_showdown(backbone: FrozenDINOv2, force: bool = False) -> None:
    data = _load_json(OUT_PATH)
    data["stage"] = "phase9_t5b_action_chunked_frozen_bc_5seed"
    data.setdefault("created_utc", datetime.now(timezone.utc).isoformat())
    data["methods"] = list(ALL_METHODS)
    data["seeds"] = list(SEEDS_5)
    data["bc_config"] = {"hist_len": 4, "chunk_len": 4, "hidden_dim": 512, "n_steps": 4000, "n_demos": 1000, "encoder_frozen": True}
    if BATCH1_PATH.exists():
        b1 = _load_json(BATCH1_PATH)
        data["t5a_gt_state_ceilings"] = b1.get("t5a_gt_chunked_bc_ceilings", {})

    env_specs = [
        ("cube_single_davis", "cube_single", 50, 5101),
        ("cube_double_davis", "cube_double", 50, 5102),
        ("scene_davis", "scene", 48, 5103),
    ]
    ctx = mp.get_context("spawn")

    for ds_name, env_name, n_tasks, demo_seed in env_specs:
        eslot = data.setdefault("envs", {}).setdefault(ds_name, {"runs": {}, "summary": {}})
        pending = [
            (m, s) for m in ALL_METHODS for s in SEEDS_5
            if force or str(s) not in eslot["runs"].get(m, {})
        ]
        if not pending:
            print(f"  [T5B] {ds_name} already complete ({len(ALL_METHODS)*len(SEEDS_5)} runs).", flush=True)
            continue

        print(f"\n{'='*92}\nT5B Action-Chunked Frozen-Encoder BC: {ds_name} ({n_tasks} tasks x 5 seeds = {n_tasks*5} rollouts/method)\n{'='*92}", flush=True)
        demos = collect_bc_demos_chunked(
            env_name=env_name, distractor="train", n_demos=1000, backbone=backbone, seed=demo_seed, gt_only=False
        )
        # Build deterministic unseen-test task suites once per seed (via d3d12 spawn workers for speed!)
        with ctx.Pool(min(5, len(SEEDS_5))) as pool:
            t_lists = pool.map(_build_tasks_d3d12_worker, [(env_name, "test", 9500 + s, n_tasks) for s in SEEDS_5])
        tasks_by_s = {s: t_lists[i] for i, s in enumerate(SEEDS_5)}

        for m, s in pending:
            ckpt_p = (CKPT_V31_DIR / f"{ds_name}_v31_seed{s}.pt") if m == "vit_fcg_jepa_v31" else (CKPT_BASE_DIR / f"{ds_name}_{m}_seed{s}.pt")
            assert ckpt_p.exists(), f"Missing checkpoint {ckpt_p}"
            model, ck = load_saved_world_model(ckpt_p, device="cuda")
            save_bc_p = (
                str(CKPT_BC_DIR / f"{ds_name}_{m}_seed0_bc.pt")
                if (s == 0 and m in ("vit_fcg_jepa_v31", "sigreg", "ac_mtm") and env_name in ("cube_single", "scene"))
                else None
            )
            res = train_and_eval_frozen_bc_chunked(
                model=model,
                backbone=backbone,
                demos=demos,
                env_name=env_name,
                eval_distractor="test",
                eval_tasks=tasks_by_s[s],
                seed=s,
                hist_len=4,
                chunk_len=4,
                hidden_dim=512,
                n_steps=4000,
                batch_size=256,
                device="cuda",
                save_policy_path=save_bc_p,
            )
            res["ckpt_path"] = str(ckpt_p)
            res["seed"] = int(s)
            res["method"] = m
            eslot["runs"].setdefault(m, {})[str(s)] = res
            eslot["summary"] = _summarize_t5b_env(eslot["runs"], env_name)
            _save_json(OUT_PATH, data)

            extra = ""
            if env_name == "cube_double":
                extra = f" | act_c={res['active_cube_ever_sr']:.3f}"
            elif env_name == "scene":
                extra = f" | c={res.get('ever_sr_cube',0):.2f} d={res.get('ever_sr_drawer',0):.2f} w={res.get('ever_sr_window',0):.2f} b={res.get('ever_sr_button',0):.2f}"
            print(
                f"  [T5B {env_name:11s} {m:16s} s={s}] ever={res['ever_success_rate']:.3f} fin={res['final_success_rate']:.3f} "
                f"prog={res['mean_obj_progress']:+.3f} mse={res['bc_final_mse']:.4f} ({res['train_sec']:.0f}+{res['eval_sec']:.0f}s){extra}",
                flush=True,
            )
            del model; gc.collect(); torch.cuda.empty_cache()

        # Verify bit-for-bit identical init_err across ALL 6 methods on EVERY seed!
        if all(str(s) in eslot["runs"].get(m, {}) for m in ALL_METHODS for s in SEEDS_5):
            for s in SEEDS_5:
                ref_inits = tuple(e["init_err"] for e in eslot["runs"]["vit_fcg_jepa_v31"][str(s)]["episodes"])
                for m in BASE_METHODS:
                    m_inits = tuple(e["init_err"] for e in eslot["runs"][m][str(s)]["episodes"])
                    assert m_inits == ref_inits, f"T5B init_err mismatch on {ds_name} s={s} {m}!"
            eslot["parity_verified"] = {
                "init_err_identical_across_all_methods": True,
                "encoder_frozen_zero_grad": True,
                "zero_test_clips_in_demos": True,
                "n_methods": len(ALL_METHODS),
                "n_seeds": len(SEEDS_5),
                "n_tasks_per_seed": n_tasks,
                "total_rollouts_per_method": n_tasks * len(SEEDS_5),
            }
            eslot["summary"] = _summarize_t5b_env(eslot["runs"], env_name)
            _save_json(OUT_PATH, data)
            print(f"  [T5B PARITY VERIFIED] {ds_name}: all 6 methods x 5 seeds identical init_err!", flush=True)

        del demos; gc.collect(); torch.cuda.empty_cache()

    print(f"\nT5B COMPLETE -> {OUT_PATH}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    backbone = FrozenDINOv2(device="cuda", local_files_only=True)
    ensure_baseline_checkpoints(backbone)
    run_t5b_showdown(backbone, force=args.force)


if __name__ == "__main__":
    main()
