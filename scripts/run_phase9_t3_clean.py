"""Batch 2B — Part 4: T3 Compute-Matched Clean Baseline Sanity Suite (N=3 Seeds).

Verifies that ALL baselines (`ac_mtm`, `cf_jepa`, `jepa_bisim`, `sigreg`, `dino_wm`) perform strongly
at full Phase-5 compute (`2800` steps / `2400` for `dino_wm`) when DAVIS distractors are turned OFF
(`distractor="none"`), proving zero baseline handicapping across 3 environments:
  1. `pointmaze_medium_clean` (CEM + GD + probes + rollouts; reuses `vit_fcg_jepa_v31` seeds 0..2 from Phase 6 v3.1!)
  2. `cube_single_clean`      (dormant `cube0`, `arm_xyz`, `arm_grip`, `k=1,5,10` rollouts)
  3. `scene_clean`            (collected deterministically in memory: 80 eps x 180 steps, all 5 dormant objects + arm/grip + rollouts!)

Saves atomically to `/home/agentic_works/video-studio/projects/vit-fcg-jepa/results/phase9_t3_clean_baselines.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List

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
from src.baselines_3d import train_baseline_3d
from src.data_collect import collect_offline_dataset, load_offline_dataset
from src.eval_mpc_3d import (
    build_verified_task_suite,
    collect_unseen_probe_suite,
    evaluate_closed_loop_mpc,
    evaluate_model_probes,
    evaluate_multistep_rollout_probes,
)
from src.vit_fcg_jepa import train_vit_fcg_jepa

DATASET_DIR = Path("/tmp/vit_fcg_cache/datasets")
PHASE6_V31_PATH = PROJECT_ROOT / "results" / "phase6_vit_fcg_v31_5seed.json"
OUT_PATH = PROJECT_ROOT / "results" / "phase9_t3_clean_baselines.json"

BASE_METHODS = ("ac_mtm", "cf_jepa", "jepa_bisim", "sigreg", "dino_wm")
ALL_METHODS = ("vit_fcg_jepa_v31",) + BASE_METHODS
SEEDS = [0, 1, 2]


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


def _extract_pm(rec: Dict[str, Any]) -> Dict[str, float]:
    pr, ro, cem, gd = rec["probes"], rec["rollout"], rec["cem"], rec["gd"]
    return {
        "cem_ever_sr": float(cem["ever_success_rate"]),
        "cem_final_sr": float(cem["final_success_rate"]),
        "cem_progress": float(cem["mean_obj_progress"]),
        "gd_ever_sr": float(gd["ever_success_rate"]),
        "gd_final_sr": float(gd["final_success_rate"]),
        "agent_xy_r2": float(pr["unseen_agent_xy_r2"]),
        "geodesic_spearman": float(pr["geodesic_spearman"]),
        "rollout_k5_xy_r2": float(ro["rollout_k5_agent_xy_r2"]),
        "rollout_k10_xy_r2": float(ro["rollout_k10_agent_xy_r2"]),
    }


def _extract_cs(rec: Dict[str, Any]) -> Dict[str, float]:
    pr, ro = rec["probes"], rec["rollout"]
    return {
        "cube0_dormant_r2": float(pr["unseen_cube0_dormant_r2"]),
        "arm_xyz_r2": float(pr["unseen_arm_xyz_r2"]),
        "arm_grip_r2": float(pr["unseen_arm_grip_r2"]),
        "rollout_k5_cube0_r2": float(ro["rollout_k5_cube0_r2"]),
        "rollout_k10_cube0_r2": float(ro["rollout_k10_cube0_r2"]),
        "rollout_k5_arm_r2": float(ro["rollout_k5_arm_xyz_r2"]),
    }


def _extract_sc(rec: Dict[str, Any]) -> Dict[str, float]:
    pr, ro = rec["probes"], rec["rollout"]
    c0 = float(pr["unseen_cube0_dormant_r2"])
    b0 = float(pr["unseen_button0_dormant_r2"])
    b1 = float(pr["unseen_button1_dormant_r2"])
    dr = float(pr["unseen_drawer_dormant_r2"])
    wi = float(pr["unseen_window_dormant_r2"])
    return {
        "cube0_dormant_r2": c0,
        "button0_dormant_r2": b0,
        "button1_dormant_r2": b1,
        "drawer_dormant_r2": dr,
        "window_dormant_r2": wi,
        "mean_5obj_dormant_r2": round(float(np.mean([c0, b0, b1, dr, wi])), 4),
        "arm_xyz_r2": float(pr["unseen_arm_xyz_r2"]),
        "arm_grip_r2": float(pr["unseen_arm_grip_r2"]),
        "rollout_k5_cube0_r2": float(ro["rollout_k5_cube0_r2"]),
        "rollout_k5_drawer_r2": float(ro["rollout_k5_drawer_r2"]),
        "rollout_k5_window_r2": float(ro["rollout_k5_window_r2"]),
    }


def _summarize(runs_by_m: Dict[str, Dict[str, Any]], extractor: Callable[[Dict[str, Any]], Dict[str, float]]) -> Dict[str, Any]:
    per_m: Dict[str, Dict[str, List[float]]] = {}
    sm_m: Dict[str, Any] = {}
    all_keys: List[str] = []
    for m in ALL_METHODS:
        md = runs_by_m.get(m, {})
        ex = [extractor(md[str(s)]) for s in SEEDS if str(s) in md]
        if not ex:
            continue
        if not all_keys:
            all_keys = list(ex[0].keys())
        ml = {k: [x[k] for x in ex if not np.isnan(x[k])] for k in all_keys}
        per_m[m] = ml
        sm_m[m] = {
            "n_seeds": len(ex),
            **{
                k: {
                    "mean": round(float(np.mean(vs)), 4),
                    "std": round(float(np.std(vs, ddof=1)) if len(vs) > 1 else 0.0, 4),
                    "values": [round(float(v), 4) for v in vs],
                }
                for k, vs in ml.items() if vs
            },
        }
    pvs: Dict[str, Any] = {}
    if "vit_fcg_jepa_v31" in per_m:
        for bm in BASE_METHODS:
            if bm not in per_m:
                continue
            pvs[bm] = {
                k: _stat_pair(per_m["vit_fcg_jepa_v31"][k], per_m[bm][k])
                for k in all_keys
                if len(per_m["vit_fcg_jepa_v31"].get(k, [])) == len(SEEDS) and len(per_m[bm].get(k, [])) == len(SEEDS)
            }
    return {"methods": sm_m, "pvalues_v31_vs_baselines": pvs}


def _train_any(method: str, ds: Dict[str, Any], seed: int):
    if method == "vit_fcg_jepa_v31":
        m, st = train_vit_fcg_jepa(ds, seed=seed, s2a_steps=1100, s2b_steps=1400, geo_dim=52, device="cuda")
    else:
        n_st = 2400 if method == "dino_wm" else 2800
        m, st = train_baseline_3d(method, ds, seed=seed, n_steps=n_st, device="cuda")
    assert st.get("auxiliaries_deleted") is True
    return m, st


def run_pm_clean(data: Dict[str, Any], force: bool = False) -> None:
    os.environ.pop("GALLIUM_DRIVER", None)
    os.environ.pop("MESA_D3D12_DEFAULT_ADAPTER_NAME", None)
    os.environ["MUJOCO_GL"] = "egl"

    ds_name = "pointmaze_medium_clean"
    eslot = data.setdefault("envs", {}).setdefault(ds_name, {"runs": {}, "summary": {}})
    # Reuse vit_fcg_jepa_v31 clean PM runs directly from phase6_vit_fcg_v31_5seed.json!
    if PHASE6_V31_PATH.exists():
        p6 = _load_json(PHASE6_V31_PATH)
        p6_cl = p6.get("pointmaze_medium_clean_3seed", {}).get("runs", {})
        if all(str(s) in p6_cl for s in SEEDS):
            eslot["runs"]["vit_fcg_jepa_v31"] = {str(s): p6_cl[str(s)] for s in SEEDS}

    pending = [(m, s) for m in ALL_METHODS for s in SEEDS if force or str(s) not in eslot["runs"].get(m, {})]
    if not pending:
        eslot["summary"] = _summarize(eslot["runs"], _extract_pm)
        _save_json(OUT_PATH, data)
        print("  [T3 PM-Clean] Already complete.", flush=True)
        return

    print(f"\n{'='*92}\nT3 Clean Sanity Suite: {ds_name} (6 methods x 3 seeds, full Phase-5 compute)\n{'='*92}", flush=True)
    bb = FrozenDINOv2(device="cuda", local_files_only=True)
    ds = load_offline_dataset(str(DATASET_DIR / f"{ds_name}.pt"), backbone=bb, device="cuda", verbose=True)
    assert ds.get("distractor") == "none"
    ps = collect_unseen_probe_suite("pointmaze_medium", distractor="none", backbone=bb, seed=900)
    tasks_by_s = {s: build_verified_task_suite("pointmaze_medium", distractor="none", seed=s, n_tasks=20) for s in SEEDS}
    eslot["probe_suite_sha256"] = ps["probe_suite_sha256"]

    for m, s in pending:
        t0 = time.perf_counter()
        model, st = _train_any(m, ds, s)
        pr = evaluate_model_probes(model, ps, device="cuda")
        ro = evaluate_multistep_rollout_probes(model, ps, horizons=(1, 5, 10), device="cuda")
        cem = evaluate_closed_loop_mpc(model, bb, "pointmaze_medium", "none", tasks_by_s[s], planner="cem", seed=s, n_workers=10, device="cuda")
        gd = evaluate_closed_loop_mpc(model, bb, "pointmaze_medium", "none", tasks_by_s[s], planner="gd", seed=s, n_workers=10, device="cuda")
        eslot["runs"].setdefault(m, {})[str(s)] = {
            "method": m, "seed": s, "wall_sec": round(time.perf_counter() - t0, 2),
            "train_stats": st, "probes": pr, "rollout": ro, "cem": cem, "gd": gd,
        }
        eslot["summary"] = _summarize(eslot["runs"], _extract_pm)
        _save_json(OUT_PATH, data)
        print(
            f"  [T3 PM-Clean {m:16s} s={s}] CEM={cem['ever_success_rate']:.2f} GD={gd['ever_success_rate']:.2f} "
            f"xy={pr['unseen_agent_xy_r2']:.3f} geo={pr['geodesic_spearman']:.3f} k5_xy={ro['rollout_k5_agent_xy_r2']:.3f} ({time.perf_counter()-t0:.0f}s)",
            flush=True,
        )
        del model; gc.collect(); torch.cuda.empty_cache()

    del ds, ps, bb; gc.collect(); torch.cuda.empty_cache()


def run_manip_clean(data: Dict[str, Any], force: bool = False) -> None:
    os.environ["GALLIUM_DRIVER"] = "d3d12"
    os.environ["MESA_D3D12_DEFAULT_ADAPTER_NAME"] = "NVIDIA"
    os.environ["MUJOCO_GL"] = "egl"

    bb = FrozenDINOv2(device="cuda", local_files_only=True)
    for ds_name, env_name, extractor in [
        ("cube_single_clean", "cube_single", _extract_cs),
        ("scene_clean", "scene", _extract_sc),
    ]:
        eslot = data.setdefault("envs", {}).setdefault(ds_name, {"runs": {}, "summary": {}})
        pending = [(m, s) for m in ALL_METHODS for s in SEEDS if force or str(s) not in eslot["runs"].get(m, {})]
        if not pending:
            eslot["summary"] = _summarize(eslot["runs"], extractor)
            _save_json(OUT_PATH, data)
            print(f"  [T3 {ds_name}] Already complete.", flush=True)
            continue

        print(f"\n{'='*92}\nT3 Clean Sanity Suite: {ds_name} (6 methods x 3 seeds, full Phase-5 compute)\n{'='*92}", flush=True)
        if ds_name == "cube_single_clean":
            ds = load_offline_dataset(str(DATASET_DIR / "cube_single_clean.pt"), backbone=bb, device="cuda", verbose=True)
        else:
            # Collect scene_clean (80 eps x 180 steps) deterministically in memory — ZERO disk bloat!
            ds = collect_offline_dataset(
                env_name="scene", distractor="none", num_episodes=80, episode_len=180,
                seed=777, out_path=None, backbone=bb, num_workers=8, compact_video=False, verbose=True,
            )
        assert ds.get("distractor") == "none"
        ps = collect_unseen_probe_suite(env_name, distractor="none", backbone=bb, seed=900)
        eslot["probe_suite_sha256"] = ps["probe_suite_sha256"]

        for m, s in pending:
            t0 = time.perf_counter()
            model, st = _train_any(m, ds, s)
            pr = evaluate_model_probes(model, ps, device="cuda")
            ro = evaluate_multistep_rollout_probes(model, ps, horizons=(1, 5, 10), device="cuda")
            eslot["runs"].setdefault(m, {})[str(s)] = {
                "method": m, "seed": s, "wall_sec": round(time.perf_counter() - t0, 2),
                "train_stats": st, "probes": pr, "rollout": ro,
            }
            eslot["summary"] = _summarize(eslot["runs"], extractor)
            _save_json(OUT_PATH, data)
            if env_name == "cube_single":
                print(
                    f"  [T3 CS-Clean {m:16s} s={s}] c0={pr['unseen_cube0_dormant_r2']:+.3f} arm={pr['unseen_arm_xyz_r2']:.3f} "
                    f"grip={pr['unseen_arm_grip_r2']:.3f} k5_c0={ro['rollout_k5_cube0_r2']:+.3f} ({time.perf_counter()-t0:.0f}s)",
                    flush=True,
                )
            else:
                print(
                    f"  [T3 SC-Clean {m:16s} s={s}] c0={pr['unseen_cube0_dormant_r2']:+.3f} b0={pr['unseen_button0_dormant_r2']:+.3f} "
                    f"b1={pr['unseen_button1_dormant_r2']:+.3f} drw={pr['unseen_drawer_dormant_r2']:+.3f} win={pr['unseen_window_dormant_r2']:+.3f} "
                    f"arm={pr['unseen_arm_xyz_r2']:.3f} ({time.perf_counter()-t0:.0f}s)",
                    flush=True,
                )
            del model; gc.collect(); torch.cuda.empty_cache()

        del ds, ps; gc.collect(); torch.cuda.empty_cache()
    del bb; gc.collect(); torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["pm", "manip"], required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    data = _load_json(OUT_PATH)
    data["stage"] = "phase9_t3_compute_matched_clean_baselines_3seed"
    data.setdefault("created_utc", datetime.now(timezone.utc).isoformat())
    data["methods"] = list(ALL_METHODS)
    data["seeds"] = list(SEEDS)

    if args.part == "pm":
        run_pm_clean(data, force=args.force)
    else:
        run_manip_clean(data, force=args.force)
    print(f"\nT3 ({args.part}) COMPLETE -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
