"""Batch 2A — T0-Full: Full ViT-FCG-JEPA v3.1 Benchmark Promotion (DAVIS 5-Seed + Clean PM 3-Seed + DROID 5-Fold).

Saves:
- `results/phase6_vit_fcg_v31_5seed.json`
- `results/phase8_droid_v31.json`
- Compact `~4.6 MB` checkpoints in `/tmp/vit_fcg_cache/ckpts_v31/` for Batch 2B reuse!

Strict Anti-Reward-Hacking & Audit Parity:
- Leaves `phase5_final_5seed.json`, `phase6_vit_fcg_v3_5seed.json`, `phase7_official_dinowm_vjepa2.json`,
  and `phase8_droid_real.json` 100% untouched.
- Hard-asserts BIT-FOR-BIT match on `probe_suite_sha256`, `unseen_test_clip_chance`,
  `null_max_phys_drift_m == 0.0`, per-episode `init_err`, `split_sha256` (DROID),
  and `auxiliaries_deleted == True`.
- Logs honest `s11_vib_encoder_frames`, `s2b_encoder_frames`, `total_true_encoder_frames`,
  `k_nc`, `k_nc_s2b`, `s2b_orth`, and `s2b_distill_mse` across every single run!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
import warnings
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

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
from src.baselines_3d import BASELINE_METHODS
from src.data_collect import load_offline_dataset
from src.droid_real import (
    build_room_disjoint_chunked_train_dataset,
    evaluate_world_model_droid_fold,
    get_5fold_splits,
    load_droid_100_in_ram,
)
from src.eval_mpc_3d import (
    build_verified_task_suite,
    collect_unseen_probe_suite,
    evaluate_closed_loop_mpc,
    evaluate_model_probes,
    evaluate_multistep_rollout_probes,
    get_frozen_mpc_config,
)
from src.frozen_rl_3d import collect_bc_demos, train_and_eval_frozen_bc
from src.vit_fcg_jepa import train_vit_fcg_jepa

SEEDS: List[int] = [0, 1, 2, 3, 4]
CLEAN_PM_SEEDS: List[int] = [0, 1, 2]
DATASET_DIR = Path("/tmp/vit_fcg_cache/datasets")
CKPT_DIR = Path("/tmp/vit_fcg_cache/ckpts_v31")
PHASE5_PATH = PROJECT_ROOT / "results" / "phase5_final_5seed.json"
PHASE6_V3_PATH = PROJECT_ROOT / "results" / "phase6_vit_fcg_v3_5seed.json"
PHASE8_REF_PATH = PROJECT_ROOT / "results" / "phase8_droid_real.json"
OUT_DAVIS_PATH = PROJECT_ROOT / "results" / "phase6_vit_fcg_v31_5seed.json"
OUT_DROID_PATH = PROJECT_ROOT / "results" / "phase8_droid_v31.json"
REF_METHODS = tuple(BASELINE_METHODS) + ("vit_fcg_jepa_v2",)


def _json_clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, np.ndarray):
        return _json_clean(obj.tolist())
    return obj


def _save_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(_json_clean(data), indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _save_v31_ckpt(
    model: torch.nn.Module,
    ckpt_name: str,
    env_name: str,
    ds_name: str,
    seed: int,
    act_dim: int,
    train_stats: Dict[str, Any],
) -> str:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    p = CKPT_DIR / f"{ckpt_name}.pt"
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload = {
        "method": "vit_fcg_jepa_v31",
        "env_name": env_name,
        "ds_name": ds_name,
        "seed": int(seed),
        "in_dim": int(model.encoder.in_dim),
        "act_dim": int(act_dim),
        "obj_dim": int(getattr(model, "obj_dim", 0)),
        "state_dict": sd,
        "train_stats": _json_clean(train_stats),
    }
    tmp = p.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, p)
    return str(p)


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
    out: Dict[str, float] = {}
    ts = rec.get("train_stats") or {}
    for k in (
        "train_time_sec", "r_emb", "r_obj", "r_active", "k_nc", "k_nc_s2b",
        "s2b_orth", "s2b_distill_mse", "bg_mask_mean_frac",
    ):
        if k in ts and ts[k] is not None:
            out[k] = float(ts[k])
    for pfx in ("cem", "gd"):
        blk = rec.get(pfx) or {}
        for k in (
            "ever_success_rate", "final_success_rate", "success_tol_2_rate",
            "mean_obj_progress", "mean_final_err", "mean_wall_stall_rate", "plan_ms_per_env_step",
        ):
            if k in blk and blk[k] is not None:
                out[f"{pfx}_{k}"] = float(blk[k])
    for blk_k in ("probes", "rollout"):
        for k, v in (rec.get(blk_k) or {}).items():
            if isinstance(v, (int, float)) and not np.isnan(v):
                out[k] = float(v)
    return out


def _extract_manip(rec: Dict[str, Any]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    ts = rec.get("train_stats") or {}
    for k in (
        "train_time_sec", "r_emb", "r_obj", "r_active", "obj_dim", "k_nc", "k_nc_s2b",
        "s2b_orth", "s2b_distill_mse", "bg_mask_mean_frac",
    ):
        if k in ts and ts[k] is not None:
            out[k] = float(ts[k])
    for blk_k in ("probes", "rollout"):
        for k, v in (rec.get(blk_k) or {}).items():
            if isinstance(v, (int, float)) and not np.isnan(v):
                out[k] = float(v)
    bc = rec.get("bc") or {}
    for k in (
        "ever_success_rate", "final_success_rate", "mean_final_err", "mean_obj_progress",
        "active_cube_ever_sr", "mean_other_cube_dist", "bc_final_mse",
    ):
        if k in bc and bc[k] is not None:
            out[f"bc_{k}"] = float(bc[k])
    return out


def _aggregate_v31_vs_refs(
    v31_runs: Dict[str, Any],
    p5_runs_by_m: Dict[str, Dict[str, Any]],
    p6_v3_runs: Dict[str, Any],
    seeds: List[int],
    extract_fn,
) -> Dict[str, Any]:
    v31_ml: Dict[str, List[float]] = {}
    for s in seeds:
        if str(s) not in v31_runs:
            continue
        for k, v in extract_fn(v31_runs[str(s)]).items():
            if isinstance(v, (int, float)) and not np.isnan(v):
                v31_ml.setdefault(k, []).append(float(v))

    v31_sum: Dict[str, Any] = {"n_seeds": len([s for s in seeds if str(s) in v31_runs])}
    if v31_runs:
        ts0 = next(iter(v31_runs.values())).get("train_stats", {})
        for k in ("total_trainable_params", "s11_vib_encoder_frames", "s2b_encoder_frames", "total_encoder_frames", "total_true_encoder_frames"):
            if k in ts0:
                v31_sum[k] = int(ts0[k])
    for k, vals in sorted(v31_ml.items()):
        arr = np.asarray(vals, dtype=np.float64)
        v31_sum[k] = {
            "mean": round(float(arr.mean()), 4),
            "std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4),
            "values": [round(float(x), 4) for x in vals],
        }

    pvals: Dict[str, Dict[str, Any]] = {}
    ref_means: Dict[str, Dict[str, Any]] = {}
    all_refs = dict(p5_runs_by_m)
    if p6_v3_runs:
        all_refs["vit_fcg_jepa_v3"] = p6_v3_runs

    for m in list(REF_METHODS) + (["vit_fcg_jepa_v3"] if p6_v3_runs else []):
        md = all_refs.get(m, {})
        ml: Dict[str, List[float]] = {}
        for s in seeds:
            if str(s) not in md:
                continue
            for k, v in extract_fn(md[str(s)]).items():
                if isinstance(v, (int, float)) and not np.isnan(v):
                    ml.setdefault(k, []).append(float(v))
        ref_means[m] = {
            k: {"mean": round(float(np.mean(vs)), 4), "std": round(float(np.std(vs, ddof=1)) if len(vs) > 1 else 0.0, 4)}
            for k, vs in sorted(ml.items())
        }
        pm: Dict[str, Any] = {}
        for k in sorted(set(v31_ml.keys()) & set(ml.keys())):
            pm[k] = _stat_pair(v31_ml[k], ml[k])
        pvals[m] = pm

    return {
        "vit_fcg_jepa_v31": v31_sum,
        "ref_summaries": ref_means,
        "pvalues_v31_vs_refs": pvals,
    }


def run_pointmaze_v31(data: Dict[str, Any], p5: Dict[str, Any], p6: Dict[str, Any], backbone: FrozenDINOv2, force: bool = False) -> None:
    # 1) 3-seed Clean PointMaze v3.1 check
    clean_slot = data.setdefault("pointmaze_medium_clean_3seed_v31", {"runs": {}, "summary": {}})
    pending_c = [s for s in CLEAN_PM_SEEDS if force or str(s) not in clean_slot["runs"]]
    if pending_c:
        print(f"\n{'='*92}\nT0-Full Clean Check: pointmaze_medium_clean (vit_fcg_jepa_v31, seeds={pending_c})\n{'='*92}", flush=True)
        dsc = load_offline_dataset(str(DATASET_DIR / "pointmaze_medium_clean.pt"), backbone=backbone, device="cuda", verbose=True)
        psc = collect_unseen_probe_suite("pointmaze_medium", distractor="none", backbone=backbone, seed=900)
        clean_slot["probe_suite_sha256"] = psc["probe_suite_sha256"]
        for s in pending_c:
            t0 = time.perf_counter()
            tasks_c = build_verified_task_suite("pointmaze_medium", distractor="none", seed=s, n_tasks=20)
            m, st = train_vit_fcg_jepa(dsc, seed=s, s2a_steps=1100, s2b_steps=1400, geo_dim=52, device="cuda")
            assert st.get("auxiliaries_deleted") is True
            ckpt_p = _save_v31_ckpt(m, f"pointmaze_medium_clean_v31_seed{s}", "pointmaze_medium", "pointmaze_medium_clean", s, 2, st)
            pr = evaluate_model_probes(m, psc, device="cuda")
            cem = evaluate_closed_loop_mpc(m, backbone, "pointmaze_medium", "none", tasks_c, planner="cem", seed=s, n_workers=10, device="cuda")
            gd = evaluate_closed_loop_mpc(m, backbone, "pointmaze_medium", "none", tasks_c, planner="gd", seed=s, n_workers=10, device="cuda")
            clean_slot["runs"][str(s)] = {
                "seed": s, "wall_sec": round(time.perf_counter() - t0, 2), "ckpt_path": ckpt_p,
                "train_stats": st, "probes": pr, "cem": cem, "gd": gd,
            }
            _save_json(OUT_DAVIS_PATH, data)
            print(
                f"  [CLEAN PM v3.1] s={s} ({clean_slot['runs'][str(s)]['wall_sec']}s) k_nc={st['k_nc']}/{st['k_nc_s2b']} | "
                f"CEM={cem['ever_success_rate']:.2f} (fin={cem['final_success_rate']:.2f}, prog={cem['mean_obj_progress']:+.3f}) | "
                f"GD={gd['ever_success_rate']:.2f} | xy={pr['unseen_agent_xy_r2']:.4f} geo={pr['geodesic_spearman']:.4f}",
                flush=True,
            )
            del m; gc.collect(); torch.cuda.empty_cache()
        del dsc, psc; gc.collect(); torch.cuda.empty_cache()
    if all(str(s) in clean_slot["runs"] for s in CLEAN_PM_SEEDS):
        for k in ("cem_ever_success_rate", "cem_final_success_rate", "cem_mean_obj_progress", "gd_ever_success_rate", "unseen_agent_xy_r2", "geodesic_spearman", "k_nc"):
            vals = [_extract_pm(clean_slot["runs"][str(s)])[k] for s in CLEAN_PM_SEEDS]
            clean_slot["summary"][k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals, ddof=1)), 4), "values": [round(v, 4) for v in vals]}
        _save_json(OUT_DAVIS_PATH, data)

    # 2) Full 5-Seed PointMaze-Medium-DAVIS
    p5_pm = p5["envs"]["pointmaze_medium_davis"]
    p6_pm = p6.get("envs", {}).get("pointmaze_medium_davis", {}).get("runs", {})
    p5_sha = p5_pm["parity_verified"]["probe_suite_sha256"]
    p5_ch = p5_pm["parity_verified"]["unseen_test_clip_chance"]

    pm_slot = data.setdefault("envs", {}).setdefault("pointmaze_medium_davis", {"runs": {}, "summary": {}})
    pm_slot["frozen_mpc_config"] = asdict(get_frozen_mpc_config("pointmaze_medium"))
    pending = [s for s in SEEDS if force or str(s) not in pm_slot["runs"]]
    if pending:
        print(f"\n{'='*92}\nT0-Full 5-SEED: pointmaze_medium_davis (vit_fcg_jepa_v31, seeds={pending})\n{'='*92}", flush=True)
        ds = load_offline_dataset(str(DATASET_DIR / "pointmaze_medium_davis.pt"), backbone=backbone, device="cuda", verbose=True)
        assert ds.get("distractor") == "train"
        ps = collect_unseen_probe_suite("pointmaze_medium", distractor="test", backbone=backbone, seed=900)
        sha = ps["probe_suite_sha256"]
        assert sha == p5_sha, f"SHA mismatch vs Phase 5! got={sha} exp={p5_sha}"
        pm_slot["probe_suite_sha256"] = sha
        tasks_by_s = {s: build_verified_task_suite("pointmaze_medium", distractor="test", seed=s, n_tasks=20) for s in SEEDS}

        for s in pending:
            t0 = time.perf_counter()
            m, st = train_vit_fcg_jepa(ds, seed=s, s2a_steps=1100, s2b_steps=1400, geo_dim=52, device="cuda")
            assert st.get("auxiliaries_deleted") is True
            ckpt_p = _save_v31_ckpt(m, f"pointmaze_medium_davis_v31_seed{s}", "pointmaze_medium", "pointmaze_medium_davis", s, 2, st)
            pr = evaluate_model_probes(m, ps, device="cuda")
            assert pr["probe_suite_sha256"] == p5_sha and pr["unseen_test_clip_chance"] == p5_ch and pr["null_max_phys_drift_m"] == 0.0
            ro = evaluate_multistep_rollout_probes(m, ps, horizons=(1, 5, 10), device="cuda")
            cem = evaluate_closed_loop_mpc(m, backbone, "pointmaze_medium", "test", tasks_by_s[s], planner="cem", seed=s, n_workers=10, device="cuda")
            gd = evaluate_closed_loop_mpc(m, backbone, "pointmaze_medium", "test", tasks_by_s[s], planner="gd", seed=s, n_workers=10, device="cuda")
            p5_inits = tuple(e["init_err"] for e in p5_pm["runs"]["vit_fcg_jepa_v2"][str(s)]["cem"]["episodes"])
            v31_inits = tuple(e["init_err"] for e in cem["episodes"])
            assert v31_inits == p5_inits, f"PointMaze init_err mismatch vs Phase 5 on s={s}!"
            rec = {
                "env_dataset": "pointmaze_medium_davis", "method": "vit_fcg_jepa_v31", "seed": s,
                "wall_sec": round(time.perf_counter() - t0, 2), "ckpt_path": ckpt_p,
                "train_stats": st, "probes": pr, "rollout": ro, "cem": cem, "gd": gd,
            }
            pm_slot["runs"][str(s)] = rec
            pm_slot["summary"] = _aggregate_v31_vs_refs(pm_slot["runs"], p5_pm["runs"], p6_pm, SEEDS, _extract_pm)
            _save_json(OUT_DAVIS_PATH, data)
            print(
                f"  [PM-v3.1] s={s} ({rec['wall_sec']:5.1f}s) k_nc={st['k_nc']}/{st['k_nc_s2b']} orth={st['s2b_orth']:.3f} dist={st['s2b_distill_mse']:.3f} | "
                f"CEM={cem['ever_success_rate']:.2f} (fin={cem['final_success_rate']:.2f}, prog={cem['mean_obj_progress']:+.3f}) | "
                f"GD={gd['ever_success_rate']:.2f} | xy={pr['unseen_agent_xy_r2']:.3f} geo={pr['geodesic_spearman']:.3f} "
                f"xvid={pr['unseen_xvid_inv']:.3f} null={pr['unseen_null_drift']:.3f} clip={pr['unseen_test_clip_acc']:.3f}",
                flush=True,
            )
            del m; gc.collect(); torch.cuda.empty_cache()
        del ds, ps; gc.collect(); torch.cuda.empty_cache()

    if all(str(s) in pm_slot["runs"] for s in SEEDS):
        pm_slot["parity_verified"] = {
            "probe_suite_sha256": p5_sha, "matches_phase5_sha256": True,
            "unseen_test_clip_chance": p5_ch, "null_max_phys_drift_m": 0.0,
            "init_err_matches_phase5": True, "auxiliaries_deleted": True, "n_seeds": len(SEEDS),
        }
        pm_slot["summary"] = _aggregate_v31_vs_refs(pm_slot["runs"], p5_pm["runs"], p6_pm, SEEDS, _extract_pm)
        _save_json(OUT_DAVIS_PATH, data)


def run_manip_v31(
    data: Dict[str, Any], p5: Dict[str, Any], p6: Dict[str, Any], backbone: FrozenDINOv2,
    ds_name: str, env_name: str, run_bc: bool, n_demos: int, demo_seed: int, force: bool = False,
) -> None:
    p5_e = p5["envs"][ds_name]
    p6_e = p6.get("envs", {}).get(ds_name, {}).get("runs", {})
    p5_sha = p5_e["parity_verified"]["probe_suite_sha256"]
    p5_ch = p5_e["parity_verified"]["unseen_test_clip_chance"]

    eslot = data.setdefault("envs", {}).setdefault(ds_name, {"runs": {}, "summary": {}})
    pending = [s for s in SEEDS if force or str(s) not in eslot["runs"] or (run_bc and "bc" not in eslot["runs"][str(s)])]
    if pending:
        print(f"\n{'='*92}\nT0-Full 5-SEED: {ds_name} (vit_fcg_jepa_v31, run_bc={run_bc}, seeds={pending})\n{'='*92}", flush=True)
        ds = load_offline_dataset(str(DATASET_DIR / f"{ds_name}.pt"), backbone=backbone, device="cuda", verbose=True)
        assert ds.get("distractor") == "train"
        ps = collect_unseen_probe_suite(env_name, distractor="test", backbone=backbone, seed=900)
        sha = ps["probe_suite_sha256"]
        assert sha == p5_sha, f"{ds_name} SHA mismatch vs Phase 5! got={sha} exp={p5_sha}"
        eslot["probe_suite_sha256"] = sha

        demos = collect_bc_demos(env_name, "train", n_demos=n_demos, backbone=backbone, seed=demo_seed) if run_bc else None
        tasks_by_s = {s: build_verified_task_suite(env_name, distractor="test", seed=s, n_tasks=20) for s in SEEDS} if run_bc else {}

        for s in pending:
            t0 = time.perf_counter()
            m, st = train_vit_fcg_jepa(ds, seed=s, s2a_steps=1100, s2b_steps=1400, geo_dim=52, device="cuda")
            assert st.get("auxiliaries_deleted") is True
            ckpt_p = _save_v31_ckpt(m, f"{ds_name}_v31_seed{s}", env_name, ds_name, s, 5, st)
            pr = evaluate_model_probes(m, ps, device="cuda")
            assert pr["probe_suite_sha256"] == p5_sha and pr["unseen_test_clip_chance"] == p5_ch and pr["null_max_phys_drift_m"] == 0.0
            ro = evaluate_multistep_rollout_probes(m, ps, horizons=(1, 5, 10), device="cuda")
            bc_res = train_and_eval_frozen_bc(m, backbone, demos, env_name, "test", tasks_by_s[s], seed=s, device="cuda") if run_bc else None
            if bc_res is not None:
                p5_inits = tuple(e["init_err"] for e in p5_e["runs"]["vit_fcg_jepa_v2"][str(s)]["bc"]["episodes"])
                v31_inits = tuple(e["init_err"] for e in bc_res["episodes"])
                assert v31_inits == p5_inits, f"{ds_name} BC init_err mismatch vs Phase 5 on s={s}!"
            rec: Dict[str, Any] = {
                "env_dataset": ds_name, "env_name": env_name, "method": "vit_fcg_jepa_v31", "seed": s,
                "wall_sec": round(time.perf_counter() - t0, 2), "ckpt_path": ckpt_p,
                "train_stats": st, "probes": pr, "rollout": ro,
            }
            if bc_res is not None:
                rec["bc"] = bc_res
            eslot["runs"][str(s)] = rec
            eslot["summary"] = _aggregate_v31_vs_refs(eslot["runs"], p5_e["runs"], p6_e, SEEDS, _extract_manip)
            _save_json(OUT_DAVIS_PATH, data)

            obj_s = f"c0={pr['unseen_cube0_dormant_r2']:.3f}"
            if env_name == "cube_double":
                obj_s += f" c1={pr['unseen_cube1_dormant_r2']:.3f}"
            elif env_name == "scene":
                obj_s += f" b0={pr['unseen_button0_dormant_r2']:.3f} b1={pr['unseen_button1_dormant_r2']:.3f} drw={pr['unseen_drawer_dormant_r2']:.3f} win={pr['unseen_window_dormant_r2']:.3f}"
            bc_s = f" | BC ever={bc_res['ever_success_rate']:.2f} fin={bc_res['final_success_rate']:.2f} prog={bc_res['mean_obj_progress']:+.3f}" if bc_res is not None else ""
            print(
                f"  [{ds_name:17s}] v3.1 s={s} ({rec['wall_sec']:5.1f}s) k_nc={st['k_nc']}/{st['k_nc_s2b']} orth={st['s2b_orth']:.3f} dist={st['s2b_distill_mse']:.3f} | "
                f"{obj_s} arm={pr['unseen_arm_xyz_r2']:.3f} grip={pr['unseen_arm_grip_r2']:.3f} | "
                f"xvid={pr['unseen_xvid_inv']:.3f} null={pr['unseen_null_drift']:.3f} clip={pr['unseen_test_clip_acc']:.3f} | "
                f"k5_c0={ro['rollout_k5_cube0_r2']:.3f}{bc_s}",
                flush=True,
            )
            del m; gc.collect(); torch.cuda.empty_cache()
        del ds, ps, demos; gc.collect(); torch.cuda.empty_cache()

    if all(str(s) in eslot["runs"] for s in SEEDS):
        eslot["parity_verified"] = {
            "probe_suite_sha256": p5_sha, "matches_phase5_sha256": True,
            "unseen_test_clip_chance": p5_ch, "null_max_phys_drift_m": 0.0,
            "init_err_matches_phase5": True if run_bc else None,
            "auxiliaries_deleted": True, "n_seeds": len(SEEDS),
        }
        eslot["summary"] = _aggregate_v31_vs_refs(eslot["runs"], p5_e["runs"], p6_e, SEEDS, _extract_manip)
        _save_json(OUT_DAVIS_PATH, data)


def _flatten_numeric(d: Dict[str, Any], prefix: str = "") -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, v in d.items():
        key = f"{prefix}{k}" if not prefix else f"{prefix}.{k}"
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)):
            fv = float(v)
            if math.isfinite(fv):
                out[key] = fv
        elif isinstance(v, dict) and k not in ("s12_protos", "s12_sites", "bg_guard"):
            out.update(_flatten_numeric(v, prefix=key))
    return out


def run_droid_v31_5fold(force: bool = False) -> None:
    p8_ref = _load_json(PHASE8_REF_PATH)
    assert p8_ref, f"Missing Phase-8 DROID reference JSON at {PHASE8_REF_PATH}"

    payload = _load_json(OUT_DROID_PATH)
    if not payload or force:
        payload = {
            "stage": "phase8_droid_100_vit_fcg_jepa_v31_5fold",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "phase8_reference_json": str(PHASE8_REF_PATH),
            "folds": {},
        }

    pending = [f for f in range(5) if force or str(f) not in payload.get("folds", {})]
    if pending:
        print(f"\n{'='*92}\nT0-Full DROID-100 5-FOLD: vit_fcg_jepa_v31 (folds={pending})\n{'='*92}", flush=True)
        droid_data = load_droid_100_in_ram(device="cuda")
        payload["decode_audit"] = droid_data.decode_audit
        splits = get_5fold_splits(seed=2026)

        for f in pending:
            t0 = time.perf_counter()
            tr_eps, te_eps = splits[f]
            train_ds, split_meta = build_room_disjoint_chunked_train_dataset(droid_data, tr_eps, te_eps, fold=f, t_chunk=64)
            ref_sha = p8_ref["folds"][str(f)]["split_meta"]["split_sha256"]
            assert split_meta["split_sha256"] == ref_sha, f"DROID Fold {f} SHA mismatch! got={split_meta['split_sha256']} exp={ref_sha}"

            m, st = train_vit_fcg_jepa(train_ds, seed=f, s2a_steps=1100, s2b_steps=1400, geo_dim=52, device="cuda")
            assert st.get("auxiliaries_deleted") is True
            ckpt_p = _save_v31_ckpt(m, f"droid100_v31_fold{f}", "droid_100", "droid_100", f, 7, st)
            ev = evaluate_world_model_droid_fold(m, droid_data, tr_eps, te_eps, horizons=(1, 5, 10, 15), device="cuda")
            payload["folds"][str(f)] = {
                "fold": f,
                "wall_sec": round(time.perf_counter() - t0, 2),
                "ckpt_path": ckpt_p,
                "split_meta": split_meta,
                "matches_phase8_split_sha256": True,
                "train_stats": st,
                "eval": ev,
            }
            print(
                f"  [DROID v3.1 F{f}] ({payload['folds'][str(f)]['wall_sec']:.1f}s) sha={ref_sha[:12]} "
                f"k_nc={st['k_nc']}/{st['k_nc_s2b']} orth={st['s2b_orth']:.3f} dist={st['s2b_distill_mse']:.3f} | "
                f"stat(xyz/ori/g)={ev['static_xyz_r2']:+.3f}/{ev['static_ori_sincos_r2']:+.3f}/{ev['static_grip_r2']:+.3f} | "
                f"k5_dxyz={ev['rollout_k5_delta_xyz_r2']:+.3f} k10_dxyz={ev['rollout_k10_delta_xyz_r2']:+.3f} | "
                f"rm={ev['room_id_acc']:.3f} retr={ev['retr_xyz_cm']:.2f}cm",
                flush=True,
            )
            _save_json(OUT_DROID_PATH, payload)
            del m, train_ds; gc.collect(); torch.cuda.empty_cache()
        del droid_data; gc.collect(); torch.cuda.empty_cache()

    # Aggregate 5-fold summary + paired/Welch p-values vs all 6 Phase-8 baselines, pca64, AND v3!
    fkeys = sorted(payload["folds"].keys(), key=lambda x: int(x))
    if len(fkeys) == 5:
        v31_flats = [_flatten_numeric({"train_stats": payload["folds"][fk]["train_stats"], "eval": payload["folds"][fk]["eval"]}) for fk in fkeys]
        all_k = sorted(set().union(*(f.keys() for f in v31_flats)))
        v31_sm: Dict[str, Any] = {"n_folds": 5}
        ts0 = payload["folds"]["0"]["train_stats"]
        for tk in ("total_trainable_params", "s11_vib_encoder_frames", "s2b_encoder_frames", "total_encoder_frames", "total_true_encoder_frames"):
            if tk in ts0:
                v31_sm[tk] = int(ts0[tk])
        v31_per_k: Dict[str, List[float]] = {}
        for k in all_k:
            vs = [f[k] for f in v31_flats if k in f]
            if len(vs) == 5:
                arr = np.asarray(vs, dtype=np.float64)
                v31_sm[k] = {"mean": round(float(arr.mean()), 4), "std": round(float(arr.std(ddof=1)), 4), "values": [round(float(x), 4) for x in arr]}
                v31_per_k[k] = vs

        # Paired/Welch p-values vs all 7 Phase-8 models + frozen_dinov2_pca64
        pvs: Dict[str, Any] = {}
        p8_methods = list(BASELINE_METHODS) + ["vit_fcg_jepa_v3"]
        for bm in p8_methods:
            bm_flats = [_flatten_numeric({"eval": p8_ref["folds"][fk]["methods"][bm]["eval"]}) for fk in fkeys]
            pvs[bm] = {}
            for k in sorted(set(v31_per_k.keys()) & set(bm_flats[0].keys())):
                if not k.startswith("eval.") or "constant_state_null" in k or "n_pairs" in k or "n_frames" in k or "n_room" in k:
                    continue
                bvs = [f[k] for f in bm_flats if k in f]
                if len(bvs) == 5:
                    pvs[bm][k[len("eval."):]] = {
                        "v31_mean": round(float(np.mean(v31_per_k[k])), 4),
                        "base_mean": round(float(np.mean(bvs)), 4),
                        **_stat_pair(v31_per_k[k], bvs),
                    }
        pca_flats = [_flatten_numeric({"eval": p8_ref["folds"][fk]["null_baselines"]["frozen_dinov2_pca64"]}) for fk in fkeys]
        pvs["frozen_dinov2_pca64"] = {}
        for k in sorted(set(v31_per_k.keys()) & set(pca_flats[0].keys())):
            if not k.startswith("eval.") or "constant_state_null" in k or "n_frames" in k or "n_room" in k:
                continue
            bvs = [f[k] for f in pca_flats if k in f]
            if len(bvs) == 5:
                pvs["frozen_dinov2_pca64"][k[len("eval."):]] = {
                    "v31_mean": round(float(np.mean(v31_per_k[k])), 4),
                    "base_mean": round(float(np.mean(bvs)), 4),
                    **_stat_pair(v31_per_k[k], bvs),
                }

        payload["summary"] = {
            "parity_verified": {
                "n_folds": 5,
                "all_split_sha256_match_phase8": all(payload["folds"][fk]["matches_phase8_split_sha256"] for fk in fkeys),
                "all_auxiliaries_deleted": all(payload["folds"][fk]["train_stats"]["auxiliaries_deleted"] for fk in fkeys),
            },
            "vit_fcg_jepa_v31": v31_sm,
            "pvalues_v31_vs_phase8": pvs,
        }
        _save_json(OUT_DROID_PATH, payload)
        print(f"\nSaved DROID-100 v3.1 5-fold results -> {OUT_DROID_PATH}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run N=5 seed ViT-FCG-JEPA v3.1 evaluation on DAVIS-2017 and/or DROID-100.")
    parser.add_argument("--part", choices=["all", "davis", "droid"], default="all")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--offline", action="store_true", help="Force local_files_only=True for HuggingFace backbones.")
    args = parser.parse_args()

    if args.part in ("all", "davis"):
        p5 = _load_json(PHASE5_PATH)
        p6 = _load_json(PHASE6_V3_PATH)
        assert p5, f"Missing Phase-5 reference JSON at {PHASE5_PATH}"
        data = _load_json(OUT_DAVIS_PATH)
        data["stage"] = "phase6_camera_ready_vit_fcg_jepa_v31_5seed"
        data.setdefault("created_utc", datetime.now(timezone.utc).isoformat())
        data["seeds"] = list(SEEDS)
        data["phase5_reference_json"] = str(PHASE5_PATH)
        data["phase6_v3_reference_json"] = str(PHASE6_V3_PATH)
        data["ckpt_dir"] = str(CKPT_DIR)

        backbone = FrozenDINOv2(device="cuda", local_files_only=True if args.offline else None)
        run_pointmaze_v31(data, p5, p6, backbone, force=args.force)
        run_manip_v31(data, p5, p6, backbone, "cube_single_davis", "cube_single", run_bc=True, n_demos=360, demo_seed=2026, force=args.force)
        run_manip_v31(data, p5, p6, backbone, "cube_double_davis", "cube_double", run_bc=True, n_demos=400, demo_seed=2027, force=args.force)
        run_manip_v31(data, p5, p6, backbone, "scene_davis", "scene", run_bc=False, n_demos=0, demo_seed=0, force=args.force)
        del backbone; gc.collect(); torch.cuda.empty_cache()
        _save_json(OUT_DAVIS_PATH, data)
        print(f"\nSaved Phase 6 v3.1 5-seed DAVIS results -> {OUT_DAVIS_PATH}", flush=True)

    if args.part in ("all", "droid"):
        run_droid_v31_5fold(force=args.force)


if __name__ == "__main__":
    main()
