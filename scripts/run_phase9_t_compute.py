"""Batch 2A — T_COMPUTE: 3x Wall-Clock / 1.57x True-Frame-Matched Compact Baselines (`3.84M` Encoder Frames).

Trains the 4 strongest compact JEPA baselines (`ac_mtm`, `cf_jepa`, `jepa_bisim`, `sigreg`) for
`n_steps = 7,500` (`7,500 * 512 = 3,840,000` encoder frames — 1.57x MORE encoder frames than
`ViT-FCG-JEPA v3.1`'s true `2,443,520` frames, and matched ~150-165s wall-clock!) across
`N = 3` pre-registered seeds (`0, 1, 2`) on:
  1. `pointmaze_medium_davis` (exact Phase-5 SHA-256 & `init_err`, 20 CEM + 20 GD tasks/seed)
  2. `cube_single_davis` (exact Phase-5 SHA-256 & `init_err`, probes + k=1,5,10 rollouts + Phase-5 BC)

Computes exact paired (`df=2`) and Welch p-values comparing `v3.1` (`2.44M` true frames, seeds 0..2)
against `3.84M`-frame `ac_mtm`, `cf_jepa`, `jepa_bisim`, and `sigreg`.

Saves cleanly to `/home/agentic_works/video-studio/projects/vit-fcg-jepa/results/phase9_t_compute_matched.json`.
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
from typing import Any, Dict, List

warnings.filterwarnings("ignore", message=".*precision lowered by casting to float32.*")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from scipy.stats import ttest_ind, ttest_rel
import torch

from src.backbone import FrozenDINOv2
from src.baselines_3d import train_baseline_3d
from src.data_collect import load_offline_dataset
from src.eval_mpc_3d import (
    build_verified_task_suite,
    collect_unseen_probe_suite,
    evaluate_closed_loop_mpc,
    evaluate_model_probes,
    evaluate_multistep_rollout_probes,
)
from src.frozen_rl_3d import collect_bc_demos, train_and_eval_frozen_bc

DATASET_DIR = Path("/tmp/vit_fcg_cache/datasets")
PHASE5_PATH = PROJECT_ROOT / "results" / "phase5_final_5seed.json"
PHASE6_V31_PATH = PROJECT_ROOT / "results" / "phase6_vit_fcg_v31_5seed.json"
OUT_PATH = PROJECT_ROOT / "results" / "phase9_t_compute_matched.json"

METHODS = ("ac_mtm", "cf_jepa", "jepa_bisim", "sigreg")
SEEDS = [0, 1, 2]
N_STEPS = 7500  # 7500 * 512 = 3,840,000 encoder frames (> v3.1 true 2,443,520!)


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
    out: Dict[str, float] = {}
    ts = rec.get("train_stats") or {}
    if "train_time_sec" in ts:
        out["train_time_sec"] = float(ts["train_time_sec"])
    for pfx in ("cem", "gd"):
        blk = rec.get(pfx) or {}
        for k in ("ever_success_rate", "final_success_rate", "success_tol_2_rate", "mean_obj_progress", "mean_final_err", "mean_wall_stall_rate", "plan_ms_per_env_step"):
            if k in blk and blk[k] is not None:
                out[f"{pfx}_{k}"] = float(blk[k])
    for blk_k in ("probes", "rollout"):
        for k, v in (rec.get(blk_k) or {}).items():
            if isinstance(v, (int, float)) and not np.isnan(v):
                out[k] = float(v)
    return out


def _extract_cs(rec: Dict[str, Any]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    ts = rec.get("train_stats") or {}
    if "train_time_sec" in ts:
        out["train_time_sec"] = float(ts["train_time_sec"])
    for blk_k in ("probes", "rollout"):
        for k, v in (rec.get(blk_k) or {}).items():
            if isinstance(v, (int, float)) and not np.isnan(v):
                out[k] = float(v)
    bc = rec.get("bc") or {}
    for k in ("ever_success_rate", "final_success_rate", "mean_final_err", "mean_obj_progress", "bc_final_mse"):
        if k in bc and bc[k] is not None:
            out[f"bc_{k}"] = float(bc[k])
    return out


def _summarize_env(
    runs_by_m: Dict[str, Dict[str, Any]],
    v31_runs: Dict[str, Any],
    extract_fn,
) -> Dict[str, Any]:
    methods_sm: Dict[str, Any] = {}
    per_m_lists: Dict[str, Dict[str, List[float]]] = {}
    for m in METHODS:
        md = runs_by_m.get(m, {})
        ml: Dict[str, List[float]] = {}
        for s in SEEDS:
            if str(s) not in md:
                continue
            for k, v in extract_fn(md[str(s)]).items():
                ml.setdefault(k, []).append(v)
        sm: Dict[str, Any] = {"n_seeds": len([s for s in SEEDS if str(s) in md])}
        if md:
            ts0 = next(iter(md.values())).get("train_stats", {})
            for tk in ("total_trainable_params", "total_encoder_frames", "n_steps"):
                if tk in ts0:
                    sm[tk] = int(ts0[tk])
        for k, vs in sorted(ml.items()):
            arr = np.asarray(vs, dtype=np.float64)
            sm[k] = {"mean": round(float(arr.mean()), 4), "std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4), "values": [round(float(x), 4) for x in arr]}
        methods_sm[m] = sm
        per_m_lists[m] = ml

    v31_ml: Dict[str, List[float]] = {}
    if all(str(s) in v31_runs for s in SEEDS):
        for s in SEEDS:
            for k, v in extract_fn(v31_runs[str(s)]).items():
                v31_ml.setdefault(k, []).append(v)
        v31_sm: Dict[str, Any] = {"n_seeds": len(SEEDS)}
        ts0 = v31_runs["0"].get("train_stats", {})
        for tk in ("total_trainable_params", "total_true_encoder_frames", "s2b_encoder_frames"):
            if tk in ts0:
                v31_sm[tk] = int(ts0[tk])
        for k, vs in sorted(v31_ml.items()):
            arr = np.asarray(vs, dtype=np.float64)
            v31_sm[k] = {"mean": round(float(arr.mean()), 4), "std": round(float(arr.std(ddof=1)), 4), "values": [round(float(x), 4) for x in arr]}
        methods_sm["ref_vit_fcg_jepa_v31"] = v31_sm

    pvs: Dict[str, Any] = {}
    if v31_ml:
        for m in METHODS:
            pm = {}
            for k in sorted(set(v31_ml.keys()) & set(per_m_lists[m].keys())):
                if len(per_m_lists[m][k]) == len(SEEDS):
                    pm[k] = _stat_pair(v31_ml[k], per_m_lists[m][k])
            pvs[m] = pm

    return {"methods": methods_sm, "pvalues_v31_vs_3840k_baselines": pvs}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    p5 = _load_json(PHASE5_PATH)
    v31 = _load_json(PHASE6_V31_PATH)
    assert p5, f"Missing Phase 5 JSON at {PHASE5_PATH}"

    data = _load_json(OUT_PATH)
    data["stage"] = "phase9_t_compute_3840k_frames_matched_baselines"
    data.setdefault("created_utc", datetime.now(timezone.utc).isoformat())
    data["n_steps"] = N_STEPS
    data["baseline_encoder_frames"] = N_STEPS * 512
    data["v31_true_encoder_frames"] = 2443520
    data["seeds"] = list(SEEDS)
    data["methods"] = list(METHODS)

    backbone = FrozenDINOv2(device="cuda", local_files_only=True)

    # --- 1. PointMaze-Medium-DAVIS (`7,500` steps = 3.84M frames) ---
    p5_pm = p5["envs"]["pointmaze_medium_davis"]
    p5_sha = p5_pm["parity_verified"]["probe_suite_sha256"]
    p5_ch = p5_pm["parity_verified"]["unseen_test_clip_chance"]
    v31_pm_runs = v31.get("envs", {}).get("pointmaze_medium_davis", {}).get("runs", {})

    pm_slot = data.setdefault("envs", {}).setdefault("pointmaze_medium_davis", {"runs": {}, "summary": {}})
    pend_pm = [(m, s) for m in METHODS for s in SEEDS if args.force or str(s) not in pm_slot["runs"].get(m, {})]
    if pend_pm:
        print(f"\n{'='*90}\nT_COMPUTE (3.84M frames): pointmaze_medium_davis ({len(pend_pm)} runs)\n{'='*90}", flush=True)
        ds = load_offline_dataset(str(DATASET_DIR / "pointmaze_medium_davis.pt"), backbone=backbone, device="cuda", verbose=True)
        ps = collect_unseen_probe_suite("pointmaze_medium", distractor="test", backbone=backbone, seed=900)
        assert ps["probe_suite_sha256"] == p5_sha
        pm_slot["probe_suite_sha256"] = p5_sha
        tasks_by_s = {s: build_verified_task_suite("pointmaze_medium", distractor="test", seed=s, n_tasks=20) for s in SEEDS}

        for m, s in pend_pm:
            t0 = time.perf_counter()
            model, st = train_baseline_3d(m, ds, seed=s, n_steps=N_STEPS, device="cuda")
            assert st.get("auxiliaries_deleted") is True
            pr = evaluate_model_probes(model, ps, device="cuda")
            assert pr["probe_suite_sha256"] == p5_sha and pr["unseen_test_clip_chance"] == p5_ch and pr["null_max_phys_drift_m"] == 0.0
            ro = evaluate_multistep_rollout_probes(model, ps, horizons=(1, 5, 10), device="cuda")
            cem = evaluate_closed_loop_mpc(model, backbone, "pointmaze_medium", "test", tasks_by_s[s], planner="cem", seed=s, n_workers=10, device="cuda")
            gd = evaluate_closed_loop_mpc(model, backbone, "pointmaze_medium", "test", tasks_by_s[s], planner="gd", seed=s, n_workers=10, device="cuda")
            p5_inits = tuple(e["init_err"] for e in p5_pm["runs"]["vit_fcg_jepa_v2"][str(s)]["cem"]["episodes"])
            assert tuple(e["init_err"] for e in cem["episodes"]) == p5_inits
            pm_slot["runs"].setdefault(m, {})[str(s)] = {
                "method": m, "seed": s, "wall_sec": round(time.perf_counter() - t0, 2),
                "train_stats": st, "probes": pr, "rollout": ro, "cem": cem, "gd": gd,
            }
            pm_slot["summary"] = _summarize_env(pm_slot["runs"], v31_pm_runs, _extract_pm)
            _save_json(OUT_PATH, data)
            print(
                f"  [T_COMP PM {m:10s} s={s}] tr={st['train_time_sec']:5.1f}s frames={st['total_encoder_frames']} | "
                f"CEM={cem['ever_success_rate']:.2f} (fin={cem['final_success_rate']:.2f}, prog={cem['mean_obj_progress']:+.3f}) | "
                f"GD={gd['ever_success_rate']:.2f} | xy={pr['unseen_agent_xy_r2']:.3f} xvid={pr['unseen_xvid_inv']:.3f} clip={pr['unseen_test_clip_acc']:.3f}",
                flush=True,
            )
            del model; gc.collect(); torch.cuda.empty_cache()
        del ds, ps; gc.collect(); torch.cuda.empty_cache()

    if all(str(s) in pm_slot["runs"].get(m, {}) for m in METHODS for s in SEEDS):
        v31_fresh = _load_json(PHASE6_V31_PATH).get("envs", {}).get("pointmaze_medium_davis", {}).get("runs", {})
        pm_slot["summary"] = _summarize_env(pm_slot["runs"], v31_fresh, _extract_pm)
        pm_slot["parity_verified"] = {
            "probe_suite_sha256": p5_sha, "matches_phase5_sha256": True,
            "unseen_test_clip_chance": p5_ch, "null_max_phys_drift_m": 0.0,
            "init_err_matches_phase5": True, "auxiliaries_deleted": True,
            "n_methods": len(METHODS), "n_seeds": len(SEEDS),
        }
        _save_json(OUT_PATH, data)

    # --- 2. Cube-Single-DAVIS (`7,500` steps = 3.84M frames) ---
    p5_cs = p5["envs"]["cube_single_davis"]
    p5_cs_sha = p5_cs["parity_verified"]["probe_suite_sha256"]
    p5_cs_ch = p5_cs["parity_verified"]["unseen_test_clip_chance"]
    v31_cs_runs = _load_json(PHASE6_V31_PATH).get("envs", {}).get("cube_single_davis", {}).get("runs", {})

    cs_slot = data.setdefault("envs", {}).setdefault("cube_single_davis", {"runs": {}, "summary": {}})
    pend_cs = [(m, s) for m in METHODS for s in SEEDS if args.force or str(s) not in cs_slot["runs"].get(m, {})]
    if pend_cs:
        print(f"\n{'='*90}\nT_COMPUTE (3.84M frames): cube_single_davis ({len(pend_cs)} runs)\n{'='*90}", flush=True)
        ds = load_offline_dataset(str(DATASET_DIR / "cube_single_davis.pt"), backbone=backbone, device="cuda", verbose=True)
        ps = collect_unseen_probe_suite("cube_single", distractor="test", backbone=backbone, seed=900)
        assert ps["probe_suite_sha256"] == p5_cs_sha
        cs_slot["probe_suite_sha256"] = p5_cs_sha
        demos = collect_bc_demos("cube_single", "train", n_demos=360, backbone=backbone, seed=2026)
        tasks_by_s = {s: build_verified_task_suite("cube_single", distractor="test", seed=s, n_tasks=20) for s in SEEDS}

        for m, s in pend_cs:
            t0 = time.perf_counter()
            model, st = train_baseline_3d(m, ds, seed=s, n_steps=N_STEPS, device="cuda")
            assert st.get("auxiliaries_deleted") is True
            pr = evaluate_model_probes(model, ps, device="cuda")
            assert pr["probe_suite_sha256"] == p5_cs_sha and pr["unseen_test_clip_chance"] == p5_cs_ch and pr["null_max_phys_drift_m"] == 0.0
            ro = evaluate_multistep_rollout_probes(model, ps, horizons=(1, 5, 10), device="cuda")
            bc = train_and_eval_frozen_bc(model, backbone, demos, "cube_single", "test", tasks_by_s[s], seed=s, device="cuda")
            p5_inits = tuple(e["init_err"] for e in p5_cs["runs"]["vit_fcg_jepa_v2"][str(s)]["bc"]["episodes"])
            assert tuple(e["init_err"] for e in bc["episodes"]) == p5_inits
            cs_slot["runs"].setdefault(m, {})[str(s)] = {
                "method": m, "seed": s, "wall_sec": round(time.perf_counter() - t0, 2),
                "train_stats": st, "probes": pr, "rollout": ro, "bc": bc,
            }
            cs_slot["summary"] = _summarize_env(cs_slot["runs"], v31_cs_runs, _extract_cs)
            _save_json(OUT_PATH, data)
            print(
                f"  [T_COMP CS {m:10s} s={s}] tr={st['train_time_sec']:5.1f}s frames={st['total_encoder_frames']} | "
                f"c0={pr['unseen_cube0_dormant_r2']:+.3f} arm={pr['unseen_arm_xyz_r2']:.3f} grip={pr['unseen_arm_grip_r2']:+.3f} | "
                f"xvid={pr['unseen_xvid_inv']:.3f} null={pr['unseen_null_drift']:.3f} clip={pr['unseen_test_clip_acc']:.3f} | "
                f"k5_c0={ro['rollout_k5_cube0_r2']:+.3f} | BC ever={bc['ever_success_rate']:.2f} prog={bc['mean_obj_progress']:+.3f}",
                flush=True,
            )
            del model; gc.collect(); torch.cuda.empty_cache()
        del ds, ps, demos; gc.collect(); torch.cuda.empty_cache()

    if all(str(s) in cs_slot["runs"].get(m, {}) for m in METHODS for s in SEEDS):
        v31_fresh = _load_json(PHASE6_V31_PATH).get("envs", {}).get("cube_single_davis", {}).get("runs", {})
        cs_slot["summary"] = _summarize_env(cs_slot["runs"], v31_fresh, _extract_cs)
        cs_slot["parity_verified"] = {
            "probe_suite_sha256": p5_cs_sha, "matches_phase5_sha256": True,
            "unseen_test_clip_chance": p5_cs_ch, "null_max_phys_drift_m": 0.0,
            "init_err_matches_phase5": True, "auxiliaries_deleted": True,
            "n_methods": len(METHODS), "n_seeds": len(SEEDS),
        }
        _save_json(OUT_PATH, data)
        print(f"\nT_COMPUTE COMPLETE -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
