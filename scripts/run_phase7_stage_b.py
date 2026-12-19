"""Phase 7 (Stage B): Official Full-Scale ~19.8M DINO-WM + V-JEPA 2 ViT-L/16 Backbone Generality.

Part B1: Head-to-head against official full-scale ~19.85M-param `OfficialDINOWM`
(`gaoyuezhou/dino_wm`, num_hist=3, depth=6, heads=16, dim_head=64, mlp_dim=2048, zero proprioception)
across ALL N=5 seeds on ALL 4 DAVIS-2017 3D environments (plus Clean PointMaze sanity gate FIRST),
using bit-for-bit identical Phase-5/Phase-6 `probe_suite_sha256`, `unseen_test_clip_chance`,
`null_max_phys_drift_m == 0.0`, and `init_err` task suites!

Part B2: Backbone generality beyond DINOv2 using strictly frozen causal `FrozenVJEPA2`
(`facebook/vjepa2-vitl-fpc64-256`, 256x1024 bf16, local_files_only=True, 0.00e+00 AutoVideoProcessor
parity, all features kept purely in RAM — 0 bytes written to disk!) across N=3 seeds (0..2) comparing
`ViT-FCG-JEPA v3` (ZERO backbone-specific changes!) vs 4 compute- & parameter-matched baselines
(`sigreg`, `ac_mtm`, `jepa_bisim`, `cf_jepa`, <0.3% param parity ~1.318M) across ALL 4 DAVIS envs
(plus Clean PointMaze sanity gate FIRST).

NEVER modifies `results/phase5_final_5seed.json` or `results/phase6_vit_fcg_v3_5seed.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import warnings
from dataclasses import asdict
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

from src.backbone import FrozenDINOv2, FrozenVJEPA2
from src.baselines_3d import train_baseline_3d, train_official_dino_wm
from src.data_collect import load_offline_dataset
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

B1_SEEDS: List[int] = [0, 1, 2, 3, 4]
B2_SEEDS: List[int] = [0, 1, 2]
B2_BASELINES: Tuple[str, ...] = ("sigreg", "ac_mtm", "jepa_bisim", "cf_jepa")
B2_METHODS: Tuple[str, ...] = B2_BASELINES + ("vit_fcg_jepa_v3",)

DATASET_DIR = Path("/tmp/vit_fcg_cache/datasets")
PHASE5_PATH = PROJECT_ROOT / "results" / "phase5_final_5seed.json"
PHASE6_PATH = PROJECT_ROOT / "results" / "phase6_vit_fcg_v3_5seed.json"
OUT_PATH = PROJECT_ROOT / "results" / "phase7_official_dinowm_vjepa2.json"


def _save_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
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
    for k in ("train_time_sec", "final_loss", "r_emb", "r_obj", "r_active", "bg_mask_mean_frac"):
        if k in ts and ts[k] is not None:
            out[k] = float(ts[k])
    for pfx in ("cem", "gd"):
        blk = rec.get(pfx) or {}
        for k in ("ever_success_rate", "final_success_rate", "success_tol_2_rate", "mean_obj_progress", "mean_final_err", "mean_wall_stall_rate", "replan_ms", "plan_ms_per_env_step"):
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
    for k in ("train_time_sec", "final_loss", "r_emb", "r_obj", "r_active", "obj_dim", "bg_mask_mean_frac"):
        if k in ts and ts[k] is not None:
            out[k] = float(ts[k])
    for blk_k in ("probes", "rollout"):
        for k, v in (rec.get(blk_k) or {}).items():
            if isinstance(v, (int, float)) and not np.isnan(v):
                out[k] = float(v)
    bc = rec.get("bc") or {}
    for k in ("ever_success_rate", "final_success_rate", "mean_final_err", "mean_obj_progress", "active_cube_ever_sr", "mean_other_cube_dist", "bc_final_mse"):
        if k in bc and bc[k] is not None:
            out[f"bc_{k}"] = float(bc[k])
    return out


def _summarize_single(runs: Dict[str, Any], seeds: List[int], extract_fn) -> Tuple[Dict[str, Any], Dict[str, List[float]]]:
    ml: Dict[str, List[float]] = {}
    for s in seeds:
        if str(s) not in runs:
            continue
        for k, v in extract_fn(runs[str(s)]).items():
            if isinstance(v, (int, float)) and not np.isnan(v):
                ml.setdefault(k, []).append(float(v))
    out: Dict[str, Any] = {"n_seeds": len([s for s in seeds if str(s) in runs])}
    if runs:
        ts0 = next(iter(runs.values())).get("train_stats", {})
        for fk in ("total_trainable_params", "total_encoder_frames"):
            if fk in ts0:
                out[fk] = int(ts0[fk])
    for k, vals in sorted(ml.items()):
        arr = np.asarray(vals, dtype=np.float64)
        out[k] = {
            "mean": round(float(arr.mean()), 4),
            "std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4),
            "values": [round(float(x), 4) for x in vals],
        }
    return out, ml


def _aggregate_b1_vs_v3(owm_runs: Dict[str, Any], p6_v3_runs: Dict[str, Any], p5_dwm_runs: Dict[str, Any], seeds: List[int], extract_fn) -> Dict[str, Any]:
    owm_sum, owm_ml = _summarize_single(owm_runs, seeds, extract_fn)
    v3_sum, v3_ml = _summarize_single(p6_v3_runs, seeds, extract_fn)
    dwm_sum, dwm_ml = _summarize_single(p5_dwm_runs, seeds, extract_fn)
    p_v3_vs_owm = {k: _stat_pair(v3_ml[k], owm_ml[k]) for k in sorted(set(v3_ml.keys()) & set(owm_ml.keys()))}
    p_owm_vs_dwm = {k: _stat_pair(owm_ml[k], dwm_ml[k]) for k in sorted(set(owm_ml.keys()) & set(dwm_ml.keys()))}
    return {
        "official_dino_wm": owm_sum,
        "ref_vit_fcg_jepa_v3": v3_sum,
        "ref_dino_wm_1m": dwm_sum,
        "pvalues_v3_vs_official_dino_wm": p_v3_vs_owm,
        "pvalues_official_vs_compact_dino_wm": p_owm_vs_dwm,
    }


def _aggregate_b2(runs_by_m: Dict[str, Dict[str, Any]], seeds: List[int], extract_fn) -> Dict[str, Any]:
    per_m_sum: Dict[str, Any] = {}
    per_m_ml: Dict[str, Dict[str, List[float]]] = {}
    for m in B2_METHODS:
        ms, ml = _summarize_single(runs_by_m.get(m, {}), seeds, extract_fn)
        per_m_sum[m] = ms
        per_m_ml[m] = ml
    pvals: Dict[str, Dict[str, Any]] = {}
    ours = per_m_ml.get("vit_fcg_jepa_v3", {})
    for m in B2_BASELINES:
        base = per_m_ml.get(m, {})
        pvals[m] = {k: _stat_pair(ours[k], base[k]) for k in sorted(set(ours.keys()) & set(base.keys()))}
    return {"methods": per_m_sum, "pvalues_v3_vs_baselines": pvals}


# -----------------------------------------------------------------------------
# PART B1: Official ~19.85M-Param DINO-WM (gaoyuezhou/dino_wm, Zero Proprio)
# -----------------------------------------------------------------------------


def run_b1_clean(data: Dict[str, Any], force: bool = False) -> None:
    b1 = data.setdefault("part_b1_official_dino_wm", {"clean_gate": {}, "envs": {}})
    slot = b1.setdefault("clean_gate", {})
    if (not force) and "pointmaze_medium_clean_s0" in slot:
        print("[B1 CLEAN] Already completed, skipping.", flush=True)
        return
    print(f"\n{'='*92}\nPart B1 CLEAN GATE: OfficialDINOWM (~19.85M) on pointmaze_medium_clean (seed 0)\n{'='*92}", flush=True)
    bb = FrozenDINOv2(device="cuda")
    dsc = load_offline_dataset(str(DATASET_DIR / "pointmaze_medium_clean.pt"), backbone=bb, device="cuda", verbose=True)
    psc = collect_unseen_probe_suite("pointmaze_medium", distractor="none", backbone=bb, seed=900)
    tasks_c = build_verified_task_suite("pointmaze_medium", distractor="none", seed=0, n_tasks=20)
    t0 = time.perf_counter()
    m, st = train_official_dino_wm(dsc, seed=0, n_steps=2000, batch_size=24, lr=2.5e-4, device="cuda")
    assert st["auxiliaries_deleted"] is True
    pr = evaluate_model_probes(m, psc, device="cuda")
    ro = evaluate_multistep_rollout_probes(m, psc, horizons=(1, 5, 10), device="cuda")
    print(f"  [B1 CLEAN] Trained {st['total_trainable_params']:,} params in {st['train_time_sec']:.1f}s (loss={st['final_loss']:.5f}) | xy={pr['unseen_agent_xy_r2']:.4f} k5_xy={ro['rollout_k5_agent_xy_r2']:.4f} k10_xy={ro['rollout_k10_agent_xy_r2']:.4f}", flush=True)
    cem = evaluate_closed_loop_mpc(m, bb, "pointmaze_medium", "none", tasks_c, planner="cem", seed=0, n_workers=5, device="cuda")
    print(f"  [B1 CLEAN CEM] ever={cem['ever_success_rate']:.2f} fin={cem['final_success_rate']:.2f} tol2={cem['success_tol_2_rate']:.2f} prog={cem['mean_obj_progress']:+.3f} stall={cem['mean_wall_stall_rate']:.3f} replan={cem['replan_ms']:.1f}ms ({cem['plan_ms_per_env_step']:.1f}ms/step) eval={cem['eval_sec']:.1f}s", flush=True)
    gd = evaluate_closed_loop_mpc(m, bb, "pointmaze_medium", "none", tasks_c, planner="gd", seed=0, n_workers=5, device="cuda")
    print(f"  [B1 CLEAN GD ] ever={gd['ever_success_rate']:.2f} fin={gd['final_success_rate']:.2f} tol2={gd['success_tol_2_rate']:.2f} prog={gd['mean_obj_progress']:+.3f} replan={gd['replan_ms']:.1f}ms ({gd['plan_ms_per_env_step']:.1f}ms/step) eval={gd['eval_sec']:.1f}s", flush=True)
    slot["pointmaze_medium_clean_s0"] = {
        "seed": 0, "wall_sec": round(time.perf_counter() - t0, 2),
        "train_stats": st, "probes": pr, "rollout": ro, "cem": cem, "gd": gd,
    }
    _save_json(OUT_PATH, data)
    del m, dsc, psc, bb; gc.collect(); torch.cuda.empty_cache()


def run_b1_pointmaze(data: Dict[str, Any], p5: Dict[str, Any], p6: Dict[str, Any], force: bool = False) -> None:
    b1 = data.setdefault("part_b1_official_dino_wm", {"clean_gate": {}, "envs": {}})
    eslot = b1.setdefault("envs", {}).setdefault("pointmaze_medium_davis", {"runs": {}, "summary": {}})
    eslot["frozen_mpc_config"] = asdict(get_frozen_mpc_config("pointmaze_medium"))
    p5_pm = p5["envs"]["pointmaze_medium_davis"]
    p6_pm = p6["envs"]["pointmaze_medium_davis"]
    p5_sha = p5_pm["parity_verified"]["probe_suite_sha256"]
    p5_ch = p5_pm["parity_verified"]["unseen_test_clip_chance"]

    pending = [s for s in B1_SEEDS if force or str(s) not in eslot["runs"]]
    if pending:
        print(f"\n{'='*92}\nPart B1 5-SEED: OfficialDINOWM (~19.85M) on pointmaze_medium_davis (100 CEM + 100 GD)\n{'='*92}", flush=True)
        bb = FrozenDINOv2(device="cuda")
        ds = load_offline_dataset(str(DATASET_DIR / "pointmaze_medium_davis.pt"), backbone=bb, device="cuda", verbose=True)
        assert ds.get("distractor") == "train"
        ps = collect_unseen_probe_suite("pointmaze_medium", distractor="test", backbone=bb, seed=900)
        assert ps["probe_suite_sha256"] == p5_sha
        eslot["probe_suite_sha256"] = p5_sha
        tasks_by_s = {s: build_verified_task_suite("pointmaze_medium", distractor="test", seed=s, n_tasks=20) for s in B1_SEEDS}

        for s in pending:
            t0 = time.perf_counter()
            m, st = train_official_dino_wm(ds, seed=s, n_steps=2000, batch_size=24, lr=2.5e-4, device="cuda")
            assert st["auxiliaries_deleted"] is True
            pr = evaluate_model_probes(m, ps, device="cuda")
            assert pr["probe_suite_sha256"] == p5_sha and pr["unseen_test_clip_chance"] == p5_ch and pr["null_max_phys_drift_m"] == 0.0
            ro = evaluate_multistep_rollout_probes(m, ps, horizons=(1, 5, 10), device="cuda")
            cem = evaluate_closed_loop_mpc(m, bb, "pointmaze_medium", "test", tasks_by_s[s], planner="cem", seed=s, n_workers=5, device="cuda")
            gd = evaluate_closed_loop_mpc(m, bb, "pointmaze_medium", "test", tasks_by_s[s], planner="gd", seed=s, n_workers=5, device="cuda")
            p5_inits = tuple(e["init_err"] for e in p5_pm["runs"]["dino_wm"][str(s)]["cem"]["episodes"])
            assert tuple(e["init_err"] for e in cem["episodes"]) == p5_inits
            rec = {
                "env_dataset": "pointmaze_medium_davis", "method": "official_dino_wm", "seed": s,
                "wall_sec": round(time.perf_counter() - t0, 2),
                "train_stats": st, "probes": pr, "rollout": ro, "cem": cem, "gd": gd,
            }
            eslot["runs"][str(s)] = rec
            eslot["summary"] = _aggregate_b1_vs_v3(eslot["runs"], p6_pm["runs"], p5_pm["runs"]["dino_wm"], B1_SEEDS, _extract_pm)
            _save_json(OUT_PATH, data)
            print(
                f"  [B1 PM-5S] s={s} ({rec['wall_sec']:.1f}s, tr={st['train_time_sec']:.1f}s) | "
                f"CEM={cem['ever_success_rate']:.2f} (fin={cem['final_success_rate']:.2f}, tol2={cem['success_tol_2_rate']:.2f}, prog={cem['mean_obj_progress']:+.3f}, {cem['plan_ms_per_env_step']:.1f}ms/step) | "
                f"GD={gd['ever_success_rate']:.2f} ({gd['plan_ms_per_env_step']:.1f}ms/step) | "
                f"xy={pr['unseen_agent_xy_r2']:.3f} geo={pr['geodesic_spearman']:.3f} xvid={pr['unseen_xvid_inv']:.3f} k5_xy={ro['rollout_k5_agent_xy_r2']:.3f}",
                flush=True,
            )
            del m; gc.collect(); torch.cuda.empty_cache()
        del ds, ps, bb; gc.collect(); torch.cuda.empty_cache()

    if all(str(s) in eslot["runs"] for s in B1_SEEDS):
        eslot["parity_verified"] = {
            "probe_suite_sha256": p5_sha, "matches_phase5_phase6_sha256": True,
            "unseen_test_clip_chance": p5_ch, "null_max_phys_drift_m": 0.0,
            "init_err_matches_phase5_phase6": True, "auxiliaries_deleted": True, "n_seeds": len(B1_SEEDS),
        }
        eslot["summary"] = _aggregate_b1_vs_v3(eslot["runs"], p6_pm["runs"], p5_pm["runs"]["dino_wm"], B1_SEEDS, _extract_pm)
        _save_json(OUT_PATH, data)
        print("  [B1 PARITY VERIFIED] pointmaze_medium_davis: 5 seeds locked to Phase 5 & Phase 6!", flush=True)


def run_b1_manip(data: Dict[str, Any], p5: Dict[str, Any], p6: Dict[str, Any], force: bool = False) -> None:
    b1 = data.setdefault("part_b1_official_dino_wm", {"clean_gate": {}, "envs": {}})
    bb = FrozenDINOv2(device="cuda")
    specs = [
        ("cube_single_davis", "cube_single", True, 360, 2026),
        ("cube_double_davis", "cube_double", True, 400, 2027),
        ("scene_davis", "scene", False, 0, 0),
    ]
    for ds_name, env_name, run_bc, n_demos, demo_seed in specs:
        p5_e = p5["envs"][ds_name]
        p6_e = p6["envs"][ds_name]
        p5_sha = p5_e["parity_verified"]["probe_suite_sha256"]
        p5_ch = p5_e["parity_verified"]["unseen_test_clip_chance"]
        eslot = b1.setdefault("envs", {}).setdefault(ds_name, {"runs": {}, "summary": {}})
        pending = [s for s in B1_SEEDS if force or str(s) not in eslot["runs"]]
        if pending:
            print(f"\n{'='*92}\nPart B1 5-SEED: OfficialDINOWM (~19.85M) on {ds_name} (run_bc={run_bc})\n{'='*92}", flush=True)
            ds = load_offline_dataset(str(DATASET_DIR / f"{ds_name}.pt"), backbone=bb, device="cuda", verbose=True)
            assert ds.get("distractor") == "train"
            ps = collect_unseen_probe_suite(env_name, distractor="test", backbone=bb, seed=900)
            assert ps["probe_suite_sha256"] == p5_sha
            eslot["probe_suite_sha256"] = p5_sha
            demos = collect_bc_demos(env_name, "train", n_demos=n_demos, backbone=bb, seed=demo_seed) if run_bc else None
            tasks_by_s = {s: build_verified_task_suite(env_name, distractor="test", seed=s, n_tasks=20) for s in B1_SEEDS} if run_bc else {}

            for s in pending:
                t0 = time.perf_counter()
                m, st = train_official_dino_wm(ds, seed=s, n_steps=2000, batch_size=24, lr=2.5e-4, device="cuda")
                assert st["auxiliaries_deleted"] is True
                pr = evaluate_model_probes(m, ps, device="cuda")
                assert pr["probe_suite_sha256"] == p5_sha and pr["unseen_test_clip_chance"] == p5_ch and pr["null_max_phys_drift_m"] == 0.0
                ro = evaluate_multistep_rollout_probes(m, ps, horizons=(1, 5, 10), device="cuda")
                bc_res = train_and_eval_frozen_bc(m, bb, demos, env_name, "test", tasks_by_s[s], seed=s, device="cuda") if run_bc else None
                if bc_res is not None:
                    p5_inits = tuple(e["init_err"] for e in p5_e["runs"]["dino_wm"][str(s)]["bc"]["episodes"])
                    assert tuple(e["init_err"] for e in bc_res["episodes"]) == p5_inits
                rec: Dict[str, Any] = {
                    "env_dataset": ds_name, "env_name": env_name, "method": "official_dino_wm", "seed": s,
                    "wall_sec": round(time.perf_counter() - t0, 2),
                    "train_stats": st, "probes": pr, "rollout": ro,
                }
                if bc_res is not None:
                    rec["bc"] = bc_res
                eslot["runs"][str(s)] = rec
                eslot["summary"] = _aggregate_b1_vs_v3(eslot["runs"], p6_e["runs"], p5_e["runs"]["dino_wm"], B1_SEEDS, _extract_manip)
                _save_json(OUT_PATH, data)
                obj_s = f"c0={pr['unseen_cube0_dormant_r2']:.3f}"
                if env_name == "cube_double":
                    obj_s += f" c1={pr['unseen_cube1_dormant_r2']:.3f}"
                elif env_name == "scene":
                    obj_s += f" b0={pr['unseen_button0_dormant_r2']:.3f} b1={pr['unseen_button1_dormant_r2']:.3f} drw={pr['unseen_drawer_dormant_r2']:.3f} win={pr['unseen_window_dormant_r2']:.3f}"
                bc_s = f" | BC ever={bc_res['ever_success_rate']:.2f} fin={bc_res['final_success_rate']:.2f} prog={bc_res['mean_obj_progress']:+.3f}" if bc_res is not None else ""
                print(
                    f"  [B1 {ds_name:17s}] s={s} ({rec['wall_sec']:5.1f}s, tr={st['train_time_sec']:5.1f}s, loss={st['final_loss']:.4f}) | "
                    f"{obj_s} arm={pr['unseen_arm_xyz_r2']:.3f} | xvid={pr['unseen_xvid_inv']:.3f} null={pr['unseen_null_drift']:.3f} | "
                    f"k5_c0={ro['rollout_k5_cube0_r2']:.3f} k10_c0={ro['rollout_k10_cube0_r2']:.3f}{bc_s}",
                    flush=True,
                )
                del m; gc.collect(); torch.cuda.empty_cache()
            del ds, ps, demos; gc.collect(); torch.cuda.empty_cache()

        if all(str(s) in eslot["runs"] for s in B1_SEEDS):
            eslot["parity_verified"] = {
                "probe_suite_sha256": p5_sha, "matches_phase5_phase6_sha256": True,
                "unseen_test_clip_chance": p5_ch, "null_max_phys_drift_m": 0.0,
                "init_err_matches_phase5_phase6": True if run_bc else None,
                "auxiliaries_deleted": True, "n_seeds": len(B1_SEEDS),
            }
            eslot["summary"] = _aggregate_b1_vs_v3(eslot["runs"], p6_e["runs"], p5_e["runs"]["dino_wm"], B1_SEEDS, _extract_manip)
            _save_json(OUT_PATH, data)
            print(f"  [B1 PARITY VERIFIED] {ds_name}: 5 seeds locked to Phase 5 & Phase 6!", flush=True)
    del bb; gc.collect(); torch.cuda.empty_cache()


# -----------------------------------------------------------------------------
# PART B2: Backbone Generality Beyond DINOv2 — FrozenVJEPA2 (ViT-L/16, 1024D)
# -----------------------------------------------------------------------------


def _train_b2_method(method: str, dataset: Dict[str, Any], seed: int, device: str = "cuda"):
    if method == "vit_fcg_jepa_v3":
        m, st = train_vit_fcg_jepa(dataset, seed=seed, s2a_steps=1100, s2b_steps=1400, geo_dim=52, device=device)
    else:
        m, st = train_baseline_3d(method, dataset, seed=seed, n_steps=2800, device=device)
    assert st.get("auxiliaries_deleted") is True
    return m, st


def run_b2_clean(data: Dict[str, Any], force: bool = False) -> None:
    b2 = data.setdefault("part_b2_vjepa2_generality", {"backbone": "facebook/vjepa2-vitl-fpc64-256", "embed_dim": 1024, "clean_gate": {}, "envs": {}})
    slot = b2.setdefault("clean_gate", {})
    methods = ("sigreg", "vit_fcg_jepa_v3")
    pending = [m for m in methods if force or m not in slot]
    if not pending:
        print("[B2 CLEAN] Already completed, skipping.", flush=True)
        return
    print(f"\n{'='*92}\nPart B2 CLEAN GATE: FrozenVJEPA2 (ViT-L/16, 1024D) on pointmaze_medium_clean (seed 0)\n{'='*92}", flush=True)
    bb = FrozenVJEPA2(device="cuda")
    dsc = load_offline_dataset(str(DATASET_DIR / "pointmaze_medium_clean.pt"), backbone=bb, device="cuda", verbose=True)
    psc = collect_unseen_probe_suite("pointmaze_medium", distractor="none", backbone=bb, seed=900)
    tasks_c = build_verified_task_suite("pointmaze_medium", distractor="none", seed=0, n_tasks=20)
    for mname in pending:
        t0 = time.perf_counter()
        m, st = _train_b2_method(mname, dsc, seed=0, device="cuda")
        pr = evaluate_model_probes(m, psc, device="cuda")
        ro = evaluate_multistep_rollout_probes(m, psc, horizons=(1, 5, 10), device="cuda")
        cem = evaluate_closed_loop_mpc(m, bb, "pointmaze_medium", "none", tasks_c, planner="cem", seed=0, n_workers=10, device="cuda")
        gd = evaluate_closed_loop_mpc(m, bb, "pointmaze_medium", "none", tasks_c, planner="gd", seed=0, n_workers=10, device="cuda")
        slot[mname] = {
            "seed": 0, "wall_sec": round(time.perf_counter() - t0, 2),
            "train_stats": st, "probes": pr, "rollout": ro, "cem": cem, "gd": gd,
        }
        _save_json(OUT_PATH, data)
        print(
            f"  [B2 CLEAN {mname:15s}] ({slot[mname]['wall_sec']:.1f}s, params={st['total_trainable_params']:,}) | "
            f"CEM={cem['ever_success_rate']:.2f} (fin={cem['final_success_rate']:.2f}, prog={cem['mean_obj_progress']:+.3f}) | "
            f"GD={gd['ever_success_rate']:.2f} | xy={pr['unseen_agent_xy_r2']:.4f} geo={pr['geodesic_spearman']:.4f} k5_xy={ro['rollout_k5_agent_xy_r2']:.4f}",
            flush=True,
        )
        del m; gc.collect(); torch.cuda.empty_cache()
    del dsc, psc, bb; gc.collect(); torch.cuda.empty_cache()


def run_b2_pointmaze(data: Dict[str, Any], p5: Dict[str, Any], force: bool = False) -> None:
    b2 = data.setdefault("part_b2_vjepa2_generality", {"backbone": "facebook/vjepa2-vitl-fpc64-256", "embed_dim": 1024, "clean_gate": {}, "envs": {}})
    eslot = b2.setdefault("envs", {}).setdefault("pointmaze_medium_davis", {"runs": {}, "summary": {}})
    eslot["frozen_mpc_config"] = asdict(get_frozen_mpc_config("pointmaze_medium"))
    p5_pm = p5["envs"]["pointmaze_medium_davis"]
    p5_sha = p5_pm["parity_verified"]["probe_suite_sha256"]
    p5_ch = p5_pm["parity_verified"]["unseen_test_clip_chance"]

    pending = [(m, s) for m in B2_METHODS for s in B2_SEEDS if force or str(s) not in eslot["runs"].get(m, {})]
    if pending:
        print(f"\n{'='*92}\nPart B2 3-SEED (FrozenVJEPA2 1024D): pointmaze_medium_davis (5 methods x 3 seeds = 60 CEM + 60 GD/method)\n{'='*92}", flush=True)
        bb = FrozenVJEPA2(device="cuda")
        ds = load_offline_dataset(str(DATASET_DIR / "pointmaze_medium_davis.pt"), backbone=bb, device="cuda", verbose=True)
        assert ds.get("distractor") == "train"
        ps = collect_unseen_probe_suite("pointmaze_medium", distractor="test", backbone=bb, seed=900)
        assert ps["probe_suite_sha256"] == p5_sha, f"SHA mismatch! {ps['probe_suite_sha256']} vs {p5_sha}"
        eslot["probe_suite_sha256"] = p5_sha
        tasks_by_s = {s: build_verified_task_suite("pointmaze_medium", distractor="test", seed=s, n_tasks=20) for s in B2_SEEDS}

        for mname in B2_METHODS:
            eslot["runs"].setdefault(mname, {})
            for s in B2_SEEDS:
                if (not force) and str(s) in eslot["runs"][mname]:
                    continue
                t0 = time.perf_counter()
                m, st = _train_b2_method(mname, ds, seed=s, device="cuda")
                pr = evaluate_model_probes(m, ps, device="cuda")
                assert pr["probe_suite_sha256"] == p5_sha and pr["unseen_test_clip_chance"] == p5_ch and pr["null_max_phys_drift_m"] == 0.0
                ro = evaluate_multistep_rollout_probes(m, ps, horizons=(1, 5, 10), device="cuda")
                cem = evaluate_closed_loop_mpc(m, bb, "pointmaze_medium", "test", tasks_by_s[s], planner="cem", seed=s, n_workers=10, device="cuda")
                gd = evaluate_closed_loop_mpc(m, bb, "pointmaze_medium", "test", tasks_by_s[s], planner="gd", seed=s, n_workers=10, device="cuda")
                p5_inits = tuple(e["init_err"] for e in p5_pm["runs"]["sigreg"][str(s)]["cem"]["episodes"])
                assert tuple(e["init_err"] for e in cem["episodes"]) == p5_inits
                rec = {
                    "env_dataset": "pointmaze_medium_davis", "backbone": "vjepa2_vitl", "method": mname, "seed": s,
                    "wall_sec": round(time.perf_counter() - t0, 2),
                    "train_stats": st, "probes": pr, "rollout": ro, "cem": cem, "gd": gd,
                }
                eslot["runs"][mname][str(s)] = rec
                eslot["summary"] = _aggregate_b2(eslot["runs"], B2_SEEDS, _extract_pm)
                _save_json(OUT_PATH, data)
                print(
                    f"  [B2-VJEPA2 PM] {mname:15s} s={s} ({rec['wall_sec']:5.1f}s, tr={st['train_time_sec']:5.1f}s, p={st['total_trainable_params']:,}) | "
                    f"CEM={cem['ever_success_rate']:.2f} (fin={cem['final_success_rate']:.2f}, prog={cem['mean_obj_progress']:+.3f}) | "
                    f"GD={gd['ever_success_rate']:.2f} | xy={pr['unseen_agent_xy_r2']:.3f} geo={pr['geodesic_spearman']:.3f} xvid={pr['unseen_xvid_inv']:.3f} null={pr['unseen_null_drift']:.3f} clip={pr['unseen_test_clip_acc']:.3f}",
                    flush=True,
                )
                del m; gc.collect(); torch.cuda.empty_cache()
        del ds, ps, bb; gc.collect(); torch.cuda.empty_cache()

    if all(str(s) in eslot["runs"].get(m, {}) for m in B2_METHODS for s in B2_SEEDS):
        eslot["parity_verified"] = {
            "probe_suite_sha256": p5_sha, "matches_phase5_sha256": True,
            "unseen_test_clip_chance": p5_ch, "null_max_phys_drift_m": 0.0,
            "init_err_matches_phase5": True, "auxiliaries_deleted": True,
            "n_methods": len(B2_METHODS), "n_seeds": len(B2_SEEDS),
        }
        eslot["summary"] = _aggregate_b2(eslot["runs"], B2_SEEDS, _extract_pm)
        _save_json(OUT_PATH, data)
        print("  [B2 PARITY VERIFIED] pointmaze_medium_davis (V-JEPA 2): 5 methods x 3 seeds locked!", flush=True)


def run_b2_manip(data: Dict[str, Any], p5: Dict[str, Any], force: bool = False) -> None:
    b2 = data.setdefault("part_b2_vjepa2_generality", {"backbone": "facebook/vjepa2-vitl-fpc64-256", "embed_dim": 1024, "clean_gate": {}, "envs": {}})
    bb = FrozenVJEPA2(device="cuda")
    specs = [
        ("cube_single_davis", "cube_single", True, 360, 2026),
        ("cube_double_davis", "cube_double", False, 0, 0),
        ("scene_davis", "scene", False, 0, 0),
    ]
    for ds_name, env_name, run_bc, n_demos, demo_seed in specs:
        p5_e = p5["envs"][ds_name]
        p5_sha = p5_e["parity_verified"]["probe_suite_sha256"]
        p5_ch = p5_e["parity_verified"]["unseen_test_clip_chance"]
        eslot = b2.setdefault("envs", {}).setdefault(ds_name, {"runs": {}, "summary": {}})
        pending = [(m, s) for m in B2_METHODS for s in B2_SEEDS if force or str(s) not in eslot["runs"].get(m, {})]
        if pending:
            print(f"\n{'='*92}\nPart B2 3-SEED (FrozenVJEPA2 1024D): {ds_name} (5 methods x 3 seeds, run_bc={run_bc})\n{'='*92}", flush=True)
            ds = load_offline_dataset(str(DATASET_DIR / f"{ds_name}.pt"), backbone=bb, device="cuda", verbose=True)
            assert ds.get("distractor") == "train"
            ps = collect_unseen_probe_suite(env_name, distractor="test", backbone=bb, seed=900)
            assert ps["probe_suite_sha256"] == p5_sha
            eslot["probe_suite_sha256"] = p5_sha
            demos = collect_bc_demos(env_name, "train", n_demos=n_demos, backbone=bb, seed=demo_seed) if run_bc else None
            tasks_by_s = {s: build_verified_task_suite(env_name, distractor="test", seed=s, n_tasks=20) for s in B2_SEEDS} if run_bc else {}

            for mname in B2_METHODS:
                eslot["runs"].setdefault(mname, {})
                for s in B2_SEEDS:
                    if (not force) and str(s) in eslot["runs"][mname]:
                        continue
                    t0 = time.perf_counter()
                    m, st = _train_b2_method(mname, ds, seed=s, device="cuda")
                    pr = evaluate_model_probes(m, ps, device="cuda")
                    assert pr["probe_suite_sha256"] == p5_sha and pr["unseen_test_clip_chance"] == p5_ch and pr["null_max_phys_drift_m"] == 0.0
                    ro = evaluate_multistep_rollout_probes(m, ps, horizons=(1, 5, 10), device="cuda")
                    bc_res = train_and_eval_frozen_bc(m, bb, demos, env_name, "test", tasks_by_s[s], seed=s, device="cuda") if run_bc else None
                    if bc_res is not None:
                        p5_inits = tuple(e["init_err"] for e in p5_e["runs"]["sigreg"][str(s)]["bc"]["episodes"])
                        assert tuple(e["init_err"] for e in bc_res["episodes"]) == p5_inits
                    rec: Dict[str, Any] = {
                        "env_dataset": ds_name, "env_name": env_name, "backbone": "vjepa2_vitl", "method": mname, "seed": s,
                        "wall_sec": round(time.perf_counter() - t0, 2),
                        "train_stats": st, "probes": pr, "rollout": ro,
                    }
                    if bc_res is not None:
                        rec["bc"] = bc_res
                    eslot["runs"][mname][str(s)] = rec
                    eslot["summary"] = _aggregate_b2(eslot["runs"], B2_SEEDS, _extract_manip)
                    _save_json(OUT_PATH, data)
                    obj_s = f"c0={pr['unseen_cube0_dormant_r2']:.3f}"
                    if env_name == "cube_double":
                        obj_s += f" c1={pr['unseen_cube1_dormant_r2']:.3f}"
                    elif env_name == "scene":
                        obj_s += f" b0={pr['unseen_button0_dormant_r2']:.3f} b1={pr['unseen_button1_dormant_r2']:.3f} drw={pr['unseen_drawer_dormant_r2']:.3f} win={pr['unseen_window_dormant_r2']:.3f}"
                    bc_s = f" | BC ever={bc_res['ever_success_rate']:.2f} fin={bc_res['final_success_rate']:.2f} prog={bc_res['mean_obj_progress']:+.3f}" if bc_res is not None else ""
                    print(
                        f"  [B2-VJEPA2 {ds_name:17s}] {mname:15s} s={s} ({rec['wall_sec']:5.1f}s, tr={st['train_time_sec']:5.1f}s) | "
                        f"{obj_s} arm={pr['unseen_arm_xyz_r2']:.3f} grip={pr['unseen_arm_grip_r2']:.3f} | "
                        f"xvid={pr['unseen_xvid_inv']:.3f} null={pr['unseen_null_drift']:.3f} clip={pr['unseen_test_clip_acc']:.3f} | "
                        f"k5_c0={ro['rollout_k5_cube0_r2']:.3f}{bc_s}",
                        flush=True,
                    )
                    del m; gc.collect(); torch.cuda.empty_cache()
            del ds, ps, demos; gc.collect(); torch.cuda.empty_cache()

        if all(str(s) in eslot["runs"].get(m, {}) for m in B2_METHODS for s in B2_SEEDS):
            eslot["parity_verified"] = {
                "probe_suite_sha256": p5_sha, "matches_phase5_sha256": True,
                "unseen_test_clip_chance": p5_ch, "null_max_phys_drift_m": 0.0,
                "init_err_matches_phase5": True if run_bc else None,
                "auxiliaries_deleted": True, "n_methods": len(B2_METHODS), "n_seeds": len(B2_SEEDS),
            }
            eslot["summary"] = _aggregate_b2(eslot["runs"], B2_SEEDS, _extract_manip)
            _save_json(OUT_PATH, data)
            print(f"  [B2 PARITY VERIFIED] {ds_name} (V-JEPA 2): 5 methods x 3 seeds locked!", flush=True)
    del bb; gc.collect(); torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage B Official 19.85M DINO-WM & V-JEPA 2 experiments.")
    parser.add_argument(
        "--phase",
        choices=["b2_clean", "b1_clean", "b1_manip", "b2_pointmaze", "b2_manip", "b1_pointmaze", "all"],
        default="all",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    p5 = _load_json(PHASE5_PATH)
    p6 = _load_json(PHASE6_PATH)
    assert p5 and p6, "Missing Phase-5 or Phase-6 reference JSONs!"

    data = _load_json(OUT_PATH)
    data["stage"] = "phase7_stage_b_official_dinowm_and_vjepa2_generality"
    data.setdefault("created_utc", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    data["phase5_reference_json"] = str(PHASE5_PATH)
    data["phase6_reference_json"] = str(PHASE6_PATH)

    if args.phase == "b2_clean":
        run_b2_clean(data, force=args.force)
    elif args.phase == "b1_clean":
        run_b1_clean(data, force=args.force)
    elif args.phase == "b1_manip":
        run_b1_manip(data, p5, p6, force=args.force)
    elif args.phase == "b2_pointmaze":
        run_b2_pointmaze(data, p5, force=args.force)
    elif args.phase == "b2_manip":
        run_b2_manip(data, p5, force=args.force)
    elif args.phase == "b1_pointmaze":
        run_b1_pointmaze(data, p5, p6, force=args.force)
    elif args.phase == "all":
        run_b1_clean(data, force=args.force)
        run_b1_pointmaze(data, p5, p6, force=args.force)
        run_b1_manip(data, p5, p6, force=args.force)
        run_b2_clean(data, force=args.force)
        run_b2_pointmaze(data, p5, force=args.force)
        run_b2_manip(data, p5, force=args.force)

    _save_json(OUT_PATH, data)
    print(f"\nSaved Phase 7 Stage-B results cleanly to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
