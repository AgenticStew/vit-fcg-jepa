"""Batch 2B — Part 3: T2 Properly Wired ViT-FCG-JEPA v3.1 Isolated Component Ablations (N=3 Seeds).

Fixes ALL 3 wiring bugs from Phase-5 ablations and surgically isolates EVERY v3.1 component
on `pointmaze_medium_davis` and `scene_davis` (exact Phase-5 SHA-256 & init_err parity!):

  Row 0  (reused): full_v31            — exact seeds 0..2 from results/phase6_vit_fcg_v31_5seed.json
  Row 1  (Stage 1.1): no_step11_vib    — conditioning_mode="naive_full_state"
  Row 2  (Stage 1.2): no_s12_prototypes— use_local_branch=False
  Row 3  (Stage 1.2): no_s12_pass2_merge — use_pass2_pursuit=False, use_site_merge=False
  Row 4  (Stage 2A):  true_skip_s2a    — true_skip_s2a=True (strictly default geo_dim=52!)
  Row 5  (Stage 2B):  no_parseval_ync  — use_parseval_ync=False ONLY
  Row 6  (v3 vs v3.1): no_knc_guard_v3 — use_knc_guard=False ONLY
  Row 7  (Stage 2B):  no_s2b_aug_nullsink — use_orth_noise=False, use_bg_cutmix=False,
                                             use_bg_attn_supp=False, use_null_sink=False
                                             (+ zero-shot OOD check on procedural_shapes & droid_rooms!)
  Row 8  (Stage 2B):  no_dormant_stasis— use_disent_stasis=False (scene_davis where obj_dim > 0)
  Row 9  (Stage 2B):  no_kinematic_comp— geo_dim=64, use_aux_inv=False (res_dim=0 on both envs!)
  Row 10 (Stage 2A/B): no_kurtosis_all — s2a_kwargs={"use_kurtosis": False}, use_s2b_kurtosis=False

Saves atomically to `/home/agentic_works/video-studio/projects/vit-fcg-jepa/results/phase9_t2_v31_ablations.json`.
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
from typing import Any, Callable, Dict, List, Optional, Tuple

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
from src.data_collect import load_offline_dataset
from src.eval_mpc_3d import (
    build_verified_task_suite,
    collect_unseen_probe_suite,
    evaluate_closed_loop_mpc,
    evaluate_model_probes,
    evaluate_multistep_rollout_probes,
)
from src.vit_fcg_jepa import train_vit_fcg_jepa

DATASET_DIR = Path("/tmp/vit_fcg_cache/datasets")
CKPT_V31_DIR = Path("/tmp/vit_fcg_cache/ckpts_v31")
PHASE5_PATH = PROJECT_ROOT / "results" / "phase5_final_5seed.json"
PHASE6_V31_PATH = PROJECT_ROOT / "results" / "phase6_vit_fcg_v31_5seed.json"
OUT_PATH = PROJECT_ROOT / "results" / "phase9_t2_v31_ablations.json"

SEEDS = [0, 1, 2]

ABLATION_SPECS: List[Tuple[str, str, Dict[str, Any], Tuple[str, ...]]] = [
    ("no_step11_vib", "Stage 1.1: naive_full_state instead of split-half VIB", {"s1_kwargs": {"conditioning_mode": "naive_full_state"}}, ("pointmaze_medium_davis", "scene_davis")),
    ("no_s12_prototypes", "Stage 1.2: global-only (no mobile prototypes/sites)", {"s1_kwargs": {"use_local_branch": False}}, ("pointmaze_medium_davis", "scene_davis")),
    ("no_s12_pass2_merge", "Stage 1.2: disable Pass-2 residual pursuit & moving-event site merge", {"s1_kwargs": {"use_pass2_pursuit": False, "use_site_merge": False}}, ("pointmaze_medium_davis", "scene_davis")),
    ("true_skip_s2a", "Stage 2A: true linear skip (direct y_ctrl -> z_geo, default geo_dim=52)", {"s2a_kwargs": {"true_skip_s2a": True}}, ("pointmaze_medium_davis", "scene_davis")),
    ("no_parseval_ync", "Stage 2B: disable Theorem-2 Parseval y_nc orthogonality ONLY", {"use_parseval_ync": False}, ("pointmaze_medium_davis", "scene_davis")),
    ("no_knc_guard_v3", "Stage 1.3: disable v3.1 unwhitened k_nc guard (exact v3 behavior)", {"s1_kwargs": {"use_knc_guard": False}}, ("pointmaze_medium_davis", "scene_davis")),
    ("no_s2b_aug_nullsink", "Stage 2B: disable P_perp noise, CutMix, bg-attn suppression & null-sink", {"use_orth_noise": False, "use_bg_cutmix": False, "use_bg_attn_supp": False, "use_null_sink": False}, ("pointmaze_medium_davis", "scene_davis")),
    ("no_dormant_stasis", "Stage 2B: disable dormant-object stasis loss (obj_dim > 0)", {"use_disent_stasis": False}, ("scene_davis",)),
    ("no_kinematic_comp", "Stage 2B: remove orthogonal kinematic complement (geo_dim=64, res_dim=0, no aux_inv)", {"geo_dim": 64, "use_aux_inv": False}, ("pointmaze_medium_davis", "scene_davis")),
    ("no_kurtosis_all", "Stage 2A+2B: uniform weights (disable innovation-kurtosis weighting)", {"s2a_kwargs": {"use_kurtosis": False}, "use_s2b_kurtosis": False}, ("pointmaze_medium_davis", "scene_davis")),
]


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
    pr, ro, cem, gd, st = rec["probes"], rec["rollout"], rec["cem"], rec["gd"], rec["train_stats"]
    return {
        "cem_ever_sr": float(cem["ever_success_rate"]),
        "cem_final_sr": float(cem["final_success_rate"]),
        "cem_progress": float(cem["mean_obj_progress"]),
        "gd_ever_sr": float(gd["ever_success_rate"]),
        "gd_final_sr": float(gd["final_success_rate"]),
        "unseen_agent_xy_r2": float(pr["unseen_agent_xy_r2"]),
        "geodesic_spearman": float(pr["geodesic_spearman"]),
        "unseen_xvid_inv": float(pr["unseen_xvid_inv"]),
        "unseen_null_drift": float(pr["unseen_null_drift"]),
        "unseen_test_clip_acc": float(pr["unseen_test_clip_acc"]),
        "rollout_k5_xy_r2": float(ro["rollout_k5_agent_xy_r2"]),
        "rollout_k10_xy_r2": float(ro["rollout_k10_agent_xy_r2"]),
        "k_nc_s2b": float(st.get("k_nc_s2b", st.get("k_nc", 0))),
        "s2b_orth": float(st.get("s2b_orth", 0.0)),
    }


def _extract_scene(rec: Dict[str, Any]) -> Dict[str, float]:
    pr, ro, st = rec["probes"], rec["rollout"], rec["train_stats"]
    c0 = float(pr["unseen_cube0_dormant_r2"])
    b0 = float(pr["unseen_button0_dormant_r2"])
    b1 = float(pr["unseen_button1_dormant_r2"])
    dr = float(pr["unseen_drawer_dormant_r2"])
    wi = float(pr["unseen_window_dormant_r2"])
    return {
        "unseen_cube0_dormant_r2": c0,
        "unseen_button0_dormant_r2": b0,
        "unseen_button1_dormant_r2": b1,
        "unseen_drawer_dormant_r2": dr,
        "unseen_window_dormant_r2": wi,
        "mean_5obj_dormant_r2": round(float(np.mean([c0, b0, b1, dr, wi])), 4),
        "unseen_arm_xyz_r2": float(pr["unseen_arm_xyz_r2"]),
        "unseen_arm_grip_r2": float(pr["unseen_arm_grip_r2"]),
        "unseen_xvid_inv": float(pr["unseen_xvid_inv"]),
        "unseen_null_drift": float(pr["unseen_null_drift"]),
        "unseen_test_clip_acc": float(pr["unseen_test_clip_acc"]),
        "arm_in_zobj_dormant_r2": float(pr.get("unseen_arm_in_zobj_dormant_r2", float("nan"))),
        "rollout_k5_cube0_r2": float(ro["rollout_k5_cube0_r2"]),
        "rollout_k5_drawer_r2": float(ro["rollout_k5_drawer_r2"]),
        "rollout_k5_window_r2": float(ro["rollout_k5_window_r2"]),
        "k_nc_s2b": float(st.get("k_nc_s2b", st.get("k_nc", 0))),
        "s2b_orth": float(st.get("s2b_orth", 0.0)),
    }


def _summarize_env(runs_by_row: Dict[str, Dict[str, Any]], extractor: Callable[[Dict[str, Any]], Dict[str, float]]) -> Dict[str, Any]:
    rows = list(runs_by_row.keys())
    per_r: Dict[str, Dict[str, List[float]]] = {}
    sm_r: Dict[str, Any] = {}
    all_keys: List[str] = []
    for rname in rows:
        rd = runs_by_row[rname]
        ex = [extractor(rd[str(s)]) for s in SEEDS if str(s) in rd]
        if not ex:
            continue
        if not all_keys:
            all_keys = list(ex[0].keys())
        ml = {k: [x[k] for x in ex if not np.isnan(x[k])] for k in all_keys}
        per_r[rname] = ml
        sm_r[rname] = {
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
    if "full_v31" in per_r:
        for rname in rows:
            if rname == "full_v31" or rname not in per_r:
                continue
            pvs[rname] = {
                k: _stat_pair(per_r["full_v31"][k], per_r[rname][k])
                for k in all_keys
                if len(per_r["full_v31"].get(k, [])) == len(SEEDS) and len(per_r[rname].get(k, [])) == len(SEEDS)
            }
    return {"rows": sm_r, "pvalues_full_vs_ablation": pvs}


def run_pm_part(data: Dict[str, Any], p5: Dict[str, Any], p6: Dict[str, Any], force: bool = False) -> None:
    os.environ.pop("GALLIUM_DRIVER", None)
    os.environ.pop("MESA_D3D12_DEFAULT_ADAPTER_NAME", None)
    os.environ["MUJOCO_GL"] = "egl"

    ds_name = "pointmaze_medium_davis"
    p5_sha = p5["envs"][ds_name]["parity_verified"]["probe_suite_sha256"]
    p5_ch = p5["envs"][ds_name]["parity_verified"]["unseen_test_clip_chance"]
    eslot = data.setdefault("envs", {}).setdefault(ds_name, {"runs": {}, "summary": {}})
    # Reuse Row 0 (full_v31 seeds 0..2) directly from Phase 6 v3.1!
    p6_runs = p6["envs"][ds_name]["runs"]
    eslot["runs"]["full_v31"] = {str(s): p6_runs[str(s)] for s in SEEDS}
    for s in SEEDS:
        assert eslot["runs"]["full_v31"][str(s)]["probes"]["probe_suite_sha256"] == p5_sha

    rows_for_pm = [(n, desc, kw) for (n, desc, kw, envs) in ABLATION_SPECS if ds_name in envs]
    pending = [(n, s) for (n, _, _) in rows_for_pm for s in SEEDS if force or str(s) not in eslot["runs"].get(n, {})]
    ood_slot = data.setdefault("ood_ablation_s2b_aug_nullsink", {"runs": {}, "summary": {}})
    need_ood = force or any(str(s) not in ood_slot["runs"].get("no_s2b_aug_nullsink", {}) for s in SEEDS) or any(str(s) not in ood_slot["runs"].get("full_v31", {}) for s in SEEDS)

    if not pending and not need_ood:
        eslot["summary"] = _summarize_env(eslot["runs"], _extract_pm)
        _save_json(OUT_PATH, data)
        print(f"  [T2 PM] Already complete.", flush=True)
        return

    print(f"\n{'='*92}\nT2 Isolated v3.1 Ablations: {ds_name} ({len(rows_for_pm)} ablation rows x 3 seeds)\n{'='*92}", flush=True)
    bb = FrozenDINOv2(device="cuda", local_files_only=True)
    ds = load_offline_dataset(str(DATASET_DIR / f"{ds_name}.pt"), backbone=bb, device="cuda", verbose=True)
    ps = collect_unseen_probe_suite("pointmaze_medium", distractor="test", backbone=bb, seed=900)
    assert ps["probe_suite_sha256"] == p5_sha
    tasks_by_s = {s: build_verified_task_suite("pointmaze_medium", distractor="test", seed=s, n_tasks=20) for s in SEEDS}

    # Prepare OOD suites (procedural_shapes + droid_rooms) once for the Row 7 OOD comparison
    from scripts.run_phase9_t4_attn_ood import (
        _collect_ood_probe_suite,
        _ensure_droid_ood_npy,
        _eval_model_on_ood_suite,
        evaluate_ood_pointmaze_cem,
    )
    from scripts.run_phase9_t5b_chunked_bc import load_saved_world_model
    _ensure_droid_ood_npy(30, 90)
    ood_regimes = ("ood_procedural_shapes", "ood_droid_rooms")
    ood_suites = {rg: _collect_ood_probe_suite("pointmaze_medium", rg, bb, seed=990) for rg in ood_regimes}
    ood_pm_tasks = {s: build_verified_task_suite("pointmaze_medium", distractor="none", seed=s, n_tasks=20) for s in SEEDS}

    # Evaluate full_v31 (loaded from saved ckpts_v31) on the 2 OOD regimes
    for s in SEEDS:
        if force or str(s) not in ood_slot["runs"].get("full_v31", {}):
            m_full, _ = load_saved_world_model(CKPT_V31_DIR / f"{ds_name}_v31_seed{s}.pt", device="cuda")
            o_res = {}
            for rg in ood_regimes:
                pr_o = _eval_model_on_ood_suite(m_full, ood_suites[rg], device="cuda")
                cem_o = evaluate_ood_pointmaze_cem(m_full, bb, rg, ood_pm_tasks[s], seed=s, device="cuda")
                o_res[rg] = {**pr_o, **{f"cem_{k}": v for k, v in cem_o.items()}}
            ood_slot["runs"].setdefault("full_v31", {})[str(s)] = o_res
            del m_full; gc.collect(); torch.cuda.empty_cache()

    for rname, desc, kw in rows_for_pm:
        eslot["runs"].setdefault(rname, {})
        for s in SEEDS:
            need_main = force or (str(s) not in eslot["runs"][rname])
            need_row7_ood = (rname == "no_s2b_aug_nullsink") and (force or str(s) not in ood_slot["runs"].get("no_s2b_aug_nullsink", {}))
            if not need_main and not need_row7_ood:
                continue
            t0 = time.perf_counter()
            geo_d = int(kw.get("geo_dim", 52))
            s1_kw = kw.get("s1_kwargs")
            s2a_kw = kw.get("s2a_kwargs")
            s2b_kw = {k: v for k, v in kw.items() if k not in ("geo_dim", "s1_kwargs", "s2a_kwargs")}
            model, st = train_vit_fcg_jepa(
                ds, seed=s, s2a_steps=1100, s2b_steps=1400, geo_dim=geo_d,
                s1_kwargs=s1_kw, s2a_kwargs=s2a_kw, device="cuda", **s2b_kw,
            )
            assert st["auxiliaries_deleted"] is True
            if need_main:
                pr = evaluate_model_probes(model, ps, device="cuda")
                assert pr["probe_suite_sha256"] == p5_sha and pr["unseen_test_clip_chance"] == p5_ch and pr["null_max_phys_drift_m"] == 0.0
                ro = evaluate_multistep_rollout_probes(model, ps, horizons=(1, 5, 10), device="cuda")
                cem = evaluate_closed_loop_mpc(model, bb, "pointmaze_medium", "test", tasks_by_s[s], planner="cem", seed=s, n_workers=10, device="cuda")
                gd = evaluate_closed_loop_mpc(model, bb, "pointmaze_medium", "test", tasks_by_s[s], planner="gd", seed=s, n_workers=10, device="cuda")
                p5_inits = tuple(e["init_err"] for e in p5["envs"][ds_name]["runs"]["sigreg"][str(s)]["cem"]["episodes"])
                assert tuple(e["init_err"] for e in cem["episodes"]) == p5_inits
                eslot["runs"][rname][str(s)] = {
                    "ablation": rname, "description": desc, "seed": s,
                    "wall_sec": round(time.perf_counter() - t0, 2),
                    "train_stats": st, "probes": pr, "rollout": ro, "cem": cem, "gd": gd,
                }
                eslot["summary"] = _summarize_env(eslot["runs"], _extract_pm)
                print(
                    f"  [T2 PM {rname:20s} s={s}] CEM={cem['ever_success_rate']:.2f} GD={gd['ever_success_rate']:.2f} "
                    f"xy={pr['unseen_agent_xy_r2']:.3f} geo={pr['geodesic_spearman']:.3f} xvid={pr['unseen_xvid_inv']:.3f} "
                    f"clip={pr['unseen_test_clip_acc']:.3f} knc={st.get('k_nc_s2b',0)} ({time.perf_counter()-t0:.0f}s)",
                    flush=True,
                )
            if need_row7_ood:
                o_res = {}
                for rg in ood_regimes:
                    pr_o = _eval_model_on_ood_suite(model, ood_suites[rg], device="cuda")
                    cem_o = evaluate_ood_pointmaze_cem(model, bb, rg, ood_pm_tasks[s], seed=s, device="cuda")
                    o_res[rg] = {**pr_o, **{f"cem_{k}": v for k, v in cem_o.items()}}
                ood_slot["runs"].setdefault("no_s2b_aug_nullsink", {})[str(s)] = o_res
                print(
                    f"  [T2 PM-OOD no_s2b_aug s={s}] proc:CEM={o_res['ood_procedural_shapes']['cem_ever_success_rate']:.2f},xy={o_res['ood_procedural_shapes']['ood_agent_xy_r2']:.2f} | "
                    f"droid:CEM={o_res['ood_droid_rooms']['cem_ever_success_rate']:.2f},xy={o_res['ood_droid_rooms']['ood_agent_xy_r2']:.2f}",
                    flush=True,
                )
            _save_json(OUT_PATH, data)
            del model; gc.collect(); torch.cuda.empty_cache()

    # Summarize OOD ablation (full_v31 vs no_s2b_aug_nullsink)
    if all(str(s) in ood_slot["runs"].get(k, {}) for k in ("full_v31", "no_s2b_aug_nullsink") for s in SEEDS):
        osm: Dict[str, Any] = {}
        for rg in ood_regimes:
            ks = list(ood_slot["runs"]["full_v31"]["0"][rg].keys())
            f_vals = {k: [ood_slot["runs"]["full_v31"][str(s)][rg][k] for s in SEEDS] for k in ks}
            a_vals = {k: [ood_slot["runs"]["no_s2b_aug_nullsink"][str(s)][rg][k] for s in SEEDS] for k in ks}
            osm[rg] = {
                "full_v31": {k: {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v, ddof=1)), 4)} for k, v in f_vals.items()},
                "no_s2b_aug_nullsink": {k: {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v, ddof=1)), 4)} for k, v in a_vals.items()},
                "pvalues_full_vs_no_aug": {k: _stat_pair(f_vals[k], a_vals[k]) for k in ks},
            }
        ood_slot["summary"] = osm

    eslot["parity_verified"] = {
        "probe_suite_sha256": p5_sha, "unseen_test_clip_chance": p5_ch,
        "null_max_phys_drift_m": 0.0, "init_err_matches_phase5": True, "auxiliaries_deleted": True,
    }
    eslot["summary"] = _summarize_env(eslot["runs"], _extract_pm)
    _save_json(OUT_PATH, data)
    del ds, ps, ood_suites, bb; gc.collect(); torch.cuda.empty_cache()


def run_scene_part(data: Dict[str, Any], p5: Dict[str, Any], p6: Dict[str, Any], force: bool = False) -> None:
    os.environ["GALLIUM_DRIVER"] = "d3d12"
    os.environ["MESA_D3D12_DEFAULT_ADAPTER_NAME"] = "NVIDIA"
    os.environ["MUJOCO_GL"] = "egl"

    ds_name = "scene_davis"
    p5_sha = p5["envs"][ds_name]["parity_verified"]["probe_suite_sha256"]
    p5_ch = p5["envs"][ds_name]["parity_verified"]["unseen_test_clip_chance"]
    eslot = data.setdefault("envs", {}).setdefault(ds_name, {"runs": {}, "summary": {}})
    p6_runs = p6["envs"][ds_name]["runs"]
    eslot["runs"]["full_v31"] = {str(s): p6_runs[str(s)] for s in SEEDS}
    for s in SEEDS:
        assert eslot["runs"]["full_v31"][str(s)]["probes"]["probe_suite_sha256"] == p5_sha

    rows_for_sc = [(n, desc, kw) for (n, desc, kw, envs) in ABLATION_SPECS if ds_name in envs]
    pending = [(n, s) for (n, _, _) in rows_for_sc for s in SEEDS if force or str(s) not in eslot["runs"].get(n, {})]
    if not pending:
        eslot["summary"] = _summarize_env(eslot["runs"], _extract_scene)
        _save_json(OUT_PATH, data)
        print(f"  [T2 SCENE] Already complete.", flush=True)
        return

    print(f"\n{'='*92}\nT2 Isolated v3.1 Ablations: {ds_name} ({len(rows_for_sc)} ablation rows x 3 seeds)\n{'='*92}", flush=True)
    bb = FrozenDINOv2(device="cuda", local_files_only=True)
    ds = load_offline_dataset(str(DATASET_DIR / f"{ds_name}.pt"), backbone=bb, device="cuda", verbose=True)
    ps = collect_unseen_probe_suite("scene", distractor="test", backbone=bb, seed=900)
    assert ps["probe_suite_sha256"] == p5_sha

    for rname, desc, kw in rows_for_sc:
        eslot["runs"].setdefault(rname, {})
        for s in SEEDS:
            if (not force) and str(s) in eslot["runs"][rname]:
                continue
            t0 = time.perf_counter()
            geo_d = int(kw.get("geo_dim", 52))
            s1_kw = kw.get("s1_kwargs")
            s2a_kw = kw.get("s2a_kwargs")
            s2b_kw = {k: v for k, v in kw.items() if k not in ("geo_dim", "s1_kwargs", "s2a_kwargs")}
            model, st = train_vit_fcg_jepa(
                ds, seed=s, s2a_steps=1100, s2b_steps=1400, geo_dim=geo_d,
                s1_kwargs=s1_kw, s2a_kwargs=s2a_kw, device="cuda", **s2b_kw,
            )
            assert st["auxiliaries_deleted"] is True
            pr = evaluate_model_probes(model, ps, device="cuda")
            assert pr["probe_suite_sha256"] == p5_sha and pr["unseen_test_clip_chance"] == p5_ch and pr["null_max_phys_drift_m"] == 0.0
            ro = evaluate_multistep_rollout_probes(model, ps, horizons=(1, 5, 10), device="cuda")
            eslot["runs"][rname][str(s)] = {
                "ablation": rname, "description": desc, "seed": s,
                "wall_sec": round(time.perf_counter() - t0, 2),
                "train_stats": st, "probes": pr, "rollout": ro,
            }
            eslot["summary"] = _summarize_env(eslot["runs"], _extract_scene)
            _save_json(OUT_PATH, data)
            print(
                f"  [T2 SC {rname:20s} s={s}] c0={pr['unseen_cube0_dormant_r2']:+.3f} b0={pr['unseen_button0_dormant_r2']:+.3f} "
                f"b1={pr['unseen_button1_dormant_r2']:+.3f} drw={pr['unseen_drawer_dormant_r2']:+.3f} win={pr['unseen_window_dormant_r2']:+.3f} | "
                f"arm={pr['unseen_arm_xyz_r2']:.3f} grip={pr['unseen_arm_grip_r2']:.3f} xvid={pr['unseen_xvid_inv']:.3f} clip={pr['unseen_test_clip_acc']:.3f} "
                f"knc={st.get('k_nc_s2b',0)} ({time.perf_counter()-t0:.0f}s)",
                flush=True,
            )
            del model; gc.collect(); torch.cuda.empty_cache()

    eslot["parity_verified"] = {
        "probe_suite_sha256": p5_sha, "unseen_test_clip_chance": p5_ch,
        "null_max_phys_drift_m": 0.0, "auxiliaries_deleted": True,
    }
    eslot["summary"] = _summarize_env(eslot["runs"], _extract_scene)
    _save_json(OUT_PATH, data)
    del ds, ps, bb; gc.collect(); torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["pm", "scene"], required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    p5 = _load_json(PHASE5_PATH)
    p6 = _load_json(PHASE6_V31_PATH)
    assert p5 and p6, "Missing Phase-5 or Phase-6 v3.1 reference JSON!"

    data = _load_json(OUT_PATH)
    data["stage"] = "phase9_t2_v31_isolated_ablations_3seed"
    data.setdefault("created_utc", datetime.now(timezone.utc).isoformat())
    data["seeds"] = list(SEEDS)
    data["ablation_catalog"] = {n: {"description": d, "envs": list(es)} for (n, d, _, es) in ABLATION_SPECS}

    if args.part == "pm":
        run_pm_part(data, p5, p6, force=args.force)
    else:
        run_scene_part(data, p5, p6, force=args.force)
    print(f"\nT2 ({args.part}) COMPLETE -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
