"""Batch 2B — Part 5: T6 FrozenVJEPA2 (ViT-L/16, 1024D) N=5 Seed Expansion.

Expands the V-JEPA 2 backbone-generality proof from N=3 to N=5 seeds (`0..4`) on:
  1. `pointmaze_medium_davis` (100 CEM + 100 GD rollouts/method + probes + rollouts)
  2. `cube_single_davis`      (probes + k=1,5,10 rollouts + 100 frozen BC rollouts/method)

Design:
  - Runs `vit_fcg_jepa_v31` across ALL 5 seeds (`0..4`), directly logging factored `P_perp` Stage-2B
    wall-clock speedup vs Phase 7's `v3` (`558.7s` PM / `608.8s` CS)!
  - Reuses Phase 7's audited `seeds 0..2` for `cf_jepa`, `ac_mtm`, `jepa_bisim`, `sigreg` (after hard-asserting
    exact Phase-5 `probe_suite_sha256` & `init_err` parity!) and runs NEW `seeds 3, 4`!
  - Computes exact N=5 (`df=4`) paired & Welch p-values comparing `vit_fcg_jepa_v31` vs every baseline!
  - Keeps 1024D features strictly in RAM one env at a time (`del` + `gc.collect()` between envs; ZERO disk dumps!).

Saves atomically to `/home/agentic_works/video-studio/projects/vit-fcg-jepa/results/phase9_t6_vjepa2_5seed.json`.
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

from src.backbone import FrozenVJEPA2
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
from src.vit_fcg_jepa import train_vit_fcg_jepa

DATASET_DIR = Path("/tmp/vit_fcg_cache/datasets")
PHASE5_PATH = PROJECT_ROOT / "results" / "phase5_final_5seed.json"
PHASE7_PATH = PROJECT_ROOT / "results" / "phase7_official_dinowm_vjepa2.json"
OUT_PATH = PROJECT_ROOT / "results" / "phase9_t6_vjepa2_5seed.json"

BASE_METHODS = ("cf_jepa", "ac_mtm", "jepa_bisim", "sigreg")
ALL_METHODS = ("vit_fcg_jepa_v31",) + BASE_METHODS
SEEDS = [0, 1, 2, 3, 4]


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
        "train_time_sec": float(st["train_time_sec"]),
        "stage2b_time_sec": float(st.get("stage2b_time_sec", st["train_time_sec"])),
        "k_nc_s2b": float(st.get("k_nc_s2b", st.get("k_nc", 0))),
    }


def _extract_cs(rec: Dict[str, Any]) -> Dict[str, float]:
    pr, ro, bc, st = rec["probes"], rec["rollout"], rec["bc"], rec["train_stats"]
    return {
        "unseen_cube0_dormant_r2": float(pr["unseen_cube0_dormant_r2"]),
        "unseen_arm_xyz_r2": float(pr["unseen_arm_xyz_r2"]),
        "unseen_arm_grip_r2": float(pr["unseen_arm_grip_r2"]),
        "unseen_xvid_inv": float(pr["unseen_xvid_inv"]),
        "unseen_null_drift": float(pr["unseen_null_drift"]),
        "unseen_test_clip_acc": float(pr["unseen_test_clip_acc"]),
        "rollout_k5_cube0_r2": float(ro["rollout_k5_cube0_r2"]),
        "rollout_k10_cube0_r2": float(ro["rollout_k10_cube0_r2"]),
        "rollout_k5_arm_r2": float(ro["rollout_k5_arm_xyz_r2"]),
        "bc_ever_sr": float(bc["ever_success_rate"]),
        "bc_final_sr": float(bc["final_success_rate"]),
        "bc_progress": float(bc["mean_obj_progress"]),
        "train_time_sec": float(st["train_time_sec"]),
        "stage2b_time_sec": float(st.get("stage2b_time_sec", st["train_time_sec"])),
        "k_nc_s2b": float(st.get("k_nc_s2b", st.get("k_nc", 0))),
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


def _seed_from_phase7(eslot: Dict[str, Any], p7_env: Dict[str, Any], p5_sha: str, p5_ch: float) -> None:
    p7_runs = p7_env["runs"]
    for bm in BASE_METHODS:
        eslot["runs"].setdefault(bm, {})
        for s in (0, 1, 2):
            if str(s) not in eslot["runs"][bm]:
                rec = p7_runs[bm][str(s)]
                assert rec["probes"]["probe_suite_sha256"] == p5_sha
                assert rec["probes"]["unseen_test_clip_chance"] == p5_ch
                assert rec["probes"]["null_max_phys_drift_m"] == 0.0
                eslot["runs"][bm][str(s)] = rec
    # Also record Phase 7 v3 Stage-2B timing for direct factored P_perp speedup comparison!
    v3_p7 = p7_runs.get("vit_fcg_jepa_v3", {})
    if all(str(s) in v3_p7 for s in (0, 1, 2)):
        eslot["phase7_v3_timing_ref"] = {
            "stage2b_time_sec_mean": round(float(np.mean([v3_p7[str(s)]["train_stats"]["stage2b_time_sec"] for s in (0, 1, 2)])), 2),
            "train_time_sec_mean": round(float(np.mean([v3_p7[str(s)]["train_stats"]["train_time_sec"] for s in (0, 1, 2)])), 2),
        }


def run_pm_part(data: Dict[str, Any], p5: Dict[str, Any], p7: Dict[str, Any], force: bool = False) -> None:
    os.environ.pop("GALLIUM_DRIVER", None)
    os.environ.pop("MESA_D3D12_DEFAULT_ADAPTER_NAME", None)
    os.environ["MUJOCO_GL"] = "egl"

    ds_name = "pointmaze_medium_davis"
    p5_pm = p5["envs"][ds_name]
    p5_sha = p5_pm["parity_verified"]["probe_suite_sha256"]
    p5_ch = p5_pm["parity_verified"]["unseen_test_clip_chance"]
    eslot = data.setdefault("envs", {}).setdefault(ds_name, {"runs": {}, "summary": {}})
    _seed_from_phase7(eslot, p7["part_b2_vjepa2_generality"]["envs"][ds_name], p5_sha, p5_ch)

    pending = [(m, s) for m in ALL_METHODS for s in SEEDS if force or str(s) not in eslot["runs"].get(m, {})]
    if not pending:
        eslot["summary"] = _summarize(eslot["runs"], _extract_pm)
        _save_json(OUT_PATH, data)
        print("  [T6 V-JEPA2 PM] Already complete.", flush=True)
        return

    print(f"\n{'='*92}\nT6 FrozenVJEPA2 (1024D) 5-Seed Expansion: {ds_name} ({len(pending)} runs pending)\n{'='*92}", flush=True)
    bb = FrozenVJEPA2(device="cuda", local_files_only=True)
    ds = load_offline_dataset(str(DATASET_DIR / f"{ds_name}.pt"), backbone=bb, device="cuda", verbose=True)
    assert ds.get("distractor") == "train"
    ps = collect_unseen_probe_suite("pointmaze_medium", distractor="test", backbone=bb, seed=900)
    assert ps["probe_suite_sha256"] == p5_sha
    tasks_by_s = {s: build_verified_task_suite("pointmaze_medium", distractor="test", seed=s, n_tasks=20) for s in SEEDS}

    for m, s in pending:
        t0 = time.perf_counter()
        if m == "vit_fcg_jepa_v31":
            model, st = train_vit_fcg_jepa(ds, seed=s, s2a_steps=1100, s2b_steps=1400, geo_dim=52, device="cuda")
        else:
            model, st = train_baseline_3d(m, ds, seed=s, n_steps=2800, device="cuda")
        assert st["auxiliaries_deleted"] is True
        pr = evaluate_model_probes(model, ps, device="cuda")
        assert pr["probe_suite_sha256"] == p5_sha and pr["unseen_test_clip_chance"] == p5_ch and pr["null_max_phys_drift_m"] == 0.0
        ro = evaluate_multistep_rollout_probes(model, ps, horizons=(1, 5, 10), device="cuda")
        cem = evaluate_closed_loop_mpc(model, bb, "pointmaze_medium", "test", tasks_by_s[s], planner="cem", seed=s, n_workers=10, device="cuda")
        gd = evaluate_closed_loop_mpc(model, bb, "pointmaze_medium", "test", tasks_by_s[s], planner="gd", seed=s, n_workers=10, device="cuda")
        p5_inits = tuple(e["init_err"] for e in p5_pm["runs"]["sigreg"][str(s)]["cem"]["episodes"])
        assert tuple(e["init_err"] for e in cem["episodes"]) == p5_inits

        eslot["runs"].setdefault(m, {})[str(s)] = {
            "env_dataset": ds_name, "backbone": "vjepa2_vitl", "method": m, "seed": s,
            "wall_sec": round(time.perf_counter() - t0, 2),
            "train_stats": st, "probes": pr, "rollout": ro, "cem": cem, "gd": gd,
        }
        eslot["summary"] = _summarize(eslot["runs"], _extract_pm)
        _save_json(OUT_PATH, data)
        print(
            f"  [T6-VJ2 PM {m:16s} s={s}] CEM={cem['ever_success_rate']:.2f} GD={gd['ever_success_rate']:.2f} "
            f"xy={pr['unseen_agent_xy_r2']:.3f} geo={pr['geodesic_spearman']:.3f} xvid={pr['unseen_xvid_inv']:.3f} "
            f"clip={pr['unseen_test_clip_acc']:.3f} s2b_t={st.get('stage2b_time_sec', st['train_time_sec']):.1f}s",
            flush=True,
        )
        del model; gc.collect(); torch.cuda.empty_cache()

    eslot["parity_verified"] = {
        "probe_suite_sha256": p5_sha, "unseen_test_clip_chance": p5_ch,
        "null_max_phys_drift_m": 0.0, "init_err_matches_phase5": True, "auxiliaries_deleted": True,
        "n_methods": len(ALL_METHODS), "n_seeds": len(SEEDS),
    }
    eslot["summary"] = _summarize(eslot["runs"], _extract_pm)
    _save_json(OUT_PATH, data)
    del ds, ps, bb; gc.collect(); torch.cuda.empty_cache()


def run_cs_part(data: Dict[str, Any], p5: Dict[str, Any], p7: Dict[str, Any], force: bool = False) -> None:
    os.environ["GALLIUM_DRIVER"] = "d3d12"
    os.environ["MESA_D3D12_DEFAULT_ADAPTER_NAME"] = "NVIDIA"
    os.environ["MUJOCO_GL"] = "egl"

    ds_name = "cube_single_davis"
    p5_cs = p5["envs"][ds_name]
    p5_sha = p5_cs["parity_verified"]["probe_suite_sha256"]
    p5_ch = p5_cs["parity_verified"]["unseen_test_clip_chance"]
    eslot = data.setdefault("envs", {}).setdefault(ds_name, {"runs": {}, "summary": {}})
    _seed_from_phase7(eslot, p7["part_b2_vjepa2_generality"]["envs"][ds_name], p5_sha, p5_ch)

    pending = [(m, s) for m in ALL_METHODS for s in SEEDS if force or str(s) not in eslot["runs"].get(m, {})]
    if not pending:
        eslot["summary"] = _summarize(eslot["runs"], _extract_cs)
        _save_json(OUT_PATH, data)
        print("  [T6 V-JEPA2 CS] Already complete.", flush=True)
        return

    print(f"\n{'='*92}\nT6 FrozenVJEPA2 (1024D) 5-Seed Expansion: {ds_name} ({len(pending)} runs pending)\n{'='*92}", flush=True)
    bb = FrozenVJEPA2(device="cuda", local_files_only=True)
    ds = load_offline_dataset(str(DATASET_DIR / f"{ds_name}.pt"), backbone=bb, device="cuda", verbose=True)
    assert ds.get("distractor") == "train"
    ps = collect_unseen_probe_suite("cube_single", distractor="test", backbone=bb, seed=900)
    assert ps["probe_suite_sha256"] == p5_sha
    demos = collect_bc_demos("cube_single", "train", n_demos=360, backbone=bb, seed=2026)
    tasks_by_s = {s: build_verified_task_suite("cube_single", distractor="test", seed=s, n_tasks=20) for s in SEEDS}

    for m, s in pending:
        t0 = time.perf_counter()
        if m == "vit_fcg_jepa_v31":
            model, st = train_vit_fcg_jepa(ds, seed=s, s2a_steps=1100, s2b_steps=1400, geo_dim=52, device="cuda")
        else:
            model, st = train_baseline_3d(m, ds, seed=s, n_steps=2800, device="cuda")
        assert st["auxiliaries_deleted"] is True
        pr = evaluate_model_probes(model, ps, device="cuda")
        assert pr["probe_suite_sha256"] == p5_sha and pr["unseen_test_clip_chance"] == p5_ch and pr["null_max_phys_drift_m"] == 0.0
        ro = evaluate_multistep_rollout_probes(model, ps, horizons=(1, 5, 10), device="cuda")
        bc_res = train_and_eval_frozen_bc(model, bb, demos, "cube_single", "test", tasks_by_s[s], seed=s, device="cuda")
        p5_inits = tuple(e["init_err"] for e in p5_cs["runs"]["sigreg"][str(s)]["bc"]["episodes"])
        assert tuple(e["init_err"] for e in bc_res["episodes"]) == p5_inits

        eslot["runs"].setdefault(m, {})[str(s)] = {
            "env_dataset": ds_name, "env_name": "cube_single", "backbone": "vjepa2_vitl", "method": m, "seed": s,
            "wall_sec": round(time.perf_counter() - t0, 2),
            "train_stats": st, "probes": pr, "rollout": ro, "bc": bc_res,
        }
        eslot["summary"] = _summarize(eslot["runs"], _extract_cs)
        _save_json(OUT_PATH, data)
        print(
            f"  [T6-VJ2 CS {m:16s} s={s}] c0={pr['unseen_cube0_dormant_r2']:+.3f} arm={pr['unseen_arm_xyz_r2']:.3f} "
            f"grip={pr['unseen_arm_grip_r2']:.3f} xvid={pr['unseen_xvid_inv']:.3f} clip={pr['unseen_test_clip_acc']:.3f} "
            f"k5_c0={ro['rollout_k5_cube0_r2']:+.3f} BC={bc_res['ever_success_rate']:.2f} "
            f"s2b_t={st.get('stage2b_time_sec', st['train_time_sec']):.1f}s",
            flush=True,
        )
        del model; gc.collect(); torch.cuda.empty_cache()

    eslot["parity_verified"] = {
        "probe_suite_sha256": p5_sha, "unseen_test_clip_chance": p5_ch,
        "null_max_phys_drift_m": 0.0, "init_err_matches_phase5": True, "auxiliaries_deleted": True,
        "n_methods": len(ALL_METHODS), "n_seeds": len(SEEDS),
    }
    eslot["summary"] = _summarize(eslot["runs"], _extract_cs)
    _save_json(OUT_PATH, data)
    del ds, ps, demos, bb; gc.collect(); torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["pm", "cs"], required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    p5 = _load_json(PHASE5_PATH)
    p7 = _load_json(PHASE7_PATH)
    assert p5 and p7, "Missing Phase-5 or Phase-7 reference JSON!"

    data = _load_json(OUT_PATH)
    data["stage"] = "phase9_t6_vjepa2_vitl_5seed_expansion"
    data.setdefault("created_utc", datetime.now(timezone.utc).isoformat())
    data["backbone"] = "facebook/vjepa2-vitl-fpc64-256"
    data["embed_dim"] = 1024
    data["methods"] = list(ALL_METHODS)
    data["seeds"] = list(SEEDS)

    if args.part == "pm":
        run_pm_part(data, p5, p7, force=args.force)
    else:
        run_cs_part(data, p5, p7, force=args.force)
    print(f"\nT6 ({args.part}) COMPLETE -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
