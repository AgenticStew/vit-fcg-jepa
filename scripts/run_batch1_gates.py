"""Batch 1 High-Leverage Stress-Test Gates:
- T0: Pre-registered `v3.1` gate strictly on Clean + 12-clip `val` DAVIS + DROID Fold 0 & 3 (ZERO `test` peeking!)
- T5A: Upgraded Action-Chunked History BC (`4`-frame hist + `chunk=4` + `3x512` ResLN + `1,000` demos) GT-state ceiling
       on `cube_single`, `cube_double`, and `scene` (`50 / 50 / 48` tasks)
- T_DROID_DIAG-A: Quantitative root-cause decomposition on DROID Fold 0 (global cross-room Ridge vs within-room
       per-episode Ridge across `v3.1`, `v3.1_2800pred_obj0`, `v3.1_2800pred_default`, `cf_jepa`, `jepa_bisim`).

Saves all raw numbers to `results/batch1_t0_t5a_droiddiag.json`.
"""

from __future__ import annotations

import gc
import json
import math
import multiprocessing as mp
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import torch

os.environ.setdefault("MUJOCO_GL", "egl")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.backbone import FrozenDINOv2
from src.baselines_3d import CFJEPA3DWorldModel, train_baseline_3d
from src.data_collect import DEFAULT_DATASET_DIR, load_offline_dataset
from src.droid_real import (
    Droid100Data,
    RIDGE_LAM_FRAC,
    build_room_disjoint_chunked_train_dataset,
    evaluate_world_model_droid_fold,
    fit_ridge_probe,
    get_5fold_splits,
    load_droid_100_in_ram,
    predict_ridge_probe,
    r2_homogeneous,
)
from src.eval_mpc_3d import (
    UnifiedPlannerModelView,
    build_verified_task_suite,
    collect_unseen_probe_suite,
    evaluate_closed_loop_mpc,
    evaluate_model_probes,
    get_frozen_mpc_config,
)
from src.frozen_rl_3d import collect_bc_demos_chunked, train_and_eval_frozen_bc_chunked
from src.vit_fcg_jepa import train_vit_fcg_jepa

OUT_PATH = ROOT / "results" / "batch1_t0_t5a_droiddiag.json"
DATASET_DIR = Path(DEFAULT_DATASET_DIR)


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


@torch.no_grad()
def _eval_within_room_droid_fold(
    model: torch.nn.Module,
    data: Droid100Data,
    test_eps: Sequence[int],
    horizons: Sequence[int] = (5, 10),
    gap_half: int = 8,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Within-room per-episode Ridge diagnostic (eliminates cross-room camera-extrinsic rotation ambiguity!).

    For each held-out test episode e with L >= 44:
    - Fits Ridge strictly on first half [0 : mid - gap_half] of episode e.
    - Evaluates static xyz/ori/grip R^2 AND open-loop k=5, 10 abs/delta xyz R^2 strictly on
      second half [mid + gap_half : L] of the SAME room (16-frame temporal buffer gap!).
    Reports both median and mean across valid held-out rooms + pooled second-half R^2.
    """
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    view = UnifiedPlannerModelView(model)
    max_k = max(int(k) for k in horizons)

    valid_eps = [int(e) for e in test_eps if int(data.ep_lengths[int(e)]) >= 44]
    stat_xyz_l, stat_grip_l = [], []
    k_abs_xyz: Dict[int, List[float]] = {k: [] for k in horizons}
    k_del_xyz: Dict[int, List[float]] = {k: [] for k in horizons}
    k_del_ori: Dict[int, List[float]] = {k: [] for k in horizons}
    k_del_grip: Dict[int, List[float]] = {k: [] for k in horizons}
    # Pooled across all valid held-out rooms (after each room uses its own camera-frame Ridge!)
    pool_true_ds: Dict[int, List[np.ndarray]] = {k: [] for k in horizons}
    pool_pred_ds: Dict[int, List[np.ndarray]] = {k: [] for k in horizons}
    pool_true_sk: Dict[int, List[np.ndarray]] = {k: [] for k in horizons}
    pool_pred_sk: Dict[int, List[np.ndarray]] = {k: [] for k in horizons}

    for e in valid_eps:
        s0, L = int(data.ep_starts[e]), int(data.ep_lengths[e])
        mid = L // 2
        tr_end = mid - gap_half
        ev_start = mid + gap_half
        if tr_end < 12 or (L - ev_start) < max_k + 4:
            continue

        tok_e = data.tokens[s0 : s0 + L]
        zs = []
        for i0 in range(0, L, 256):
            zb, _ = view.encode_probe(tok_e[i0 : i0 + 256].to(dev, non_blocking=True))
            zs.append(zb.cpu().numpy())
        ze = np.concatenate(zs, 0)  # (L, D)
        se = data.states_10d[s0 : s0 + L]
        ae = data.actions_rel[s0 : s0 + L]

        dec_e = fit_ridge_probe(ze[:tr_end], se[:tr_end], lam_frac=RIDGE_LAM_FRAC)
        pe_ev = predict_ridge_probe(dec_e, ze[ev_start:])
        stat_xyz_l.append(r2_homogeneous(se[ev_start:, 0:3], pe_ev[:, 0:3]))
        stat_grip_l.append(r2_homogeneous(se[ev_start:, 9:10], pe_ev[:, 9:10]))

        # Open-loop rollouts strictly within second half [ev_start : L]
        t_list = list(range(ev_start, L - 1))
        rems = np.array([L - 1 - tt for tt in t_list], dtype=np.int64)
        a_seqs = np.zeros((len(t_list), max_k, 7), dtype=np.float32)
        for bi, tt in enumerate(t_list):
            take = min(max_k, L - 1 - tt)
            a_seqs[bi, :take] = ae[tt : tt + take]

        z_prev = torch.from_numpy(ze[[tt - 1 for tt in t_list]]).to(dev).float()
        z_0 = torch.from_numpy(ze[t_list]).to(dev).float()
        dz_0 = z_0 - z_prev
        act_t = torch.from_numpy(a_seqs).to(dev).float()
        if view.kind == "cf_jepa":
            assert isinstance(model, CFJEPA3DWorldModel)
            traj = model.rollout_ctrl(z_0, act_t, dz_c0=dz_0).float().cpu().numpy()
        else:
            traj = model.rollout(z_0, act_t, dz_0=dz_0).float().cpu().numpy()

        p0_all = predict_ridge_probe(dec_e, ze[t_list])
        s0_all = se[t_list]
        for k in horizons:
            mk = rems >= k
            if int(mk.sum()) < 5:
                continue
            zp_k = traj[mk, k - 1]
            pred_sk = predict_ridge_probe(dec_e, zp_k)
            true_sk = se[[t_list[i] + k for i in np.where(mk)[0]]]
            true_ds = true_sk - s0_all[mk]
            pred_ds = pred_sk - p0_all[mk]
            pool_true_ds[k].append(true_ds)
            pool_pred_ds[k].append(pred_ds)
            pool_true_sk[k].append(true_sk)
            pool_pred_sk[k].append(pred_sk)
            k_abs_xyz[k].append(r2_homogeneous(true_sk[:, 0:3], pred_sk[:, 0:3]))
            k_del_xyz[k].append(r2_homogeneous(true_ds[:, 0:3], pred_ds[:, 0:3]))
            k_del_ori[k].append(r2_homogeneous(true_ds[:, 3:9], pred_ds[:, 3:9]))
            k_del_grip[k].append(r2_homogeneous(true_ds[:, 9:10], pred_ds[:, 9:10]))

    def _med(xs: List[float]) -> float:
        a = [x for x in xs if x is not None and math.isfinite(x)]
        return round(float(np.median(a)), 4) if a else float("nan")

    out: Dict[str, Any] = {
        "n_valid_rooms": len(stat_xyz_l),
        "within_room_static_xyz_median_r2": _med(stat_xyz_l),
        "within_room_static_grip_median_r2": _med(stat_grip_l),
    }
    for k in horizons:
        td = np.concatenate(pool_true_ds[k], 0)
        pd = np.concatenate(pool_pred_ds[k], 0)
        ts = np.concatenate(pool_true_sk[k], 0)
        ps = np.concatenate(pool_pred_sk[k], 0)
        out[f"within_room_k{k}_pooled_abs_xyz_r2"] = r2_homogeneous(ts[:, 0:3], ps[:, 0:3])
        out[f"within_room_k{k}_pooled_delta_xyz_r2"] = r2_homogeneous(td[:, 0:3], pd[:, 0:3])
        out[f"within_room_k{k}_pooled_delta_ori_r2"] = r2_homogeneous(td[:, 3:9], pd[:, 3:9])
        out[f"within_room_k{k}_pooled_delta_grip_r2"] = r2_homogeneous(td[:, 9:10], pd[:, 9:10])
        out[f"within_room_k{k}_median_delta_xyz_r2"] = _med(k_del_xyz[k])
    return out


def _build_tasks_d3d12_worker(args):
    env_name, distractor, seed, n_tasks = args
    os.environ["GALLIUM_DRIVER"] = "d3d12"
    os.environ["MESA_D3D12_DEFAULT_ADAPTER_NAME"] = "NVIDIA"
    os.environ["MUJOCO_GL"] = "egl"
    return build_verified_task_suite(env_name, distractor=distractor, seed=seed, n_tasks=n_tasks)


def run_t5a_gt_ceilings() -> Dict[str, Any]:
    print("\n" + "=" * 78, flush=True)
    print("T5A: GT-State (model=None) Action-Chunked History BC Ceilings", flush=True)
    print("=" * 78, flush=True)
    out: Dict[str, Any] = {}
    configs = [
        ("cube_single", 1000, 50),
        ("cube_double", 1000, 50),
        ("scene", 1000, 48),
    ]
    ctx = mp.get_context("spawn")
    for env_name, n_demos, n_tasks in configs:
        t0 = time.perf_counter()
        demos = collect_bc_demos_chunked(
            env_name=env_name, distractor="none", n_demos=n_demos, backbone=None, seed=4200 + n_tasks, gt_only=True
        )
        with ctx.Pool(1) as pool:
            tasks = pool.map(_build_tasks_d3d12_worker, [(env_name, "none", 8800, n_tasks)])[0]
        res = train_and_eval_frozen_bc_chunked(
            model=None,
            backbone=None,
            demos=demos,
            env_name=env_name,
            eval_distractor="none",
            eval_tasks=tasks,
            seed=0,
            hist_len=4,
            chunk_len=4,
            hidden_dim=512,
            n_steps=4000,
            batch_size=256,
            device="cuda",
        )
        # Drop per-episode list verbosity to keep JSON tidy while keeping exact summary
        res_clean = {k: v for k, v in res.items() if k != "episodes"}
        res_clean["n_tasks"] = n_tasks
        res_clean["wall_sec"] = round(time.perf_counter() - t0, 1)
        out[env_name] = res_clean
        extra = ""
        if env_name == "cube_double":
            extra = f" | act_cube_ever={res_clean['active_cube_ever_sr']:.3f}"
        elif env_name == "scene":
            extra = f" | cube={res_clean.get('ever_sr_cube')} drw={res_clean.get('ever_sr_drawer')} win={res_clean.get('ever_sr_window')} btn={res_clean.get('ever_sr_button')}"
        print(
            f"  [T5A {env_name:11s}] demos={res_clean['n_demo_eps']} tasks={n_tasks} -> "
            f"ever_sr={res_clean['ever_success_rate']:.4f} | final_sr={res_clean['final_success_rate']:.4f} | "
            f"prog={res_clean['mean_obj_progress']:+.4f} | mse={res_clean['bc_final_mse']:.5f} ({res_clean['wall_sec']}s){extra}",
            flush=True,
        )
    return out


def run_t0_clean_and_val_gates() -> Dict[str, Any]:
    print("\n" + "=" * 78, flush=True)
    print("T0: Pre-Registered v3.1 Gates (Clean + 12-clip VAL DAVIS — ZERO TEST PEEKING!)", flush=True)
    print("=" * 78, flush=True)
    backbone = FrozenDINOv2(device="cuda", dtype=torch.bfloat16)
    out: Dict[str, Any] = {}

    # 1. PointMaze-Medium-Clean (seed 0)
    print("\n--- T0.1: pointmaze_medium_clean (seed 0) ---", flush=True)
    ds_pm = load_offline_dataset(DATASET_DIR / "pointmaze_medium_clean.pt")
    m_pm, st_pm = train_vit_fcg_jepa(ds_pm, seed=0, s2a_steps=1100, s2b_steps=1400, geo_dim=52, device="cuda")
    probe_pm = collect_unseen_probe_suite("pointmaze_medium", "none", backbone, seed=901)
    pr_pm = evaluate_model_probes(m_pm, probe_pm, device="cuda")
    tasks_pm = build_verified_task_suite("pointmaze_medium", "none", seed=700, n_tasks=20)
    cem_pm = evaluate_closed_loop_mpc(m_pm, backbone, "pointmaze_medium", "none", tasks_pm, planner="cem", seed=0, device="cuda")
    out["pointmaze_medium_clean_s0"] = {
        "train_stats": st_pm,
        "probes": pr_pm,
        "cem": {k: v for k, v in cem_pm.items() if k != "episodes"},
        "gate_pass": bool(
            st_pm["k_nc"] <= 2
            and cem_pm["ever_success_rate"] >= 0.60
            and pr_pm["unseen_agent_xy_r2"] >= 0.999
        ),
    }
    print(
        f"  [T0 PM-Clean] k_nc={st_pm['k_nc']} k_nc_s2b={st_pm['k_nc_s2b']} bg_guard={st_pm.get('bg_guard')} | "
        f"CEM ever={cem_pm['ever_success_rate']:.3f} fin={cem_pm['final_success_rate']:.3f} prog={cem_pm['mean_obj_progress']:+.3f} | "
        f"xy={pr_pm['unseen_agent_xy_r2']:.4f} geo={pr_pm['geodesic_spearman']:.4f} | "
        f"true_frames={st_pm['total_true_encoder_frames']} | PASS={out['pointmaze_medium_clean_s0']['gate_pass']}",
        flush=True,
    )
    del ds_pm, m_pm, probe_pm
    gc.collect(); torch.cuda.empty_cache()

    # 2. Cube-Single-DAVIS (seed 0, strictly 12-clip VAL split!)
    print("\n--- T0.2: cube_single_davis (seed 0, VAL split ONLY) ---", flush=True)
    ds_cs = load_offline_dataset(DATASET_DIR / "cube_single_davis.pt")
    m_cs, st_cs = train_vit_fcg_jepa(ds_cs, seed=0, s2a_steps=1100, s2b_steps=1400, geo_dim=52, device="cuda")
    probe_cs_val = collect_unseen_probe_suite("cube_single", "val", backbone, seed=911)
    pr_cs = evaluate_model_probes(m_cs, probe_cs_val, device="cuda")
    out["cube_single_davis_val_s0"] = {
        "eval_split": "val_12_clips_only",
        "train_stats": st_cs,
        "probes": pr_cs,
        "gate_pass": bool(
            st_cs["k_nc"] >= 8
            and st_cs["s2b_orth"] > 0.10
            and pr_cs["unseen_test_clip_acc"] <= 0.18
            and pr_cs["unseen_cube0_dormant_r2"] >= 0.85
        ),
    }
    print(
        f"  [T0 CS-VAL] k_nc={st_cs['k_nc']} k_nc_s2b={st_cs['k_nc_s2b']} orth={st_cs['s2b_orth']:.4f} distill={st_cs['s2b_distill_mse']:.4f} "
        f"bg_guard={st_cs.get('bg_guard')} | c0={pr_cs['unseen_cube0_dormant_r2']:.4f} arm={pr_cs['unseen_arm_xyz_r2']:.4f} "
        f"grip={pr_cs['unseen_arm_grip_r2']:.4f} xvid={pr_cs['unseen_xvid_inv']:.4f} null={pr_cs['unseen_null_drift']:.4f} "
        f"val_clip_acc={pr_cs['unseen_test_clip_acc']:.4f} (chance={pr_cs['unseen_test_clip_chance']:.4f}) | "
        f"PASS={out['cube_single_davis_val_s0']['gate_pass']}",
        flush=True,
    )
    del ds_cs, m_cs, probe_cs_val
    gc.collect(); torch.cuda.empty_cache()

    # 3. Scene-DAVIS (seed 0, strictly 12-clip VAL split!)
    print("\n--- T0.3: scene_davis (seed 0, VAL split ONLY) ---", flush=True)
    ds_sc = load_offline_dataset(DATASET_DIR / "scene_davis.pt")
    m_sc, st_sc = train_vit_fcg_jepa(ds_sc, seed=0, s2a_steps=1100, s2b_steps=1400, geo_dim=52, device="cuda")
    probe_sc_val = collect_unseen_probe_suite("scene", "val", backbone, seed=912)
    pr_sc = evaluate_model_probes(m_sc, probe_sc_val, device="cuda")
    out["scene_davis_val_s0"] = {
        "eval_split": "val_12_clips_only",
        "train_stats": st_sc,
        "probes": pr_sc,
        "gate_pass": bool(
            st_sc["k_nc"] >= 8
            and st_sc["s2b_orth"] > 0.10
            and pr_sc["unseen_xvid_inv"] <= 0.18
            and pr_sc["unseen_cube0_dormant_r2"] > 0.0
        ),
    }
    print(
        f"  [T0 SC-VAL] k_nc={st_sc['k_nc']} k_nc_s2b={st_sc['k_nc_s2b']} orth={st_sc['s2b_orth']:.4f} distill={st_sc['s2b_distill_mse']:.4f} "
        f"bg_guard={st_sc.get('bg_guard')} | c0={pr_sc['unseen_cube0_dormant_r2']:+.4f} b0={pr_sc['unseen_button0_dormant_r2']:+.4f} "
        f"b1={pr_sc['unseen_button1_dormant_r2']:+.4f} drw={pr_sc['unseen_drawer_dormant_r2']:+.4f} win={pr_sc['unseen_window_dormant_r2']:+.4f} "
        f"arm={pr_sc['unseen_arm_xyz_r2']:.4f} xvid={pr_sc['unseen_xvid_inv']:.4f} val_clip_acc={pr_sc['unseen_test_clip_acc']:.4f} | "
        f"PASS={out['scene_davis_val_s0']['gate_pass']}",
        flush=True,
    )
    del ds_sc, m_sc, probe_sc_val, backbone
    gc.collect(); torch.cuda.empty_cache()
    return out


def run_t0_droid_and_diag_a() -> Dict[str, Any]:
    print("\n" + "=" * 78, flush=True)
    print("T0.4 (DROID Fold 0 & Fold 3) + T_DROID_DIAG-A (Within-Room vs Cross-Room Ridge)", flush=True)
    print("=" * 78, flush=True)
    data = load_droid_100_in_ram(device="cuda")
    splits = get_5fold_splits(seed=2026)
    out: Dict[str, Any] = {"t0_droid_folds": {}, "t_droid_diag_a_fold0": {}}

    # --- Fold 0: T0 v3.1 + T_DROID_DIAG-A ---
    tr0, te0 = splits[0]
    ds0, meta0 = build_room_disjoint_chunked_train_dataset(data, tr0, te0, fold=0, t_chunk=64)

    diag_specs = [
        ("v31_default", lambda: train_vit_fcg_jepa(ds0, seed=0, s2a_steps=1100, s2b_steps=1400, geo_dim=52, device="cuda")),
        ("v31_2800pred_default", lambda: train_vit_fcg_jepa(ds0, seed=0, s2a_steps=1100, s2b_steps=1400, geo_dim=52, pred_extra_steps=1932, device="cuda")),
        ("v31_2800pred_obj0", lambda: train_vit_fcg_jepa(ds0, seed=0, s2a_steps=1100, s2b_steps=1400, geo_dim=52, s2a_kwargs={"factorized_obj_dim": 0}, pred_extra_steps=1932, device="cuda")),
        ("cf_jepa", lambda: train_baseline_3d("cf_jepa", ds0, seed=0, n_steps=2800, device="cuda")),
        ("jepa_bisim", lambda: train_baseline_3d("jepa_bisim", ds0, seed=0, n_steps=2800, device="cuda")),
    ]
    for name, fn in diag_specs:
        m, st = fn()
        ev_global = evaluate_world_model_droid_fold(m, data, tr0, te0, horizons=(1, 5, 10, 15), device="cuda")
        ev_within = _eval_within_room_droid_fold(m, data, te0, horizons=(5, 10), device="cuda")
        rec = {
            "train_stats": st,
            "global_cross_room": ev_global,
            "within_room_per_episode": ev_within,
        }
        out["t_droid_diag_a_fold0"][name] = rec
        if name == "v31_default":
            out["t0_droid_folds"]["fold0"] = {
                "split_sha256": meta0["split_sha256"],
                "train_stats": st,
                "eval": ev_global,
                "gate_pass": bool(st["k_nc"] >= 8 and st["s2b_distill_mse"] <= 0.12),
            }
        print(
            f"  [DIAG-A F0 {name:21s}] global: stat_xyz={ev_global['static_xyz_r2']:+.3f} "
            f"k5_dxyz={ev_global['rollout_k5_delta_xyz_r2']:+.3f} k10_dxyz={ev_global['rollout_k10_delta_xyz_r2']:+.3f} "
            f"rm={ev_global['room_id_acc']:.3f} retr={ev_global['retr_xyz_cm']:.2f}cm | "
            f"WITHIN-ROOM: stat_xyz={ev_within['within_room_static_xyz_median_r2']:+.3f} "
            f"k5_dxyz_pool={ev_within['within_room_k5_pooled_delta_xyz_r2']:+.3f} (med={ev_within['within_room_k5_median_delta_xyz_r2']:+.3f}) "
            f"k10_dxyz_pool={ev_within['within_room_k10_pooled_delta_xyz_r2']:+.3f}",
            flush=True,
        )
        if name.startswith("v31"):
            print(
                f"    -> k_nc={st['k_nc']} k_nc_s2b={st['k_nc_s2b']} obj_dim={st['obj_dim']} pred_steps={st['pred_steps_trained']} "
                f"distill={st['s2b_distill_mse']:.4f} orth={st['s2b_orth']:.4f} bg_guard={st.get('bg_guard')}",
                flush=True,
            )
        del m; gc.collect(); torch.cuda.empty_cache()
    del ds0; gc.collect(); torch.cuda.empty_cache()

    # --- Fold 3: Check old k_nc=1 -> 3x distill blow-up is completely eliminated! ---
    tr3, te3 = splits[3]
    ds3, meta3 = build_room_disjoint_chunked_train_dataset(data, tr3, te3, fold=3, t_chunk=64)
    m3, st3 = train_vit_fcg_jepa(ds3, seed=3, s2a_steps=1100, s2b_steps=1400, geo_dim=52, device="cuda")
    ev3 = evaluate_world_model_droid_fold(m3, data, tr3, te3, horizons=(1, 5, 10, 15), device="cuda")
    out["t0_droid_folds"]["fold3"] = {
        "split_sha256": meta3["split_sha256"],
        "train_stats": st3,
        "eval": ev3,
        "gate_pass": bool(st3["k_nc"] >= 8 and st3["s2b_distill_mse"] <= 0.12),
    }
    print(
        f"  [T0 DROID-F3] k_nc={st3['k_nc']} k_nc_s2b={st3['k_nc_s2b']} distill={st3['s2b_distill_mse']:.4f} "
        f"orth={st3['s2b_orth']:.4f} bg_guard={st3.get('bg_guard')} | "
        f"stat_xyz={ev3['static_xyz_r2']:+.3f} k5_dxyz={ev3['rollout_k5_delta_xyz_r2']:+.3f} "
        f"rm={ev3['room_id_acc']:.3f} retr={ev3['retr_xyz_cm']:.2f}cm | "
        f"PASS={out['t0_droid_folds']['fold3']['gate_pass']}",
        flush=True,
    )
    del ds3, m3, data; gc.collect(); torch.cuda.empty_cache()
    return out


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Run Batch-1 gates (T5A GT ceilings, T0 Clean/Val/DROID gates, Fold-0 DROID diag).")
    parser.parse_args()
    t0 = time.perf_counter()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if OUT_PATH.exists():
        report = json.loads(OUT_PATH.read_text())
        print(f"Resuming from {OUT_PATH} (existing sections: {list(report.keys())})", flush=True)
    else:
        report = {
            "stage": "batch1_t0_t5a_droid_diag_a",
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }

    if "t5a_gt_chunked_bc_ceilings" not in report:
        report["t5a_gt_chunked_bc_ceilings"] = run_t5a_gt_ceilings()
        OUT_PATH.write_text(json.dumps(_json_clean(report), indent=2))

    if "t0_clean_and_val_gates" not in report:
        report["t0_clean_and_val_gates"] = run_t0_clean_and_val_gates()
        OUT_PATH.write_text(json.dumps(_json_clean(report), indent=2))

    if "t0_droid_and_diag_a" not in report:
        report["t0_droid_and_diag_a"] = run_t0_droid_and_diag_a()
    report["total_elapsed_sec"] = round(time.perf_counter() - t0, 2)
    OUT_PATH.write_text(json.dumps(_json_clean(report), indent=2))
    print(f"\nBATCH 1 (T5A + T0 + T_DROID_DIAG-A) COMPLETE in {report['total_elapsed_sec']}s -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
