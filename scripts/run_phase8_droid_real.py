"""Stage C (#3): Real-World Robot Video Validation on `lerobot/droid_100`.

Zero synthetic compositing, zero proprioception, zero model modifications:
- 5-fold episode-disjoint CV (80 train eps -> 20 unseen real rooms/fold, fixed seed 2026).
- 100% room-disjoint split-half chunking (T_chunk=64, t_p1=65) for Stage-1 cross-fitting.
- All 7 compute-matched world models (`vit_fcg_jepa_v3`, `dino_wm`, `sigreg`, `slow_svreg`,
  `ac_mtm`, `jepa_bisim`, `cf_jepa`) run 100% unmodified with exact Phase-5/6 compute budgets.
- All 4 metric families + all 4 mandatory null/reference baselines evaluated on 100% of full
  variable-length held-out test episodes using strictly train-only Ridge probes (`lam=0.01*N_tr`).
- Saves all raw per-fold records, split metadata, action-leakage audit, and paired/Welch p-values
  to `results/phase8_droid_real.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
from scipy.stats import ttest_ind, ttest_rel
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baselines_3d import train_baseline_3d
from src.droid_real import (
    build_room_disjoint_chunked_train_dataset,
    evaluate_null_and_reference_baselines,
    evaluate_world_model_droid_fold,
    get_5fold_splits,
    load_droid_100_in_ram,
)
from src.vit_fcg_jepa import train_vit_fcg_jepa

OUT_PATH = ROOT / "results" / "phase8_droid_real.json"
ALL_METHODS = (
    "dino_wm",
    "sigreg",
    "slow_svreg",
    "ac_mtm",
    "jepa_bisim",
    "cf_jepa",
    "vit_fcg_jepa_v3",
)
HORIZONS = (1, 5, 10, 15)


def _json_clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, np.ndarray):
        return _json_clean(obj.tolist())
    return obj


def _flatten_numeric(d: Dict[str, Any], prefix: str = "") -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, v in d.items():
        key = f"{prefix}{k}" if not prefix else f"{prefix}.{k}"
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            fv = float(v)
            if math.isfinite(fv):
                out[key] = fv
        elif isinstance(v, dict) and k not in ("s12_protos", "s12_sites"):
            out.update(_flatten_numeric(v, prefix=key))
    return out


def _aggregate_across_folds(folds_dict: Dict[str, Any]) -> Dict[str, Any]:
    fold_keys = sorted(folds_dict.keys(), key=lambda x: int(x))
    n_folds = len(fold_keys)
    if n_folds == 0:
        return {}

    # Aggregate each of the 7 world models
    method_summaries: Dict[str, Any] = {}
    method_per_fold_flat: Dict[str, Dict[str, List[float]]] = {}
    for m in ALL_METHODS:
        recs = [folds_dict[fk]["methods"][m] for fk in fold_keys if m in folds_dict[fk]["methods"]]
        if not recs:
            continue
        flats = [_flatten_numeric(r) for r in recs]
        all_keys = sorted(set().union(*(f.keys() for f in flats)))
        sm: Dict[str, Any] = {"n_folds": len(recs)}
        per_k: Dict[str, List[float]] = {}
        for k in all_keys:
            vals = [f[k] for f in flats if k in f]
            if len(vals) == len(recs):
                arr = np.asarray(vals, dtype=np.float64)
                sm[k] = {
                    "mean": round(float(arr.mean()), 4),
                    "std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4),
                    "values": [round(float(x), 4) for x in arr],
                }
                per_k[k] = vals
        # Copy integer param/frame metadata directly for readability
        ts0 = recs[0].get("train_stats", {})
        if "total_trainable_params" in ts0:
            sm["total_trainable_params"] = int(ts0["total_trainable_params"])
        if "total_encoder_frames" in ts0:
            sm["total_encoder_frames"] = int(ts0["total_encoder_frames"])
        method_summaries[m] = sm
        method_per_fold_flat[m] = per_k

    # Aggregate null / reference baselines
    null_names = (
        "single_frame_action_leakage",
        "action_only_dead_reckoning_null",
        "frozen_dinov2_pca64",
        "oracle_gt_state_room_id_floor",
        "random_cross_ep_retrieval_floor",
    )
    null_summaries: Dict[str, Any] = {}
    pca_per_fold: Dict[str, List[float]] = {}
    for nn_key in null_names:
        recs = [folds_dict[fk]["null_baselines"][nn_key] for fk in fold_keys if nn_key in folds_dict[fk]["null_baselines"]]
        if not recs:
            continue
        flats = [_flatten_numeric(r) for r in recs]
        all_keys = sorted(set().union(*(f.keys() for f in flats)))
        sm = {"n_folds": len(recs)}
        for k in all_keys:
            vals = [f[k] for f in flats if k in f]
            if len(vals) == len(recs):
                arr = np.asarray(vals, dtype=np.float64)
                sm[k] = {
                    "mean": round(float(arr.mean()), 4),
                    "std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4),
                    "values": [round(float(x), 4) for x in arr],
                }
                if nn_key == "frozen_dinov2_pca64":
                    pca_per_fold[k] = vals
        null_summaries[nn_key] = sm

    # Paired & Welch p-values (v3 vs every baseline + frozen_dinov2_pca64)
    pvalues_v3: Dict[str, Any] = {}
    if "vit_fcg_jepa_v3" in method_per_fold_flat and n_folds >= 2:
        v3_f = method_per_fold_flat["vit_fcg_jepa_v3"]
        compare_targets: Dict[str, Dict[str, List[float]]] = {
            m: method_per_fold_flat[m] for m in ALL_METHODS if m != "vit_fcg_jepa_v3" and m in method_per_fold_flat
        }
        if pca_per_fold:
            compare_targets["frozen_dinov2_pca64"] = {f"eval.{k}": v for k, v in pca_per_fold.items()}
        for bm, bm_f in compare_targets.items():
            pv: Dict[str, Any] = {}
            for k in sorted(set(v3_f.keys()) & set(bm_f.keys())):
                if not k.startswith("eval."):
                    continue
                if "constant_state_null" in k or k.endswith("_n") or "n_pairs" in k or "n_frames" in k or "n_room" in k:
                    continue
                a = np.asarray(v3_f[k], dtype=np.float64)
                b = np.asarray(bm_f[k], dtype=np.float64)
                diff = a - b
                if float(np.std(diff)) < 1e-12:
                    p_rel = 1.0 if abs(float(diff.mean())) < 1e-12 else 0.0
                else:
                    p_rel = float(ttest_rel(a, b).pvalue)
                if float(np.std(a)) < 1e-12 and float(np.std(b)) < 1e-12:
                    p_wel = 1.0 if abs(float(diff.mean())) < 1e-12 else 0.0
                else:
                    p_wel = float(ttest_ind(a, b, equal_var=False).pvalue)
                pv[k[len("eval.") :]] = {
                    "v3_mean": round(float(a.mean()), 4),
                    "base_mean": round(float(b.mean()), 4),
                    "delta": round(float(a.mean() - b.mean()), 4),
                    "paired_p": round(p_rel, 6) if math.isfinite(p_rel) else None,
                    "welch_p": round(p_wel, 6) if math.isfinite(p_wel) else None,
                    "df_paired": int(n_folds - 1),
                }
            pvalues_v3[bm] = pv

    # Global parity assertions across all completed folds
    aux_all_deleted = all(
        bool(folds_dict[fk]["methods"][m]["train_stats"].get("auxiliaries_deleted", False))
        for fk in fold_keys
        for m in folds_dict[fk]["methods"]
    )
    splits_all_disjoint = all(
        bool(folds_dict[fk]["split_meta"]["room_disjoint_split_half_verified"])
        and bool(folds_dict[fk]["split_meta"]["train_test_disjoint_verified"])
        for fk in fold_keys
    )
    param_counts = {
        m: method_summaries[m].get("total_trainable_params")
        for m in ALL_METHODS
        if m in method_summaries
    }
    p_ref = param_counts.get("vit_fcg_jepa_v3", 1)
    max_param_delta_pct = max(abs(v - p_ref) / float(p_ref) * 100.0 for v in param_counts.values() if v is not None) if param_counts else 0.0

    return {
        "n_folds_completed": int(n_folds),
        "parity_verified": {
            "all_auxiliaries_deleted": aux_all_deleted,
            "all_splits_room_and_test_disjoint": splits_all_disjoint,
            "param_counts": param_counts,
            "max_param_delta_pct": round(float(max_param_delta_pct), 4),
            "param_parity_under_2pct": bool(max_param_delta_pct < 2.0),
        },
        "methods": method_summaries,
        "null_baselines": null_summaries,
        "pvalues_v3_vs_baselines": pvalues_v3,
    }


def _print_fold_compact(fold: int, fold_rec: Dict[str, Any]) -> None:
    sm = fold_rec["split_meta"]
    nb = fold_rec["null_baselines"]
    lk = nb["single_frame_action_leakage"]
    dr = nb["action_only_dead_reckoning_null"]
    pca = nb["frozen_dinov2_pca64"]
    gt_rm = nb["oracle_gt_state_room_id_floor"]
    rnd = nb["random_cross_ep_retrieval_floor"]
    print(
        f"\n[FOLD {fold}] sha={sm['split_sha256'][:16]} chunks={sm['n_chunks_total']} (2x{sm['n_half_balanced']}, "
        f"ret={sm['retained_train_frame_frac']:.3f}) te_frames={sm['total_test_frames_full']}",
        flush=True,
    )
    print(
        f"  Leakage audit: a_raw->g_t+1={lk['s_tp1_from_a_raw_t_audit']['grip_r2']:.4f} | "
        f"a_rel->g_t+1={lk['s_tp1_from_a_rel_t']['grip_r2']:.4f} | a_rel->s_t phys={lk['s_t_from_a_rel_t']['phys_all_r2']:.4f}",
        flush=True,
    )
    print(
        f"  Nulls: DR k5 d_xyz={dr['rollout_k5_delta_xyz_r2']:.3f} d_g={dr['rollout_k5_delta_grip_r2']:.3f} | "
        f"DR k10 d_xyz={dr['rollout_k10_delta_xyz_r2']:.3f} d_g={dr['rollout_k10_delta_grip_r2']:.3f} | "
        f"PCA64 stat={pca['static_xyz_r2']:.3f}/{pca['static_ori_sincos_r2']:.3f}/{pca['static_grip_r2']:.3f} "
        f"rm={pca['room_id_acc']:.3f} (GT_rm={gt_rm['room_id_acc']:.3f}) retr={pca['retr_xyz_cm']:.1f}cm (rnd={rnd['retr_xyz_cm']:.1f}cm)",
        flush=True,
    )
    for m in ALL_METHODS:
        if m not in fold_rec["methods"]:
            continue
        ev = fold_rec["methods"][m]["eval"]
        ts = fold_rec["methods"][m]["train_stats"]
        extra = ""
        if m == "vit_fcg_jepa_v3":
            extra = (
                f" [r_act={ts.get('r_active')} r_emb={ts.get('r_emb')} r_obj={ts.get('r_obj')} "
                f"obj_d={ts.get('obj_dim')} k_nc={ts.get('k_nc')} orth={ts.get('s2b_orth', 0):.3f}]"
            )
        print(
            f"  {m:16s}: stat(xyz/ori/g)={ev['static_xyz_r2']:+.3f}/{ev['static_ori_sincos_r2']:+.3f}/{ev['static_grip_r2']:+.3f} "
            f"| k5_d(xyz/ori/g)={ev['rollout_k5_delta_xyz_r2']:+.3f}/{ev['rollout_k5_delta_ori_sincos_r2']:+.3f}/{ev['rollout_k5_delta_grip_r2']:+.3f} "
            f"| k10_d(xyz/g)={ev['rollout_k10_delta_xyz_r2']:+.3f}/{ev['rollout_k10_delta_grip_r2']:+.3f} "
            f"| grsp(s/d5)={ev['grasp_event_grip_r2']:+.3f}/{ev['grasp_event_delta_grip_r2_k5']:+.3f} "
            f"| rm={ev['room_id_acc']:.3f} retr={ev['retr_xyz_cm']:.2f}cm/{ev['retr_ori_deg']:.1f}d/{ev['retr_grip']:.3f}"
            f" ({ts.get('train_time_sec', 0):.0f}s){extra}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=str, default="0,1,2,3,4", help="Comma-separated fold indices (0..4)")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--out", type=str, default=str(OUT_PATH))
    parser.add_argument("--fresh", action="store_true", help="Ignore existing output JSON and start fresh")
    args = parser.parse_args()

    folds_to_run = [int(x.strip()) for x in args.folds.split(",") if x.strip()]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load existing results if resuming across folds
    if out_path.exists() and not args.fresh:
        payload = json.loads(out_path.read_text())
        print(f"Resuming from {out_path} (existing folds: {sorted(payload.get('folds', {}).keys())})", flush=True)
    else:
        payload = {
            "stage": "phase8_stage_c_droid_100_real_robot_video",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "dataset": "lerobot/droid_100",
            "camera_view": "observation.images.exterior_image_1_left",
            "backbone": "vit_small_patch14_reg4_dinov2.lvd142m",
            "cv_protocol": {
                "n_folds": 5,
                "split_seed": 2026,
                "train_eps_per_fold": 80,
                "test_eps_per_fold": 20,
                "t_chunk": 64,
                "t_p1": 65,
                "ridge_lam_frac": 0.01,
                "horizons": list(HORIZONS),
                "zero_model_modifications": True,
                "zero_synthetic_compositing": True,
                "zero_proprioception": True,
            },
            "folds": {},
        }

    # Step 1: Decode AV1 and extract FrozenDINOv2 patch tokens ONCE into CPU RAM
    print("Loading & AV1-decoding lerobot/droid_100 -> FrozenDINOv2 (32212, 256, 384) bf16 in CPU RAM...", flush=True)
    data = load_droid_100_in_ram(device=args.device)
    payload["decode_audit"] = data.decode_audit
    print(
        f"Decoded {data.decode_audit['decoded_frames']} frames in {data.decode_audit['decode_and_dinov2_sec']}s | "
        f"rgb_meta_diffs={data.decode_audit['ep0_2_rgb_mean_max_abs_diff_vs_meta']} | "
        f"corr(a_raw6, g_t+1)={data.decode_audit['corr_raw_a6_vs_next_grip']} -> "
        f"corr(da_rel6, g_t+1)={data.decode_audit['corr_rel_da6_vs_next_grip']} "
        f"(corr vs dg={data.decode_audit['corr_rel_da6_vs_delta_grip']})",
        flush=True,
    )

    splits = get_5fold_splits(seed=2026)

    for fold in folds_to_run:
        fk = str(fold)
        t_fold = time.perf_counter()
        train_eps, test_eps = splits[fold]
        train_ds, split_meta = build_room_disjoint_chunked_train_dataset(data, train_eps, test_eps, fold=fold, t_chunk=64)

        print(f"\n==================== FOLD {fold} / 4 ====================", flush=True)
        print(
            f"Split SHA={split_meta['split_sha256'][:16]} | chunks=2x{split_meta['n_half_balanced']}={split_meta['n_chunks_total']} "
            f"(raw A={split_meta['n_chunks_A_raw']}, B={split_meta['n_chunks_B_raw']}, ret={split_meta['retained_train_frame_frac']:.3f}, "
            f"skipped_short={split_meta['skipped_short_train_eps']})",
            flush=True,
        )

        # Evaluate all 4 mandatory null / reference baselines
        null_res = evaluate_null_and_reference_baselines(
            data, train_eps, test_eps, horizons=HORIZONS, device=args.device
        )

        # Train & evaluate all 7 unmodified world models
        methods_res: Dict[str, Any] = {}
        for m in ALL_METHODS:
            tm0 = time.perf_counter()
            if m == "vit_fcg_jepa_v3":
                model, tr_stats = train_vit_fcg_jepa(
                    train_ds,
                    seed=fold,
                    s2a_steps=1100,
                    s2b_steps=1400,
                    geo_dim=52,
                    s1_kwargs={"use_knc_guard": False},
                    device=args.device,
                )
            elif m == "dino_wm":
                model, tr_stats = train_baseline_3d(
                    "dino_wm", train_ds, seed=fold, n_steps=2400, device=args.device
                )
            else:
                model, tr_stats = train_baseline_3d(
                    m, train_ds, seed=fold, n_steps=2800, device=args.device
                )

            assert tr_stats.get("auxiliaries_deleted", False) is True, f"{m} did not verify auxiliaries_deleted!"
            ev_res = evaluate_world_model_droid_fold(
                model, data, train_eps, test_eps, horizons=HORIZONS, device=args.device
            )
            wall_m = round(time.perf_counter() - tm0, 2)
            methods_res[m] = {
                "seed": int(fold),
                "wall_sec": wall_m,
                "train_stats": tr_stats,
                "eval": ev_res,
            }
            print(
                f"  done {m:16s} ({wall_m:5.1f}s) | stat xyz={ev_res['static_xyz_r2']:+.3f} ori={ev_res['static_ori_sincos_r2']:+.3f} "
                f"g={ev_res['static_grip_r2']:+.3f} | k5 d_xyz={ev_res['rollout_k5_delta_xyz_r2']:+.3f} "
                f"d_g={ev_res['rollout_k5_delta_grip_r2']:+.3f} | rm={ev_res['room_id_acc']:.3f} retr={ev_res['retr_xyz_cm']:.2f}cm",
                flush=True,
            )

            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        fold_rec = {
            "fold": int(fold),
            "fold_wall_sec": round(time.perf_counter() - t_fold, 2),
            "split_meta": split_meta,
            "null_baselines": null_res,
            "methods": methods_res,
        }
        payload["folds"][fk] = fold_rec
        payload["updated_utc"] = datetime.now(timezone.utc).isoformat()
        payload["summary"] = _aggregate_across_folds(payload["folds"])

        _print_fold_compact(fold, fold_rec)

        # Atomic checkpoint save after every fold
        tmp_path = out_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(_json_clean(payload), indent=2))
        os.replace(tmp_path, out_path)
        print(f"Saved checkpoint after Fold {fold} -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)", flush=True)

        del train_ds
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n=== ALL REQUESTED FOLDS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
