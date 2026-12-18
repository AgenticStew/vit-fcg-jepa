"""Batch 2B — Part 2: T4A (GT-Mask Attention Precision/Lift) + T4B (Zero-Shot 4-Regime OOD Transfer)
+ T4C (Paper/YouTube Genuine Real-Model Visual Demo Assets).

ZERO retraining — loads existing checkpoints from `/tmp/vit_fcg_cache/ckpts_v31/` and
`/tmp/vit_fcg_cache/ckpts_baselines/`!

Saves:
- `/home/agentic_works/video-studio/projects/vit-fcg-jepa/results/phase9_t4_attn_ood.json`
- `/tmp/vit_fcg_cache/viz_assets/{attn_gallery.npz, pm_davis_rollouts.npz, manip_davis_rollouts.npz}`
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import multiprocessing as mp
import os
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

warnings.filterwarnings("ignore", message=".*precision lowered by casting to float32.*")
warnings.filterwarnings("ignore", message=".*Box low's precision lowered.*")
warnings.filterwarnings("ignore", message=".*Box high's precision lowered.*")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import mujoco
import numpy as np
from scipy.stats import spearmanr, ttest_ind, ttest_rel
import torch
import torch.nn.functional as F

from src.backbone import FrozenDINOv2
from src.data_collect import _FreeSpaceArmWanderPolicy, _PointMazePlayPolicy
from src.davis_loader import get_davis_bank
from src.droid_real import DROID_ROOT, FFMPEG_BIN, PARQUET_REL_PATH, VIDEO_REL_PATH
from src.envs_3d import ManipSpace3DWrapper, PointMazeMediumWrapper, make_env
from src.eval_mpc_3d import (
    UnifiedPlannerModelView,
    _disjoint_ep_r2,
    build_verified_task_suite,
    get_frozen_mpc_config,
    plan_cem_batched,
)
from src.frozen_rl_3d import _ResLNChunkBCNet, _bc_chunk_eval_worker, _encode_tokens_frozen_bc
from scripts.run_phase9_t5b_chunked_bc import load_saved_world_model

CKPT_V31_DIR = Path("/tmp/vit_fcg_cache/ckpts_v31")
CKPT_BASE_DIR = Path("/tmp/vit_fcg_cache/ckpts_baselines")
CKPT_BC_DIR = Path("/tmp/vit_fcg_cache/ckpts_bc")
DROID_OOD_NPY = Path("/tmp/vit_fcg_cache/droid_ood_clips_30x90.npy")
VIZ_DIR = Path("/tmp/vit_fcg_cache/viz_assets")
OUT_PATH = PROJECT_ROOT / "results" / "phase9_t4_attn_ood.json"

ATTN_METHODS = ("vit_fcg_jepa_v31", "ac_mtm", "cf_jepa", "jepa_bisim", "sigreg")
OOD_METHODS = ("vit_fcg_jepa_v31", "ac_mtm", "cf_jepa", "jepa_bisim", "sigreg", "dino_wm")
SEEDS = [0, 1, 2]
OOD_REGIMES = ("ood_clean", "ood_droid_rooms", "ood_procedural_shapes", "ood_strobe_photometric")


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


def _ckpt_path(ds_name: str, method: str, seed: int) -> Path:
    if method == "vit_fcg_jepa_v31":
        return CKPT_V31_DIR / f"{ds_name}_v31_seed{seed}.pt"
    return CKPT_BASE_DIR / f"{ds_name}_{method}_seed{seed}.pt"


# -----------------------------------------------------------------------------
# Part T4A: Read-Only MuJoCo `mjOBJ_GEOM` Masks & Attention Grounding Metrics
# -----------------------------------------------------------------------------


def _build_entity_geom_sets(env: Any, env_name: str) -> Dict[str, set]:
    m = env._u.model
    entities: Dict[str, set] = {}
    if env_name == "pointmaze_medium":
        entities["agent"] = {int(env._point_geom_id)}
        walls = set()
        for gid in range(m.ngeom):
            gn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if gn.startswith("block_"):
                walls.add(int(gid))
        entities["walls"] = walls
    else:
        arm, c0, c1, btn, drw, win = set(), set(), set(), set(), set(), set()
        for gid in range(m.ngeom):
            if int(m.geom_group[gid]) == 5:
                continue
            bn = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[gid])) or "").lower()
            gn = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").lower()
            if bn.startswith("ur5e/"):
                arm.add(int(gid))
            elif bn == "object_0" or gn == "object_0":
                c0.add(int(gid))
            elif bn == "object_1" or gn == "object_1":
                c1.add(int(gid))
            elif "button" in bn or "btn" in gn:
                btn.add(int(gid))
            elif "drawer" in bn or "drawer" in gn:
                drw.add(int(gid))
            elif "window" in bn or "window" in gn:
                win.add(int(gid))
        entities["arm"] = arm
        entities["cube0"] = c0
        if env_name == "cube_double":
            entities["cube1"] = c1
        elif env_name == "scene":
            entities["button"] = btn
            entities["drawer"] = drw
            entities["window"] = win
    return entities


def _downsample_mask_16x16(mask_224: np.ndarray, thr: float = 0.10) -> np.ndarray:
    """Downsample `(224, 224)` bool mask to `(256,)` bool patches where fraction > `thr`."""
    frac = mask_224.astype(np.float32).reshape(16, 14, 16, 14).mean(axis=(1, 3)).reshape(256)
    return frac > thr


def _collect_t4a_probe_worker(args: Tuple[str, int, int]) -> Dict[str, Any]:
    env_name, n_eps, steps_per_ep = args
    if env_name == "pointmaze_medium":
        os.environ.pop("GALLIUM_DRIVER", None)
        os.environ.pop("MESA_D3D12_DEFAULT_ADAPTER_NAME", None)
    else:
        os.environ["GALLIUM_DRIVER"] = "d3d12"
        os.environ["MESA_D3D12_DEFAULT_ADAPTER_NAME"] = "NVIDIA"
    os.environ["MUJOCO_GL"] = "egl"

    mode = "task" if env_name == "pointmaze_medium" else "data_collection"
    env = make_env(env_name, distractor="test", mode=mode, terminate_at_goal=False, seed=4400)
    rng = np.random.default_rng(4400)
    ent_sets = None
    rgbs: List[np.ndarray] = []
    fg_masks_16: List[np.ndarray] = []
    bg_masks_16: List[np.ndarray] = []
    ent_masks_16: Dict[str, List[np.ndarray]] = {}

    try:
        for ep in range(n_eps):
            obs, _ = env.reset(seed=4400 + ep * 37)
            if ent_sets is None:
                ent_sets = _build_entity_geom_sets(env, env_name)
                for k in ent_sets:
                    ent_masks_16[k] = []
            pol = _PointMazePlayPolicy(env, rng) if env_name == "pointmaze_medium" else _FreeSpaceArmWanderPolicy(env, rng, max_steps=60, num_waypoints=3)
            pol.reset()
            for st in range(steps_per_ep):
                if st % 3 == 0:
                    seg, bg_m = env.render_segmentation()
                    is_geom = seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
                    gids = seg[:, :, 0]
                    # Strictly dynamic causal foreground for PointMaze = agent; for Manip = ~bg_mask (arm + all objects!)
                    if env_name == "pointmaze_medium":
                        ent_agent = is_geom & np.isin(gids, list(ent_sets["agent"]))
                        fg_224 = ent_agent
                    else:
                        fg_224 = ~bg_m
                    fg16 = _downsample_mask_16x16(fg_224, thr=0.10)
                    bg16 = _downsample_mask_16x16(bg_m, thr=0.50) & (~fg16)
                    rgbs.append(obs.copy())
                    fg_masks_16.append(fg16)
                    bg_masks_16.append(bg16)
                    for ek, gset in ent_sets.items():
                        em_224 = is_geom & np.isin(gids, list(gset))
                        ent_masks_16[ek].append(_downsample_mask_16x16(em_224, thr=0.08))
                if env_name == "pointmaze_medium":
                    act = pol.select_action()
                else:
                    if pol.done:
                        pol.reset()
                    act = pol.select_action(env.get_oracle_info())
                obs, _, _, _, _ = env.step(act)
    finally:
        env.close()

    return {
        "rgbs": np.stack(rgbs, 0),
        "fg_16": np.stack(fg_masks_16, 0),
        "bg_16": np.stack(bg_masks_16, 0),
        "ent_16": {k: np.stack(v, 0) for k, v in ent_masks_16.items()},
    }


@torch.no_grad()
def _extract_model_attn_256(model: torch.nn.Module, toks: torch.Tensor, device: str = "cuda") -> np.ndarray:
    """Return `(N, 256)` query-averaged spatial attention weights (summing <= 1 due to null sink)."""
    dev = torch.device(device)
    outs = []
    for s in range(0, len(toks), 128):
        tb = toks[s : s + 128].to(dev, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=dev.type == "cuda", dtype=torch.bfloat16):
            _, _, attn = model.encode_tokens(tb)  # (B, Q=16, 256)
        outs.append(attn.float().mean(dim=1).cpu().numpy())
    return np.concatenate(outs, 0)


def _score_attention_grounding(attn_256: np.ndarray, fg_16: np.ndarray, bg_16: np.ndarray, ent_16: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Compute exact GT-mask attention precision, density lift, bg rejection, and per-entity lifts."""
    spatial_sum = attn_256.sum(axis=-1)  # (N,)
    fg_mass = (attn_256 * fg_16.astype(np.float32)).sum(axis=-1)
    bg_mass = (attn_256 * bg_16.astype(np.float32)).sum(axis=-1)

    prec_spatial = float(np.mean(fg_mass / (spatial_sum + 1e-8)))
    fg_frac_total = float(np.mean(fg_mass))
    total_bg_rej = float(np.mean(1.0 - bg_mass))
    null_sink_mass = float(np.mean(1.0 - spatial_sum))

    # Density lift = (mean_{p in fg} a_p) / (mean_{p in bg} a_p)
    fg_cnt = fg_16.sum(axis=-1)
    bg_cnt = bg_16.sum(axis=-1)
    valid = (fg_cnt > 0) & (bg_cnt > 0)
    fg_dens = fg_mass[valid] / fg_cnt[valid]
    bg_dens = bg_mass[valid] / bg_cnt[valid]
    # Ratio of frame-mean densities (robust against single-frame zero bg density)
    lift_ratio = float(np.mean(fg_dens) / (np.mean(bg_dens) + 1e-8))
    lift_per_frame_med = float(np.median(fg_dens / (bg_dens + 1e-8)))

    out = {
        "fg_attn_precision_over_spatial": round(prec_spatial, 4),
        "fg_attn_frac_total": round(fg_frac_total, 4),
        "fg_bg_density_lift": round(lift_ratio, 3),
        "fg_bg_density_lift_median": round(lift_per_frame_med, 3),
        "total_bg_rejection": round(total_bg_rej, 4),
        "null_sink_mass": round(null_sink_mass, 4),
        "gt_fg_patch_frac": round(float(fg_16.mean()), 4),
        "gt_bg_patch_frac": round(float(bg_16.mean()), 4),
    }
    for ek, em in ent_16.items():
        ec = em.sum(axis=-1)
        ve = (ec > 0) & (bg_cnt > 0)
        if int(ve.sum()) >= 5:
            ed = (attn_256[ve] * em[ve].astype(np.float32)).sum(axis=-1) / ec[ve]
            bd = bg_mass[ve] / bg_cnt[ve]
            out[f"{ek}_lift"] = round(float(np.mean(ed) / (np.mean(bd) + 1e-8)), 3)
            out[f"{ek}_attn_frac"] = round(float(np.mean((attn_256[ve] * em[ve].astype(np.float32)).sum(axis=-1))), 4)
    return out


def run_t4a(backbone: FrozenDINOv2) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    print("\n" + "=" * 88 + "\nT4A: Read-Only MuJoCo mjOBJ_GEOM Attention Precision & Entity Lift (4 DAVIS Envs x 3 Seeds)\n" + "=" * 88, flush=True)
    ctx = mp.get_context("spawn")
    specs = [
        ("pointmaze_medium_davis", "pointmaze_medium"),
        ("cube_single_davis", "cube_single"),
        ("cube_double_davis", "cube_double"),
        ("scene_davis", "scene"),
    ]
    results_t4a: Dict[str, Any] = {}
    viz_gallery: Dict[str, Any] = {}

    for ds_name, env_name in specs:
        with ctx.Pool(1) as pool:
            bundle = pool.map(_collect_t4a_probe_worker, [(env_name, 10, 60)])[0]
        rgbs = bundle["rgbs"]  # (200, 224, 224, 3)
        fg16, bg16, ent16 = bundle["fg_16"], bundle["bg_16"], bundle["ent_16"]
        toks = backbone.encode_images(rgbs, batch_size=128, to_cpu=True)

        runs_by_m: Dict[str, Dict[str, Any]] = {}
        for m in ATTN_METHODS:
            runs_by_m[m] = {}
            for s in SEEDS:
                cp = _ckpt_path(ds_name, m, s)
                assert cp.exists(), f"Missing checkpoint {cp}"
                model, _ = load_saved_world_model(cp, device="cuda")
                attn = _extract_model_attn_256(model, toks, device="cuda")
                runs_by_m[m][str(s)] = _score_attention_grounding(attn, fg16, bg16, ent16)
                # Save 6 representative frames + heatmaps for Paper/YouTube gallery (seed 0)
                if s == 0 and m in ("vit_fcg_jepa_v31", "sigreg", "ac_mtm") and env_name in ("pointmaze_medium", "cube_double", "scene"):
                    pick = np.linspace(10, len(rgbs) - 10, 6).round().astype(int)
                    viz_gallery[f"{env_name}_rgb"] = rgbs[pick]
                    viz_gallery[f"{env_name}_fg16"] = fg16[pick]
                    viz_gallery[f"{env_name}_bg16"] = bg16[pick]
                    viz_gallery[f"{env_name}_attn_{m}"] = attn[pick].reshape(-1, 16, 16)
                del model; gc.collect(); torch.cuda.empty_cache()

        # Summarize + p-values
        all_keys = list(runs_by_m["vit_fcg_jepa_v31"]["0"].keys())
        sm_m: Dict[str, Any] = {}
        per_m: Dict[str, Dict[str, List[float]]] = {}
        for m in ATTN_METHODS:
            per_m[m] = {k: [runs_by_m[m][str(s)][k] for s in SEEDS] for k in all_keys}
            sm_m[m] = {
                k: {"mean": round(float(np.mean(vs)), 4), "std": round(float(np.std(vs, ddof=1)), 4), "values": [round(v, 4) for v in vs]}
                for k, vs in per_m[m].items()
            }
        pvs = {
            bm: {k: _stat_pair(per_m["vit_fcg_jepa_v31"][k], per_m[bm][k]) for k in all_keys}
            for bm in ATTN_METHODS if bm != "vit_fcg_jepa_v31"
        }
        results_t4a[ds_name] = {"runs": runs_by_m, "summary": sm_m, "pvalues_v31_vs_baselines": pvs}

        print(f"\n  [{ds_name}] (gt_fg_frac={sm_m['vit_fcg_jepa_v31']['gt_fg_patch_frac']['mean']:.3f}):", flush=True)
        for m in ATTN_METHODS:
            s0 = sm_m[m]
            ents_str = " ".join(f"{k}={s0[k]['mean']:.2f}x" for k in all_keys if k.endswith("_lift") and not k.startswith("fg_bg"))
            print(
                f"    {m:16s}: prec={s0['fg_attn_precision_over_spatial']['mean']:.3f} lift={s0['fg_bg_density_lift']['mean']:6.2f}x "
                f"bg_rej={s0['total_bg_rejection']['mean']:.3f} sink={s0['null_sink_mass']['mean']:.3f} | {ents_str}",
                flush=True,
            )
    return results_t4a, viz_gallery


# -----------------------------------------------------------------------------
# Part T4B: Zero-Shot 4-Regime OOD Distractor Transfer (ZERO Retraining!)
# -----------------------------------------------------------------------------


def _ensure_droid_ood_npy(n_clips: int = 30, frames_per_clip: int = 90) -> Path:
    """Decode first `n_clips` real DROID-100 episodes to (n_clips, frames_per_clip, 224, 224, 3) uint8 mmap file."""
    if DROID_OOD_NPY.exists():
        return DROID_OOD_NPY
    import pyarrow.parquet as pq
    tbl = pq.read_table(DROID_ROOT / PARQUET_REL_PATH, columns=["episode_index"])
    ep_ids = tbl["episode_index"].to_numpy()
    lens = np.bincount(ep_ids)
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
    need_total = int(starts[n_clips])

    cmd = [
        FFMPEG_BIN, "-v", "error", "-c:v", "libdav1d",
        "-i", str(DROID_ROOT / VIDEO_REL_PATH),
        "-vframes", str(need_total),
        "-vf", "scale=224:224:flags=bicubic",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    raw = subprocess.check_output(cmd)
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(need_total, 224, 224, 3)
    out = np.empty((n_clips, frames_per_clip, 224, 224, 3), dtype=np.uint8)
    for e in range(n_clips):
        s, L = int(starts[e]), int(lens[e])
        idx = np.linspace(0, max(0, L - 1), frames_per_clip).round().astype(np.int64) if L < frames_per_clip else np.arange(frames_per_clip)
        out[e] = arr[s + idx]
    DROID_OOD_NPY.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(DROID_OOD_NPY), out)
    return DROID_OOD_NPY


def _load_droid_mmap() -> np.ndarray:
    return np.load(str(DROID_OOD_NPY), mmap_mode="r")


def _render_procedural_bg(clip_id: int, step: int) -> np.ndarray:
    """Deterministic unseen procedural shapes/stripes/checkerboard moving background (224, 224, 3) uint8."""
    yy, xx = np.mgrid[0:224, 0:224].astype(np.float32)
    t = float(step) * 0.14
    ang = (clip_id * 0.63) % (2.0 * math.pi)
    u = xx * math.cos(ang) + yy * math.sin(ang)
    v = -xx * math.sin(ang) + yy * math.cos(ang)
    kind = clip_id % 3
    if kind == 0:
        # Moving high-contrast diagonal colored stripes + orbiting circles
        s1 = (np.sin(0.11 * u + 2.2 * t) > 0).astype(np.float32)
        s2 = (np.sin(0.07 * v - 1.7 * t) > 0).astype(np.float32)
        r = 40 + 190 * s1
        g = 40 + 180 * s2
        b = 50 + 180 * (1.0 - s1 * s2)
    elif kind == 1:
        # Scrolling colorful checkerboard
        sz = 18 + (clip_id % 4) * 6
        c1 = (((xx + step * 3.5) // sz).astype(np.int32) + ((yy + step * 2.1) // sz).astype(np.int32)) % 2
        r = np.where(c1 == 0, 230.0, 35.0)
        g = np.where(c1 == 0, 60.0 + (clip_id * 17) % 140, 210.0)
        b = np.where(c1 == 0, 180.0, 40.0 + (clip_id * 29) % 140)
    else:
        # Concentric moving rings + sliding bright blocks
        cx, cy = 112.0 + 48.0 * math.cos(t + clip_id), 112.0 + 48.0 * math.sin(1.3 * t + clip_id)
        rad = np.hypot(xx - cx, yy - cy)
        ring = 0.5 + 0.5 * np.sin(0.18 * rad - 3.0 * t)
        r = 255.0 * ring
        g = 255.0 * (0.5 + 0.5 * np.cos(0.09 * xx + 2.0 * t))
        b = 255.0 * (1.0 - ring)
    # Add 2 moving high-contrast geometric discs
    for k in range(2):
        dx = 112.0 + 75.0 * math.sin(0.9 * t + clip_id * 1.7 + k * 2.5)
        dy = 112.0 + 75.0 * math.cos(1.2 * t + clip_id * 0.9 + k * 1.9)
        disc = ((xx - dx) ** 2 + (yy - dy) ** 2) < (24.0 ** 2)
        r = np.where(disc, 250.0 if k == 0 else 20.0, r)
        g = np.where(disc, 230.0 if k == 0 else 245.0, g)
        b = np.where(disc, 25.0 if k == 0 else 240.0, b)
    return np.stack([r, g, b], axis=-1).clip(0, 255).astype(np.uint8)


def _render_strobe_photometric_bg(davis_bank: Any, clip_id: int, step: int, rng_seed: int) -> np.ndarray:
    """Color-inverted + channel-permuted + high-contrast + frame-uncorrelated strobe background from test DAVIS."""
    r = np.random.default_rng(rng_seed * 100003 + clip_id * 997 + step * 31)
    test_clips = davis_bank.get_split_clips("test")
    cname = test_clips[int(r.integers(0, len(test_clips)))]
    frames = davis_bank._load_clip_frames(cname)
    bg = frames[int(r.integers(0, len(frames)))].copy()
    # Color inversion + random channel permutation + heavy contrast gain (1.6x)
    bg = 255 - bg
    perm = r.permutation(3)
    bg = bg[:, :, perm]
    bg_f = (bg.astype(np.float32) - 127.5) * 1.60 + 127.5
    if step % 2 == 1:
        bg_f = 255.0 - bg_f  # strobe polarity flip every other frame!
    return bg_f.clip(0, 255).astype(np.uint8)


def _composite_ood_frame(
    clean_rgb: np.ndarray,
    bg_mask: np.ndarray,
    regime: str,
    clip_id: int,
    step: int,
    droid_clips: Optional[np.ndarray],
    davis_bank: Any,
    rng_seed: int = 0,
) -> np.ndarray:
    if regime == "ood_clean":
        return clean_rgb
    if regime == "ood_droid_rooms":
        assert droid_clips is not None
        cl = droid_clips[clip_id % droid_clips.shape[0]]
        bg = cl[step % cl.shape[0]]
    elif regime == "ood_procedural_shapes":
        bg = _render_procedural_bg(clip_id, step)
    elif regime == "ood_strobe_photometric":
        bg = _render_strobe_photometric_bg(davis_bank, clip_id, step, rng_seed)
    else:
        raise ValueError(regime)
    out = clean_rgb.copy()
    out[bg_mask] = bg[bg_mask]
    return out


def _collect_ood_frames_worker(args: Tuple[str, str, int]) -> Dict[str, Any]:
    """Subprocess worker for MuJoCo rendering (zero EGL driver conflicts in main process!)."""
    env_name, regime, seed = args
    if env_name == "pointmaze_medium":
        os.environ.pop("GALLIUM_DRIVER", None)
        os.environ.pop("MESA_D3D12_DEFAULT_ADAPTER_NAME", None)
    else:
        os.environ["GALLIUM_DRIVER"] = "d3d12"
        os.environ["MESA_D3D12_DEFAULT_ADAPTER_NAME"] = "NVIDIA"
    os.environ["MUJOCO_GL"] = "egl"

    droid_clips = _load_droid_mmap() if regime == "ood_droid_rooms" else None
    davis_bank = get_davis_bank() if regime == "ood_strobe_photometric" else None
    mode = "task" if env_name == "pointmaze_medium" else "data_collection"
    env = make_env(env_name, distractor="none", mode=mode, terminate_at_goal=False, seed=seed)
    rng = np.random.default_rng(seed)

    n_ev, ep_len = 20, 80
    ev_frames = np.empty((n_ev, ep_len + 1, 224, 224, 3), dtype=np.uint8)
    ev_gt_list = []
    pair_v1, pair_v2 = [], []
    try:
        for ep in range(n_ev):
            env.reset(seed=seed + ep * 41)
            pol = _PointMazePlayPolicy(env, rng) if env_name == "pointmaze_medium" else _FreeSpaceArmWanderPolicy(env, rng, max_steps=60, num_waypoints=3)
            pol.reset()
            c_id = ep
            gts_ep = []
            for st in range(ep_len + 1):
                rgb, bg_m = env._render_rgb_and_bgmask(need_mask=True)
                assert bg_m is not None
                f1 = _composite_ood_frame(rgb, bg_m, regime, c_id, st, droid_clips, davis_bank, seed + ep)
                ev_frames[ep, st] = f1
                gts_ep.append(env.get_gt_state_vector())
                if len(pair_v1) < 160 and st % 5 == 0 and regime != "ood_clean":
                    f2 = _composite_ood_frame(rgb, bg_m, regime, c_id + 13, st + 17, droid_clips, davis_bank, seed + ep + 77)
                    pair_v1.append(f1); pair_v2.append(f2)
                if st < ep_len:
                    if env_name == "pointmaze_medium":
                        act = pol.select_action()
                    else:
                        if pol.done:
                            pol.reset()
                        act = pol.select_action(env._u.compute_ob_info())
                    env._env.step(act)
            ev_gt_list.append(np.stack(gts_ep, 0))
    finally:
        env.close()

    return {
        "ev_frames": ev_frames,
        "ev_gt": np.stack(ev_gt_list, 0),
        "pair_v1": np.stack(pair_v1, 0) if pair_v1 else None,
        "pair_v2": np.stack(pair_v2, 0) if pair_v2 else None,
    }


def _collect_ood_probe_suite(
    env_name: str,
    regime: str,
    backbone: FrozenDINOv2,
    seed: int = 990,
) -> Dict[str, Any]:
    """Collect read-only OOD probe suite via isolated spawn worker + CUDA backbone encoding."""
    ctx = mp.get_context("spawn")
    with ctx.Pool(1) as pool:
        raw = pool.map(_collect_ood_frames_worker, [(env_name, regime, seed)])[0]
    ev_frames = raw["ev_frames"]
    n_ev, t_p1 = ev_frames.shape[:2]
    ev_toks = backbone.encode_images(ev_frames.reshape(-1, 224, 224, 3), batch_size=128, to_cpu=True).reshape(n_ev, t_p1, 256, 384)
    p1_tok = backbone.encode_images(raw["pair_v1"], batch_size=128, to_cpu=True) if raw["pair_v1"] is not None else None
    p2_tok = backbone.encode_images(raw["pair_v2"], batch_size=128, to_cpu=True) if raw["pair_v2"] is not None else None
    return {
        "env_name": env_name,
        "regime": regime,
        "ev_toks": ev_toks,
        "ev_gt": raw["ev_gt"],
        "p1_tok": p1_tok,
        "p2_tok": p2_tok,
    }


@torch.no_grad()
def _eval_model_on_ood_suite(model: torch.nn.Module, suite: Dict[str, Any], device: str = "cuda") -> Dict[str, float]:
    dev = torch.device(device)
    view = UnifiedPlannerModelView(model)
    ev_toks, ev_gt = suite["ev_toks"], suite["ev_gt"]
    n_ev, t_p1 = ev_toks.shape[:2]
    flat = ev_toks.reshape(-1, 256, 384)
    zs = [view.encode_probe(flat[s : s + 256].to(dev))[0].cpu().numpy() for s in range(0, len(flat), 256)]
    z_ev = np.concatenate(zs, 0).reshape(n_ev, t_p1, -1)
    z_std = float(np.sqrt(np.mean(np.var(z_ev.reshape(-1, z_ev.shape[-1]), axis=0)) * z_ev.shape[-1] + 1e-8))

    out: Dict[str, float] = {}
    if suite["p1_tok"] is not None:
        z1 = view.encode_probe(suite["p1_tok"].to(dev))[0].cpu().numpy()
        z2 = view.encode_probe(suite["p2_tok"].to(dev))[0].cpu().numpy()
        out["ood_xvid_inv"] = round(float(np.mean(np.linalg.norm(z1 - z2, axis=-1)) / z_std), 4)
    else:
        out["ood_xvid_inv"] = 0.0

    if suite["env_name"] == "pointmaze_medium":
        out["ood_agent_xy_r2"] = _disjoint_ep_r2(z_ev, ev_gt[:, :, 0:2])
        # Euclidean Spearman on sampled pairs
        zf = z_ev.reshape(-1, z_ev.shape[-1])
        xyf = ev_gt[:, :, 0:2].reshape(-1, 2)
        rng = np.random.default_rng(7)
        i1, i2 = rng.integers(0, len(zf), 1500), rng.integers(0, len(zf), 1500)
        dz = np.linalg.norm(zf[i1] - zf[i2], axis=-1)
        dxy = np.linalg.norm(xyf[i1] - xyf[i2], axis=-1)
        out["ood_eucl_spearman"] = round(float(spearmanr(dz, dxy).statistic), 4)
    else:
        # cube_single dormant cube + arm + grip
        c_pos = ev_gt[:, :, 5:8]
        dc = np.linalg.norm(np.diff(c_pos, axis=1, prepend=c_pos[:, :1]), axis=-1)
        dorm = dc < 0.002
        out["ood_cube0_dormant_r2"] = _disjoint_ep_r2(z_ev, c_pos, mask=dorm)
        out["ood_arm_xyz_r2"] = _disjoint_ep_r2(z_ev, ev_gt[:, :, 0:3])
        out["ood_arm_grip_r2"] = _disjoint_ep_r2(z_ev, ev_gt[:, :, 4:5])
    return out


def _ood_pm_mpc_worker(pipe, regime: str, base_seed: int) -> None:
    os.environ.pop("GALLIUM_DRIVER", None)
    os.environ.pop("MESA_D3D12_DEFAULT_ADAPTER_NAME", None)
    os.environ["MUJOCO_GL"] = "egl"
    droid_clips = _load_droid_mmap() if regime == "ood_droid_rooms" else None
    davis_bank = get_davis_bank() if regime == "ood_strobe_photometric" else None
    env = make_env("pointmaze_medium", distractor="none", mode="task", terminate_at_goal=False, seed=base_seed)
    assert isinstance(env, PointMazeMediumWrapper)
    clip_id, step_c, cur_task, init_gt = 0, 0, None, None
    try:
        while True:
            cmd, payload = pipe.recv()
            if cmd == "close":
                break
            elif cmd == "reset_task":
                cur_task = payload
                t_seed = int(cur_task["task_seed"])
                clip_id = int(cur_task["task_idx"]) % 30
                step_c = 0
                env.reset(seed=t_seed)
                env.set_task_xy(cur_task["init_xy"], cur_task["goal_xy"], resample_video=False)
                rgb, bg_m = env._render_rgb_and_bgmask(need_mask=True)
                assert bg_m is not None
                obs = _composite_ood_frame(rgb, bg_m, regime, clip_id, step_c, droid_clips, davis_bank, t_seed)
                # Render cross-background goal image over an independent different OOD clip!
                env._goal_data.qpos[:] = env._u.data.qpos
                env._goal_data.qvel[:] = 0.0
                env._goal_data.qpos[0:2] = np.asarray(cur_task["goal_xy"], dtype=np.float64)
                mujoco.mj_forward(env._u.model, env._goal_data)
                grgb, gbgm = env._render_rgb_and_bgmask(need_mask=True, data=env._goal_data)
                assert gbgm is not None
                g_img = _composite_ood_frame(grgb, gbgm, regime, (clip_id + 13) % 30, 25, droid_clips, davis_bank, t_seed + 555)
                init_gt = env.get_gt_state()
                pipe.send((obs, g_img, env.get_goal_metrics()))
            elif cmd == "step_macro":
                action, repeat = payload
                obs_prev, obs_cur = None, None
                ever_s = False
                for _ in range(repeat):
                    obs_prev = obs_cur
                    env._env.step(action)
                    step_c += 1
                    rgb, bg_m = env._render_rgb_and_bgmask(need_mask=True)
                    assert bg_m is not None
                    obs_cur = _composite_ood_frame(rgb, bg_m, regime, clip_id, step_c, droid_clips, davis_bank, int(cur_task["task_seed"]))
                    gm = env.get_goal_metrics()
                    if gm["success"] > 0.5:
                        ever_s = True
                pipe.send((obs_prev, obs_cur, gm, ever_s))
            elif cmd == "final_progress":
                assert cur_task is not None and init_gt is not None
                gm = env.get_goal_metrics()
                d0 = float(np.linalg.norm(init_gt["agent_xy"] - np.array(cur_task["goal_xy"])))
                d1 = float(gm["goal_dist"])
                prog = float(np.clip((d0 - d1) / max(d0, 1e-6), -1.0, 1.0))
                pipe.send((d0, d1, prog, gm))
    finally:
        env.close()
        pipe.close()


@torch.no_grad()
def evaluate_ood_pointmaze_cem(
    model: torch.nn.Module,
    backbone: FrozenDINOv2,
    regime: str,
    tasks: List[Dict[str, Any]],
    seed: int = 0,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Closed-loop 20-task CEM-MPC on PointMaze under zero-shot OOD regime (exact frozen MPC config!)."""
    cfg = get_frozen_mpc_config("pointmaze_medium")
    view = UnifiedPlannerModelView(model)
    dev = torch.device(device)
    n_tasks = len(tasks)
    w_ev = min(10, n_tasks)
    ctx = mp.get_context("spawn")
    pipes, procs = [], []
    for wi in range(w_ev):
        p_par, p_ch = ctx.Pipe()
        pr = ctx.Process(target=_ood_pm_mpc_worker, args=(p_ch, regime, seed * 733 + wi))
        pr.start(); p_ch.close()
        pipes.append(p_par); procs.append(pr)

    gen = torch.Generator(device=dev); gen.manual_seed(seed * 20011 + 7)
    ep_recs = []
    try:
        for b0 in range(0, n_tasks, w_ev):
            bt = tasks[b0 : b0 + w_ev]
            bc = len(bt)
            for i in range(bc):
                pipes[i].send(("reset_task", bt[i]))
            obs_l, gimg_l = [], []
            for i in range(bc):
                ob, gi, _ = pipes[i].recv()
                obs_l.append(ob); gimg_l.append(gi)
            z_cur = view.encode_plan(backbone.encode_images(np.stack(obs_l, 0), batch_size=bc, to_cpu=False))
            z_goal = view.encode_plan(backbone.encode_images(np.stack(gimg_l, 0), batch_size=bc, to_cpu=False))
            dz_cur = torch.zeros_like(z_cur)
            prev_mean = None
            ever_s = [False] * bc
            plan_buf = None
            buf_pos = 0

            for ms in range(cfg.max_macro_steps):
                if plan_buf is None or buf_pos >= cfg.replan_every:
                    plan_buf, prev_mean = plan_cem_batched(
                        view, z_cur, None if view.kind == "dino_wm" else dz_cur, z_goal, cfg, prev_mean, gen
                    )
                    buf_pos = 0
                a_np = plan_buf[:, buf_pos].cpu().numpy()
                buf_pos += 1
                for i in range(bc):
                    pipes[i].send(("step_macro", (a_np[i], cfg.action_repeat)))
                prv_l, cur_l = [], []
                for i in range(bc):
                    op, oc, gm, es = pipes[i].recv()
                    prv_l.append(op if op is not None else oc); cur_l.append(oc)
                    if es or gm["success"] > 0.5:
                        ever_s[i] = True
                z_prv = view.encode_plan(backbone.encode_images(np.stack(prv_l, 0), batch_size=bc, to_cpu=False))
                z_cur = view.encode_plan(backbone.encode_images(np.stack(cur_l, 0), batch_size=bc, to_cpu=False))
                dz_cur = z_cur - z_prv

            for i in range(bc):
                pipes[i].send(("final_progress", None))
            for i in range(bc):
                d0, d1, prog, gm = pipes[i].recv()
                ep_recs.append({
                    "task_idx": bt[i]["task_idx"],
                    "ever_success": float(ever_s[i] or gm["success"] > 0.5),
                    "final_success": float(gm["success"]),
                    "init_err": round(d0, 4),
                    "final_err": round(d1, 4),
                    "obj_progress": round(prog, 4),
                })
    finally:
        for p in pipes:
            try: p.send(("close", None))
            except Exception: pass
            p.close()
        for pr in procs:
            pr.join(timeout=10)

    return {
        "ever_success_rate": round(float(np.mean([r["ever_success"] for r in ep_recs])), 4),
        "final_success_rate": round(float(np.mean([r["final_success"] for r in ep_recs])), 4),
        "mean_obj_progress": round(float(np.mean([r["obj_progress"] for r in ep_recs])), 4),
        "mean_final_err": round(float(np.mean([r["final_err"] for r in ep_recs])), 4),
    }


def _build_tasks_spawn_worker(args: Tuple[str, str, int, int]) -> List[Dict[str, Any]]:
    env_name, distractor, seed, n_tasks = args
    if env_name == "pointmaze_medium":
        os.environ.pop("GALLIUM_DRIVER", None)
        os.environ.pop("MESA_D3D12_DEFAULT_ADAPTER_NAME", None)
    else:
        os.environ["GALLIUM_DRIVER"] = "d3d12"
        os.environ["MESA_D3D12_DEFAULT_ADAPTER_NAME"] = "NVIDIA"
    os.environ["MUJOCO_GL"] = "egl"
    return build_verified_task_suite(env_name, distractor=distractor, seed=seed, n_tasks=n_tasks)


def run_t4b(backbone: FrozenDINOv2, data: Dict[str, Any], force: bool = False) -> Dict[str, Any]:
    print("\n" + "=" * 88 + "\nT4B: Zero-Shot 4-Regime OOD Distractor Transfer (PointMaze CEM + CubeSingle Probes, 3 Seeds)\n" + "=" * 88, flush=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(len(SEEDS)) as pool:
        pm_tl = pool.map(_build_tasks_spawn_worker, [("pointmaze_medium", "none", s, 20) for s in SEEDS])
    pm_tasks = {s: pm_tl[i] for i, s in enumerate(SEEDS)}
    out: Dict[str, Any] = data.setdefault("t4b_zero_shot_ood_transfer", {"pointmaze_medium": {}, "cube_single": {}})
    out.setdefault("pointmaze_medium", {})
    out.setdefault("cube_single", {})

    for regime in OOD_REGIMES:
        if (not force) and regime in out["pointmaze_medium"] and regime in out["cube_single"]:
            print(f"  [T4B] {regime} already complete, skipping.", flush=True)
            continue
        print(f"\n--- OOD Regime: {regime} ---", flush=True)
        # 1) PointMaze OOD probes + 20-task closed-loop CEM-MPC
        pm_suite = _collect_ood_probe_suite("pointmaze_medium", regime, backbone, seed=990)
        pm_runs: Dict[str, Dict[str, Any]] = {}
        for m in OOD_METHODS:
            pm_runs[m] = {}
            for s in SEEDS:
                model, _ = load_saved_world_model(_ckpt_path("pointmaze_medium_davis", m, s), device="cuda")
                pr = _eval_model_on_ood_suite(model, pm_suite, device="cuda")
                cem = evaluate_ood_pointmaze_cem(model, backbone, regime, pm_tasks[s], seed=s, device="cuda")
                pm_runs[m][str(s)] = {**pr, **{f"cem_{k}": v for k, v in cem.items()}}
                del model; gc.collect(); torch.cuda.empty_cache()

        pm_keys = list(pm_runs["vit_fcg_jepa_v31"]["0"].keys())
        pm_sm = {
            m: {k: {"mean": round(float(np.mean([pm_runs[m][str(s)][k] for s in SEEDS])), 4),
                    "std": round(float(np.std([pm_runs[m][str(s)][k] for s in SEEDS], ddof=1)), 4)} for k in pm_keys}
            for m in OOD_METHODS
        }
        pm_pv = {
            bm: {k: _stat_pair([pm_runs["vit_fcg_jepa_v31"][str(s)][k] for s in SEEDS], [pm_runs[bm][str(s)][k] for s in SEEDS]) for k in pm_keys}
            for bm in OOD_METHODS if bm != "vit_fcg_jepa_v31"
        }
        out["pointmaze_medium"][regime] = {"runs": pm_runs, "summary": pm_sm, "pvalues_v31_vs_baselines": pm_pv}
        print("  [PM " + regime + "] " + " | ".join(f"{m}:CEM={pm_sm[m]['cem_ever_success_rate']['mean']:.2f},xy={pm_sm[m]['ood_agent_xy_r2']['mean']:.2f}" for m in OOD_METHODS), flush=True)

        # 2) Cube-Single OOD probes
        cs_suite = _collect_ood_probe_suite("cube_single", regime, backbone, seed=991)
        cs_runs: Dict[str, Dict[str, Any]] = {}
        for m in OOD_METHODS:
            cs_runs[m] = {}
            for s in SEEDS:
                model, _ = load_saved_world_model(_ckpt_path("cube_single_davis", m, s), device="cuda")
                cs_runs[m][str(s)] = _eval_model_on_ood_suite(model, cs_suite, device="cuda")
                del model; gc.collect(); torch.cuda.empty_cache()
        cs_keys = list(cs_runs["vit_fcg_jepa_v31"]["0"].keys())
        cs_sm = {
            m: {k: {"mean": round(float(np.mean([cs_runs[m][str(s)][k] for s in SEEDS])), 4),
                    "std": round(float(np.std([cs_runs[m][str(s)][k] for s in SEEDS], ddof=1)), 4)} for k in cs_keys}
            for m in OOD_METHODS
        }
        cs_pv = {
            bm: {k: _stat_pair([cs_runs["vit_fcg_jepa_v31"][str(s)][k] for s in SEEDS], [cs_runs[bm][str(s)][k] for s in SEEDS]) for k in cs_keys}
            for bm in OOD_METHODS if bm != "vit_fcg_jepa_v31"
        }
        out["cube_single"][regime] = {"runs": cs_runs, "summary": cs_sm, "pvalues_v31_vs_baselines": cs_pv}
        print("  [CS " + regime + "] " + " | ".join(f"{m}:c0={cs_sm[m]['ood_cube0_dormant_r2']['mean']:+.2f},xvid={cs_sm[m]['ood_xvid_inv']['mean']:.2f}" for m in OOD_METHODS), flush=True)

        _save_json(OUT_PATH, data)
        del pm_suite, cs_suite; gc.collect(); torch.cuda.empty_cache()
    return out


# -----------------------------------------------------------------------------
# Part T4C: Export Paper & YouTube Genuine Real-Model Visual Demo Assets
# -----------------------------------------------------------------------------


def _t4c_pm_env_worker(pipe) -> None:
    os.environ.pop("GALLIUM_DRIVER", None)
    os.environ.pop("MESA_D3D12_DEFAULT_ADAPTER_NAME", None)
    os.environ["MUJOCO_GL"] = "egl"
    env = make_env("pointmaze_medium", distractor="test", mode="task", terminate_at_goal=False, seed=0)
    assert isinstance(env, PointMazeMediumWrapper)
    try:
        while True:
            cmd, payload = pipe.recv()
            if cmd == "close":
                break
            elif cmd == "reset_task":
                tk = payload
                t_seed = int(tk["task_seed"])
                rng_g = np.random.default_rng(t_seed + 55555)
                env.reset(seed=t_seed)
                obs, _ = env.set_task_xy(tk["init_xy"], tk["goal_xy"], resample_video=False)
                gimg, _ = env.render_goal_image(goal_xy=tk["goal_xy"], video_split="test", exclude_clip=env.current_clip_name, rng=rng_g)
                pipe.send((obs, gimg, env.get_gt_state()["agent_xy"].copy(), float(env.get_goal_metrics()["goal_dist"])))
            elif cmd == "step":
                obs_c, _, _, _, _ = env.step(payload)
                gm = env.get_goal_metrics()
                pipe.send((obs_c, env.get_gt_state()["agent_xy"].copy(), float(gm["goal_dist"]), float(gm["success"])))
    finally:
        env.close()
        pipe.close()


@torch.no_grad()
def _record_manip_t5b_rollouts(backbone: FrozenDINOv2) -> Tuple[Path, Dict[str, Any]]:
    """Record live side-by-side closed-loop T5B manipulation rollouts on Cube-Single-DAVIS & Scene-DAVIS."""
    dev = torch.device("cuda")
    ctx = mp.get_context("spawn")
    export: Dict[str, Any] = {}
    meta: Dict[str, Any] = {}
    demo_methods = ("vit_fcg_jepa_v31", "sigreg", "ac_mtm")

    for ds_name, env_name, task_seed, n_scan in [
        ("cube_single_davis", "cube_single", 9500, 16),
        ("scene_davis", "scene", 9500, 16),
    ]:
        # Load seed 0 models + saved T5B BC policies
        models_bc: Dict[str, Tuple[torch.nn.Module, _ResLNChunkBCNet, Dict[str, torch.Tensor]]] = {}
        ok_all = True
        for m in demo_methods:
            bp = CKPT_BC_DIR / f"{ds_name}_{m}_seed0_bc.pt"
            if not bp.exists():
                ok_all = False
                break
            wm, _ = load_saved_world_model(_ckpt_path(ds_name, m, 0), device="cuda")
            bck = torch.load(str(bp), map_location="cpu", weights_only=False)
            pol = _ResLNChunkBCNet(
                in_dim=bck["in_dim"], act_dim=5, chunk_len=bck["chunk_len"], hidden=bck["hidden_dim"]
            ).to(dev)
            pol.load_state_dict(bck["state_dict"], strict=True)
            pol.eval()
            norm = {k: bck[k].to(dev).float() for k in ("z_mu", "z_sd", "g_mu", "g_sd")}
            models_bc[m] = (wm, pol, norm)
        if not ok_all:
            meta[ds_name] = {"skipped": "missing_bc_ckpt"}
            continue

        with ctx.Pool(1) as pool:
            tasks = pool.map(_build_tasks_spawn_worker, [(env_name, "test", task_seed, n_scan)])[0]
        p_par, p_ch = ctx.Pipe()
        pr = ctx.Process(target=_bc_chunk_eval_worker, args=(p_ch, env_name, "test", 777, False))
        pr.start(); p_ch.close()

        chosen: List[Dict[str, Any]] = []
        try:
            for tk in tasks:
                if len(chosen) >= 2:
                    break
                per_m: Dict[str, Any] = {}
                v31_ok = False
                for m in demo_methods:
                    wm, pol, norm = models_bc[m]
                    p_par.send(("reset_task", tk))
                    obs, g_cond, d0, gspec, ttype = p_par.recv()
                    frames = [obs.copy()]
                    tok0 = backbone.encode_images(obs[None], batch_size=1, to_cpu=False)
                    z0 = (_encode_tokens_frozen_bc(wm, tok0, dev) - norm["z_mu"]) / norm["z_sd"]
                    _, _, att0 = wm.encode_tokens(tok0)
                    attns = [att0.float().mean(1).squeeze(0).reshape(16, 16).cpu().numpy()]
                    z_hist = z0.unsqueeze(1).repeat(1, 4, 1)
                    gc_n = (torch.from_numpy(g_cond[None]).to(dev).float() - norm["g_mu"]) / norm["g_sd"]
                    ever_s = False
                    succ_seq = [0.0]
                    for _ in range(18):  # 72 steps
                        x_in = torch.cat([z_hist.reshape(1, -1), gc_n], dim=-1)
                        a_chunk = pol(x_in)[0].cpu().numpy()
                        for cs in range(4):
                            p_par.send(("step", a_chunk[cs]))
                            ob_n, gm_n, _ = p_par.recv()
                            frames.append(ob_n.copy())
                            if gm_n["success"] > 0.5:
                                ever_s = True
                            succ_seq.append(float(gm_n["success"]))
                            tok_n = backbone.encode_images(ob_n[None], batch_size=1, to_cpu=False)
                            zn = (_encode_tokens_frozen_bc(wm, tok_n, dev) - norm["z_mu"]) / norm["z_sd"]
                            z_hist = torch.cat([z_hist[:, 1:], zn.unsqueeze(1)], dim=1)
                            _, _, att_n = wm.encode_tokens(tok_n)
                            attns.append(att_n.float().mean(1).squeeze(0).reshape(16, 16).cpu().numpy())
                    per_m[m] = {
                        "frames": np.stack(frames, 0),
                        "attns": np.stack(attns, 0),
                        "succ": np.array(succ_seq, dtype=np.float32),
                        "ever_success": float(ever_s),
                        "task_type": ttype,
                    }
                    if m == "vit_fcg_jepa_v31" and ever_s:
                        v31_ok = True
                    if m == "vit_fcg_jepa_v31" and not v31_ok:
                        break
                if v31_ok:
                    idx = len(chosen)
                    chosen.append({
                        "task_idx": int(tk["task_idx"]),
                        "task_type": per_m["vit_fcg_jepa_v31"]["task_type"],
                        "ever_success": {m: per_m[m]["ever_success"] for m in demo_methods},
                    })
                    for m in demo_methods:
                        export[f"{env_name}_t{idx}_{m}_frames"] = per_m[m]["frames"]
                        export[f"{env_name}_t{idx}_{m}_attns"] = per_m[m]["attns"]
                        export[f"{env_name}_t{idx}_{m}_succ"] = per_m[m]["succ"]
        finally:
            try: p_par.send(("close", None))
            except Exception: pass
            p_par.close(); pr.join(timeout=10)
            for wm, pol, _ in models_bc.values():
                del wm, pol
            gc.collect(); torch.cuda.empty_cache()
        meta[ds_name] = chosen

    mp_path = VIZ_DIR / "manip_davis_rollouts.npz"
    np.savez_compressed(str(mp_path), **export)
    return mp_path, meta


@torch.no_grad()
def export_t4c_visual_assets(backbone: FrozenDINOv2, viz_gallery: Dict[str, Any]) -> Dict[str, Any]:
    print("\n" + "=" * 88 + "\nT4C: Exporting Paper & YouTube Genuine Real-Model Visual Demo Assets\n" + "=" * 88, flush=True)
    VIZ_DIR.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    ctx = mp.get_context("spawn")

    # 1) Add real DROID-100 frames + v3.1 attention heatmaps to attn_gallery.npz
    droid_mm = _load_droid_mmap()
    droid_imgs = np.stack([np.array(droid_mm[i, droid_mm.shape[1] // 2]) for i in range(6)], 0)
    droid_toks = backbone.encode_images(droid_imgs, batch_size=6, to_cpu=True)
    droid_ckpt = CKPT_V31_DIR / "droid100_v31_fold0.pt"
    if droid_ckpt.exists():
        m_d, _ = load_saved_world_model(droid_ckpt, device="cuda")
        viz_gallery["droid100_rgb"] = droid_imgs
        viz_gallery["droid100_attn_v31"] = _extract_model_attn_256(m_d, droid_toks, device="cuda").reshape(-1, 16, 16)
        del m_d; gc.collect(); torch.cuda.empty_cache()

    attn_path = VIZ_DIR / "attn_gallery.npz"
    np.savez_compressed(str(attn_path), **viz_gallery)

    # 2) Live side-by-side closed-loop PointMaze-DAVIS rollout videos (seed 0, same exact task!)
    with ctx.Pool(1) as pool:
        pm_tasks = pool.map(_build_tasks_spawn_worker, [("pointmaze_medium", "test", 0, 12)])[0]
    cfg = get_frozen_mpc_config("pointmaze_medium")
    pm_demo_methods = ("vit_fcg_jepa_v31", "sigreg", "ac_mtm", "dino_wm")
    pm_models = {
        m: load_saved_world_model(_ckpt_path("pointmaze_medium_davis", m, 0), device="cuda")[0]
        for m in pm_demo_methods
    }
    pm_roll_export: Dict[str, Any] = {}
    chosen_tasks: List[Dict[str, Any]] = []
    p_par, p_ch = ctx.Pipe()
    pr = ctx.Process(target=_t4c_pm_env_worker, args=(p_ch,))
    pr.start(); p_ch.close()
    try:
        for tk in pm_tasks:
            if len(chosen_tasks) >= 2:
                break
            per_m_data: Dict[str, Any] = {}
            v31_ok = False
            for m_name in pm_demo_methods:
                view = UnifiedPlannerModelView(pm_models[m_name])
                p_par.send(("reset_task", tk))
                obs, gimg, xy0, d0 = p_par.recv()
                tok0 = backbone.encode_images(obs[None], batch_size=1, to_cpu=False)
                z_cur = view.encode_plan(tok0)
                z_goal = view.encode_plan(backbone.encode_images(gimg[None], batch_size=1, to_cpu=False))
                dz_cur = torch.zeros_like(z_cur)
                gen = torch.Generator(device=dev); gen.manual_seed(123 + tk["task_idx"])
                prev_mean, plan_buf, bpos = None, None, 0

                frames = [obs.copy()]
                has_attn = m_name != "dino_wm"
                if has_attn:
                    _, _, att0 = pm_models[m_name].encode_tokens(tok0)
                    attns = [att0.float().mean(1).squeeze(0).reshape(16, 16).cpu().numpy()]
                else:
                    attns = [np.full((16, 16), 1.0 / 256.0, dtype=np.float32)]
                xys = [xy0]
                dists = [d0]
                ever_s = False
                for _ in range(42):  # 84 env steps
                    if plan_buf is None or bpos >= cfg.replan_every:
                        plan_buf, prev_mean = plan_cem_batched(
                            view, z_cur, None if view.kind == "dino_wm" else dz_cur, z_goal, cfg, prev_mean, gen
                        )
                        bpos = 0
                    a_np = plan_buf[0, bpos].cpu().numpy()
                    bpos += 1
                    obs_p, obs_c = None, None
                    for _ in range(cfg.action_repeat):
                        obs_p = obs_c
                        p_par.send(("step", a_np))
                        obs_c, xyc, dc, sc = p_par.recv()
                        if sc > 0.5:
                            ever_s = True
                        frames.append(obs_c.copy())
                        xys.append(xyc)
                        dists.append(dc)
                    tok_p = backbone.encode_images((obs_p if obs_p is not None else obs_c)[None], batch_size=1, to_cpu=False)
                    tok_c = backbone.encode_images(obs_c[None], batch_size=1, to_cpu=False)
                    dz_cur = view.encode_plan(tok_c) - view.encode_plan(tok_p)
                    z_cur = view.encode_plan(tok_c)
                    if has_attn:
                        _, _, att_c = pm_models[m_name].encode_tokens(tok_c)
                        am = att_c.float().mean(1).squeeze(0).reshape(16, 16).cpu().numpy()
                    else:
                        am = np.full((16, 16), 1.0 / 256.0, dtype=np.float32)
                    attns.extend([am, am])
                per_m_data[m_name] = {
                    "frames": np.stack(frames, 0),
                    "attns": np.stack(attns[: len(frames)], 0),
                    "xys": np.stack(xys, 0),
                    "dists": np.array(dists, dtype=np.float32),
                    "goal_img": gimg,
                    "ever_success": float(ever_s),
                }
                if m_name == "vit_fcg_jepa_v31" and ever_s:
                    v31_ok = True
                if m_name == "vit_fcg_jepa_v31" and not v31_ok:
                    break
            if v31_ok:
                idx = len(chosen_tasks)
                chosen_tasks.append({
                    "task_idx": int(tk["task_idx"]),
                    "ever_success": {m: per_m_data[m]["ever_success"] for m in pm_demo_methods},
                })
                pm_roll_export[f"t{idx}_goal_xy"] = np.array(tk["goal_xy"], dtype=np.float32)
                pm_roll_export[f"t{idx}_goal_img"] = per_m_data["vit_fcg_jepa_v31"]["goal_img"]
                for mn, md in per_m_data.items():
                    pm_roll_export[f"t{idx}_{mn}_frames"] = md["frames"]
                    pm_roll_export[f"t{idx}_{mn}_attns"] = md["attns"]
                    pm_roll_export[f"t{idx}_{mn}_xys"] = md["xys"]
                    pm_roll_export[f"t{idx}_{mn}_dists"] = md["dists"]
    finally:
        try: p_par.send(("close", None))
        except Exception: pass
        p_par.close(); pr.join(timeout=10)
        for m in pm_models.values():
            del m
        gc.collect(); torch.cuda.empty_cache()

    pm_roll_path = VIZ_DIR / "pm_davis_rollouts.npz"
    np.savez_compressed(str(pm_roll_path), **pm_roll_export)

    # 3) Live side-by-side closed-loop T5B Manipulation rollouts (Cube-Single-DAVIS + Scene-DAVIS)
    manip_roll_path, manip_meta = _record_manip_t5b_rollouts(backbone)

    return {
        "attn_gallery_path": str(attn_path),
        "attn_gallery_mb": round(attn_path.stat().st_size / 1e6, 2),
        "pm_davis_rollouts_path": str(pm_roll_path),
        "pm_davis_rollouts_mb": round(pm_roll_path.stat().st_size / 1e6, 2),
        "pm_demo_tasks": chosen_tasks,
        "manip_davis_rollouts_path": str(manip_roll_path),
        "manip_davis_rollouts_mb": round(manip_roll_path.stat().st_size / 1e6, 2),
        "manip_demo_tasks": manip_meta,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    data = _load_json(OUT_PATH) if not args.force else {}
    data["stage"] = "phase9_t4_gt_attention_and_4regime_ood_transfer"
    data.setdefault("created_utc", datetime.now(timezone.utc).isoformat())

    backbone = FrozenDINOv2(device="cuda", local_files_only=True)
    _ensure_droid_ood_npy(n_clips=30, frames_per_clip=90)

    t4a_res, viz_gallery = run_t4a(backbone)
    data["t4a_gt_mask_attention"] = t4a_res
    _save_json(OUT_PATH, data)

    data["t4b_zero_shot_ood_transfer"] = run_t4b(backbone, data, force=args.force)
    _save_json(OUT_PATH, data)

    data["t4c_viz_assets"] = export_t4c_visual_assets(backbone, viz_gallery)
    data["total_elapsed_sec"] = round(time.perf_counter() - t0, 2)
    _save_json(OUT_PATH, data)
    print(f"\nT4 (T4A + T4B + T4C) COMPLETE in {data['total_elapsed_sec']}s -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
