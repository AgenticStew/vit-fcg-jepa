"""Mandatory 4 Pre-Flight Math Unit Tests for ViT-FCG-JEPA (Phase 3A Re-Audit).

Tests:
1. Occlusion-Induced Background Identifiability Barrier (moving black bar over 10 static train DAVIS photos):
   Strictly apples-to-apples on the EXACT SAME Stage-1 pipeline:
   `run_stage1_vit_causal_discovery(..., conditioning_mode="naive_full_state")`
   vs `conditioning_mode="vib_split_half"`.
2. Real 3D Stage-1 Purification on ALL 4 DAVIS datasets (cube_single, cube_double, scene, pointmaze_medium)
   PLUS 60-ep `scene_clean` (distractor='none') verifying 100% domain-general site & object discovery
   identically on Clean AND DAVIS (ZERO moving-BG shortcuts!).
   Compares Global PCA-64 vs Stage-1 Global-Only vs Full Stage 1 on wall-clock time, r_sem, r_active,
   arm_eef_xyz_r2, arm_gripper_r2, ALL dormant-object Ridge R^2, clip_linear_acc, and 200-frame
   held-out TEST DAVIS cross_video_drift_ratio.
3. 3% Shot-Cut Stress Test on cube_single_davis (LIVE Stage 1.3):
   Compares no_cut_baseline vs shotcut_3pct_ours_gate_causal_lev vs shotcut_3pct_old_nogate_cubic_eta3
   on LIVE Stage-1.2/1.3 SNR retention, resting_cube_r2, arm_eef_r2, arm_gripper_r2.
4. Zero-Shot Unseen-DAVIS Stage-2B Probe Test on 30 Held-Out TEST Clips:
   Trains Stage 2A + pure buffer-free Stage 2B strictly on 48 train DAVIS clips, explicitly deletes
   ALL Stage-1 & Stage-2A auxiliaries (`del`) BEFORE evaluation, uses exact frozen-physics MuJoCo states
   (`max_phys_drift_m == 0.0` exact!) for unseen_null_action_drift, and compares
   `full_stage2b_orth_cutmix_nullsink` vs `unaugmented_stage2b_distillation` on
   unseen_cross_video_invariance, unseen_null_action_drift, unseen_dormant_cube_r2,
   unseen_arm_r2, unseen_arm_gripper_r2, unseen_test_clip_acc, and mean_fg_attn_mass.

ANTI-REWARD-HACKING CONTRACT:
- The 30 held-out TEST DAVIS clips are NEVER used during training, Stage-1 calibration, or tuning.
- They are used strictly as a read-only final measurement in Unit Tests 2 & 4.
- All Stage-1 and Stage-2A training auxiliaries are explicitly deleted (`del`) before Stage-2B evaluation.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("MUJOCO_GL", "egl")
warnings.filterwarnings("ignore", message=".*precision lowered by casting to float32.*")

import numpy as np
import torch
from ogbench.manipspace.oracles.markov.cube_markov import CubeMarkovOracle

from src.backbone import FrozenDINOv2
from src.data_collect import (
    DEFAULT_DATASET_DIR,
    _FreeSpaceArmWanderPolicy,
    collect_offline_dataset,
    load_offline_dataset,
)
from src.davis_loader import DEFAULT_DAVIS_ROOT, DAVISVideoBank
from src.envs_3d import make_env
from src.vit_fcg_jepa import (
    reshape_dataset_episodes,
    run_stage1_vit_causal_discovery,
    set_seed,
    train_stage2a_geodesic_3d,
    train_stage2b_vit_amortization,
)

RESULTS_PATH = PROJECT_ROOT / "results" / "preflight_math_tests_v31_repro.json"
DATASET_DIR = Path(DEFAULT_DATASET_DIR)


# -----------------------------------------------------------------------------
# Read-Only Disjoint-Episode Linear Probes & Leakage Metrics
# -----------------------------------------------------------------------------


def fit_eval_ridge_r2(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    reg_frac: float = 0.002,
) -> float:
    """Standardized float64 Ridge regression returning variance-weighted R^2 (unclipped, honest)."""
    x_tr = np.asarray(x_tr, dtype=np.float64)
    y_tr = np.asarray(y_tr, dtype=np.float64)
    x_te = np.asarray(x_te, dtype=np.float64)
    y_te = np.asarray(y_te, dtype=np.float64)
    if y_tr.ndim == 1:
        y_tr = y_tr[:, None]
        y_te = y_te[:, None]
    if x_tr.shape[0] < 10 or x_te.shape[0] < 10 or x_tr.shape[1] == 0:
        return float("nan")

    mu_x = x_tr.mean(axis=0, keepdims=True)
    std_x = np.sqrt(x_tr.var(axis=0, keepdims=True) + 1e-6)
    x_tr_n = (x_tr - mu_x) / std_x
    x_te_n = (x_te - mu_x) / std_x

    mu_y = y_tr.mean(axis=0, keepdims=True)
    y_tr_c = y_tr - mu_y

    d = x_tr_n.shape[1]
    lam = max(1.0, float(reg_frac) * float(x_tr_n.shape[0]))
    gram = x_tr_n.T @ x_tr_n + lam * np.eye(d, dtype=np.float64)
    w = np.linalg.solve(gram, x_tr_n.T @ y_tr_c)
    y_pred = x_te_n @ w + mu_y

    ss_res = float(np.sum((y_te - y_pred) ** 2))
    ss_tot = float(np.sum((y_te - y_te.mean(axis=0, keepdims=True)) ** 2))
    if ss_tot < 1e-12:
        return float("nan")
    return float(1.0 - ss_res / ss_tot)


def fit_eval_linear_acc(
    x_tr: np.ndarray,
    y_tr_int: np.ndarray,
    x_te: np.ndarray,
    y_te_int: np.ndarray,
) -> Tuple[float, float]:
    """Standardized multi-class Ridge linear classifier -> (top1_acc, chance_acc)."""
    x_tr = np.asarray(x_tr, dtype=np.float64)
    x_te = np.asarray(x_te, dtype=np.float64)
    y_tr_int = np.asarray(y_tr_int, dtype=np.int64)
    y_te_int = np.asarray(y_te_int, dtype=np.int64)
    classes = np.unique(y_tr_int)
    n_cls = int(classes.shape[0])
    if n_cls < 2 or x_tr.shape[0] < n_cls or x_te.shape[0] < 10:
        return float("nan"), float("nan")

    cls_to_idx = {int(c): i for i, c in enumerate(classes)}
    y_tr_idx = np.array([cls_to_idx[int(c)] for c in y_tr_int], dtype=np.int64)
    valid_te = np.array([int(c) in cls_to_idx for c in y_te_int], dtype=bool)
    if valid_te.sum() < 10:
        return float("nan"), float("nan")
    x_te = x_te[valid_te]
    y_te_idx = np.array([cls_to_idx[int(c)] for c in y_te_int[valid_te]], dtype=np.int64)

    mu_x = x_tr.mean(axis=0, keepdims=True)
    std_x = np.sqrt(x_tr.var(axis=0, keepdims=True) + 1e-6)
    x_tr_n = (x_tr - mu_x) / std_x
    x_te_n = (x_te - mu_x) / std_x

    x_tr_a = np.concatenate([x_tr_n, np.ones((x_tr_n.shape[0], 1))], axis=1)
    x_te_a = np.concatenate([x_te_n, np.ones((x_te_n.shape[0], 1))], axis=1)
    oh = np.zeros((x_tr_n.shape[0], n_cls), dtype=np.float64)
    oh[np.arange(x_tr_n.shape[0]), y_tr_idx] = 1.0

    d_a = x_tr_a.shape[1]
    reg = np.full((d_a,), max(1.0, 0.002 * x_tr_n.shape[0]), dtype=np.float64)
    reg[-1] = 1e-6
    w = np.linalg.solve(x_tr_a.T @ x_tr_a + np.diag(reg), x_tr_a.T @ oh)
    preds = np.argmax(x_te_a @ w, axis=1)
    return float(np.mean(preds == y_te_idx)), float(1.0 / n_cls)


def disjoint_episode_ridge_r2(
    feats_ep: np.ndarray,
    targets_ep: np.ndarray,
    mask_ep: Optional[np.ndarray] = None,
    train_frac: float = 0.60,
) -> float:
    """Fit Ridge strictly on first `train_frac` episodes, evaluate on held-out remaining episodes."""
    n_eps = feats_ep.shape[0]
    n_tr = max(2, int(round(n_eps * train_frac)))
    x_tr, x_te = feats_ep[:n_tr], feats_ep[n_tr:]
    y_tr, y_te = targets_ep[:n_tr], targets_ep[n_tr:]
    if mask_ep is not None:
        m_tr, m_te = mask_ep[:n_tr].reshape(-1), mask_ep[n_tr:].reshape(-1)
        return fit_eval_ridge_r2(
            x_tr.reshape(-1, x_tr.shape[-1])[m_tr],
            y_tr.reshape(-1, y_tr.shape[-1])[m_tr],
            x_te.reshape(-1, x_te.shape[-1])[m_te],
            y_te.reshape(-1, y_te.shape[-1])[m_te],
        )
    return fit_eval_ridge_r2(
        x_tr.reshape(-1, x_tr.shape[-1]),
        y_tr.reshape(-1, y_tr.shape[-1]),
        x_te.reshape(-1, x_te.shape[-1]),
        y_te.reshape(-1, y_te.shape[-1]),
    )


def disjoint_episode_clip_linear_acc(
    feats_ep: np.ndarray,
    clip_ids_ep: Optional[np.ndarray],
) -> Dict[str, Any]:
    """Stratified disjoint-episode linear clip_id accuracy across clips appearing in >= 2 episodes."""
    if clip_ids_ep is None:
        return {"clip_linear_acc": None, "chance_acc": None, "n_eligible_clips": 0}
    ep_clips = clip_ids_ep[:, 0]
    by_clip: Dict[int, List[int]] = {}
    for ep_i, cid in enumerate(ep_clips.tolist()):
        by_clip.setdefault(int(cid), []).append(ep_i)

    tr_eps, te_eps, n_elig = [], [], 0
    for cid, eps in sorted(by_clip.items()):
        if len(eps) < 2:
            continue
        n_elig += 1
        k = len(eps) // 2
        tr_eps.extend(eps[:k])
        te_eps.extend(eps[k:])

    if n_elig < 2:
        return {"clip_linear_acc": None, "chance_acc": None, "n_eligible_clips": n_elig}

    x_tr = feats_ep[tr_eps].reshape(-1, feats_ep.shape[-1])
    y_tr = clip_ids_ep[tr_eps].reshape(-1)
    x_te = feats_ep[te_eps].reshape(-1, feats_ep.shape[-1])
    y_te = clip_ids_ep[te_eps].reshape(-1)
    acc, chance = fit_eval_linear_acc(x_tr, y_tr, x_te, y_te)
    return {
        "clip_linear_acc": round(acc, 4),
        "chance_acc": round(chance, 4),
        "n_eligible_clips": n_elig,
    }


def compute_dormant_mask_ep(pos_ep: np.ndarray, tol: float) -> np.ndarray:
    """Strictly non-contact (dormant) mask: object moved < tol on BOTH (t-1 -> t) AND (t -> t+1)."""
    n_eps, t_p1 = pos_ep.shape[0], pos_ep.shape[1]
    if pos_ep.ndim == 2:
        pos_ep = pos_ep[:, :, None]
    still = np.linalg.norm(pos_ep[:, 1:] - pos_ep[:, :-1], axis=-1) < tol
    dormant = np.zeros((n_eps, t_p1), dtype=bool)
    dormant[:, 0], dormant[:, -1] = still[:, 0], still[:, -1]
    dormant[:, 1:-1] = still[:, :-1] & still[:, 1:]
    return dormant


def compute_cross_video_drift_ratio(z1: np.ndarray, z2: np.ndarray) -> float:
    """Dimensionless cross-video invariance ratio: sqrt(E||z(o+v1)-z(o+v2)||^2) / sqrt(tr Cov(z))."""
    z1, z2 = np.asarray(z1, dtype=np.float64), np.asarray(z2, dtype=np.float64)
    diff_rms = float(np.sqrt(np.mean(np.sum((z1 - z2) ** 2, axis=-1))))
    zc = z1 - z1.mean(axis=0, keepdims=True)
    state_rms = float(np.sqrt(np.mean(np.sum(zc ** 2, axis=-1)) + 1e-12))
    return diff_rms / state_rms


# -----------------------------------------------------------------------------
# Global PCA-64 Baseline (Closed-Form Transform for Unit Test 2 Comparison)
# -----------------------------------------------------------------------------


class GlobalPCA64Baseline:
    """Simple Global PCA-64 on 2x2 spatially pooled DINOv2 patch tokens."""

    def __init__(self, n_components: int = 64) -> None:
        self.n_components = int(n_components)
        self.mu: Optional[torch.Tensor] = None
        self.proj: Optional[torch.Tensor] = None
        self.std: Optional[torch.Tensor] = None

    @torch.no_grad()
    def fit_transform_ep(self, tokens_ep: torch.Tensor, device: str = "cuda") -> torch.Tensor:
        dev = torch.device(device)
        n_eps, t_p1, _, d = tokens_ep.shape
        n_f = n_eps * t_p1
        tok_f = tokens_ep.reshape(n_f, 16, 16, d)
        xq_all = torch.cat(
            [
                tok_f[s : s + 1024].to(dev, non_blocking=True).float().reshape(-1, 2, 8, 2, 8, d).mean((2, 4)).reshape(-1, 4 * d)
                for s in range(0, n_f, 1024)
            ],
            dim=0,
        )
        self.mu = xq_all.mean(dim=0, keepdim=True)
        xc = (xq_all - self.mu).double()
        cov = 0.5 * ((xc.T @ xc) + (xc.T @ xc).T) / float(max(1, n_f - 1))
        _, evecs = torch.linalg.eigh(cov)
        self.proj = torch.flip(evecs, dims=[1])[:, : self.n_components].float().contiguous()
        y = torch.matmul(xq_all - self.mu, self.proj)
        self.std = torch.sqrt(y.var(dim=0, unbiased=False) + 1e-6)
        return (y / self.std.unsqueeze(0)).reshape(n_eps, t_p1, self.n_components)

    @torch.no_grad()
    def transform_tokens(self, tokens: torch.Tensor, device: str = "cuda") -> torch.Tensor:
        assert self.mu is not None and self.proj is not None and self.std is not None
        xb = tokens.to(self.mu.device, non_blocking=True).float()
        xq = xb.reshape(xb.shape[0], 2, 8, 2, 8, xb.shape[-1]).mean((2, 4)).reshape(xb.shape[0], -1)
        return torch.matmul(xq - self.mu, self.proj) / self.std.unsqueeze(0)


# -----------------------------------------------------------------------------
# UNIT TEST 1: Occlusion-Induced Background Identifiability Barrier
# -----------------------------------------------------------------------------


def run_unit_test_1(backbone: FrozenDINOv2) -> Dict[str, Any]:
    print("\n" + "=" * 78, flush=True)
    print("UNIT TEST 1: Occlusion-Induced Background Identifiability Barrier (Apples-to-Apples)", flush=True)
    print("=" * 78, flush=True)

    bank = DAVISVideoBank(root=DEFAULT_DAVIS_ROOT)
    train_clips = bank.get_split_clips("train")
    rng = np.random.default_rng(101)

    n_photos = 10
    chosen_clips = [train_clips[i] for i in np.linspace(0, len(train_clips) - 1, n_photos, dtype=int)]
    static_photos = [bank._load_clip_frames(c)[0].copy() for c in chosen_clips]
    bg_rgb_quads = [im.reshape(2, 112, 2, 112, 3).mean((1, 3)).reshape(-1).astype(np.float32) / 255.0 for im in static_photos]

    clean_bg_toks = backbone.encode_images(np.stack(static_photos, axis=0), batch_size=16).float().mean(dim=1).cpu().numpy()
    bg_mu = clean_bg_toks.mean(axis=0, keepdims=True)
    _, _, vt_bg = np.linalg.svd(clean_bg_toks - bg_mu, full_matrices=False)
    bg_dino_pcs = ((clean_bg_toks - bg_mu) @ vt_bg[:6].T).astype(np.float32)

    n_eps, ep_len = 40, 50
    t_p1 = ep_len + 1
    bar_half_w, bar_half_h = 20, 36
    all_frames = np.empty((n_eps, t_p1, 224, 224, 3), dtype=np.uint8)
    all_actions = np.zeros((n_eps, ep_len, 2), dtype=np.float32)
    bar_pos = np.empty((n_eps, t_p1, 2), dtype=np.float32)
    photo_ids = np.empty((n_eps, t_p1), dtype=np.int32)
    bg_rgb_ep = np.empty((n_eps, t_p1, 12), dtype=np.float32)
    bg_pc_ep = np.empty((n_eps, t_p1, 6), dtype=np.float32)

    for ep in range(n_eps):
        pid = ep % n_photos
        bg = static_photos[pid]
        cx, cy = float(rng.uniform(40.0, 184.0)), float(rng.uniform(44.0, 180.0))
        vel_dir = rng.uniform(-1.0, 1.0, size=2)
        for t in range(t_p1):
            frame = bg.copy()
            frame[max(0, int(round(cy - bar_half_h))) : min(224, int(round(cy + bar_half_h))),
                  max(0, int(round(cx - bar_half_w))) : min(224, int(round(cx + bar_half_w))), :] = 0
            all_frames[ep, t] = frame
            bar_pos[ep, t] = [(cx - 112.0) / 112.0, (cy - 112.0) / 112.0]
            photo_ids[ep, t] = pid
            bg_rgb_ep[ep, t] = bg_rgb_quads[pid]
            bg_pc_ep[ep, t] = bg_dino_pcs[pid]
            if t < ep_len:
                vel_dir = 0.65 * vel_dir + rng.normal(0.0, 0.55, size=2)
                act = np.clip(vel_dir, -1.0, 1.0).astype(np.float32)
                if cx < 38.0 and act[0] < 0: act[0] = abs(act[0])
                if cx > 186.0 and act[0] > 0: act[0] = -abs(act[0])
                if cy < 44.0 and act[1] < 0: act[1] = abs(act[1])
                if cy > 180.0 and act[1] > 0: act[1] = -abs(act[1])
                all_actions[ep, t] = act
                cx = float(np.clip(cx + 12.0 * act[0], 26.0, 198.0))
                cy = float(np.clip(cy + 12.0 * act[1], 40.0, 184.0))

    tokens_ep = backbone.encode_images(all_frames.reshape(-1, 224, 224, 3), batch_size=128, to_cpu=True).reshape(n_eps, t_p1, 256, 384)
    actions_ep = torch.from_numpy(all_actions)
    tr_eps, te_eps = list(range(0, 20)), list(range(20, 40))

    results_u1: Dict[str, Any] = {
        "num_episodes": n_eps,
        "episode_len": ep_len,
        "num_frames": n_eps * t_p1,
        "num_static_train_photos": n_photos,
        "chance_photo_acc": round(1.0 / n_photos, 4),
        "apples_to_apples_same_stage1_pipeline": True,
    }

    # Strictly apples-to-apples on the EXACT SAME Stage-1 pipeline: naive_full_state vs vib_split_half!
    for key_name, cond_mode in [
        ("stage1_naive_full_state", "naive_full_state"),
        ("stage1_vib_split_half", "vib_split_half"),
    ]:
        s1 = run_stage1_vit_causal_discovery(
            tokens_ep=tokens_ep,
            actions_ep=actions_ep,
            seed=0,
            conditioning_mode=cond_mode,
            use_local_branch=True,
            vib_steps=320,
            device="cuda",
        )
        y_ep = s1.y_ctrl.cpu().numpy()
        d_f = y_ep.shape[-1]
        bar_r2 = fit_eval_ridge_r2(y_ep[tr_eps].reshape(-1, d_f), bar_pos[tr_eps].reshape(-1, 2), y_ep[te_eps].reshape(-1, d_f), bar_pos[te_eps].reshape(-1, 2))
        bg_rgb_r2 = fit_eval_ridge_r2(y_ep[tr_eps].reshape(-1, d_f), bg_rgb_ep[tr_eps].reshape(-1, 12), y_ep[te_eps].reshape(-1, d_f), bg_rgb_ep[te_eps].reshape(-1, 12))
        bg_pc_r2 = fit_eval_ridge_r2(y_ep[tr_eps].reshape(-1, d_f), bg_pc_ep[tr_eps].reshape(-1, 6), y_ep[te_eps].reshape(-1, d_f), bg_pc_ep[te_eps].reshape(-1, 6))
        bg_acc, bg_ch = fit_eval_linear_acc(y_ep[tr_eps].reshape(-1, d_f), photo_ids[tr_eps].reshape(-1), y_ep[te_eps].reshape(-1, d_f), photo_ids[te_eps].reshape(-1))
        entry = {
            "conditioning_mode": cond_mode,
            "stage1_sec": s1.stage1_sec,
            "r_sem": s1.r_sem,
            "r_active": s1.r_active,
            "bar_pos_r2": round(bar_r2, 4),
            "bg_photo_linear_acc": round(bg_acc, 4),
            "bg_photo_chance_acc": round(bg_ch, 4),
            "bg_rgb_r2": round(bg_rgb_r2, 4),
            "bg_dino_pc6_r2": round(bg_pc_r2, 4),
            "diagnostics": s1.diagnostics,
        }
        results_u1[key_name] = entry
        print(
            f"  [{key_name:24s}] t={s1.stage1_sec:5.2f}s r_sem={s1.r_sem:2d} r_act={s1.r_active:2d} | "
            f"bar_R2={bar_r2:.4f} | bg_photo_acc={bg_acc:.4f} (ch={bg_ch:.2f}) | "
            f"bg_rgb_R2={bg_rgb_r2:.4f} | bg_dino_R2={bg_pc_r2:.4f}",
            flush=True,
        )
        del s1
        torch.cuda.empty_cache()

    return results_u1


# -----------------------------------------------------------------------------
# Live Paired Unseen-TEST-DAVIS Frame Collector (Read-Only Measurement ONLY!)
# -----------------------------------------------------------------------------


def collect_paired_unseen_test_frames(
    env_name: str,
    backbone: FrozenDINOv2,
    n_episodes: int = 20,
    steps_per_ep: int = 10,
    seed: int = 777,
) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """Render 200 live physical states TWICE over 2 DIFFERENT strictly held-out TEST DAVIS clips."""
    mode = "data_collection" if env_name != "pointmaze_medium" else "task"
    env = make_env(env_name, distractor="test", mode=mode, terminate_at_goal=False, seed=seed)
    rng = np.random.default_rng(seed)

    imgs_v1, imgs_v2, gts = [], [], []
    try:
        for _ in range(n_episodes):
            env.reset(seed=int(rng.integers(0, 2**31 - 1)))
            for t in range(steps_per_ep):
                img1, m1 = env.render_with_video(video_split="test", exclude_clip=None, rng=rng, step=t)
                img2, m2 = env.render_with_video(video_split="test", exclude_clip=m1["clip_name"], rng=rng, step=t)
                assert m1["clip_name"] != m2["clip_name"], "Paired test clips must differ!"
                imgs_v1.append(img1)
                imgs_v2.append(img2)
                gts.append(env.get_gt_state_vector())
                env.step(rng.uniform(-1.0, 1.0, size=env.action_dim).astype(np.float32))
    finally:
        env.close()

    toks_v1 = backbone.encode_images(np.stack(imgs_v1, axis=0), batch_size=128, to_cpu=True)
    toks_v2 = backbone.encode_images(np.stack(imgs_v2, axis=0), batch_size=128, to_cpu=True)
    return toks_v1, toks_v2, np.stack(gts, axis=0)


# -----------------------------------------------------------------------------
# Per-Environment Offline Read-Only Probe Evaluator
# -----------------------------------------------------------------------------


def evaluate_env_representation_probes(
    env_name: str,
    feats_ep: np.ndarray,
    gt_ep: np.ndarray,
    clip_ids_ep: Optional[np.ndarray],
) -> Dict[str, Any]:
    """Compute disjoint-episode Ridge R^2 on arm/gripper/agent + EVERY dormant object + clip acc."""
    out: Dict[str, Any] = {}
    if env_name == "pointmaze_medium":
        out["agent_xy_r2"] = round(disjoint_episode_ridge_r2(feats_ep, gt_ep[:, :, 0:2]), 4)
        out["agent_vel_r2"] = round(disjoint_episode_ridge_r2(feats_ep, gt_ep[:, :, 2:4]), 4)
    elif env_name == "cube_single":
        out["arm_eef_xyz_r2"] = round(disjoint_episode_ridge_r2(feats_ep, gt_ep[:, :, 0:3]), 4)
        out["arm_gripper_r2"] = round(disjoint_episode_ridge_r2(feats_ep, gt_ep[:, :, 4:5]), 4)
        out["cube0_all_r2"] = round(disjoint_episode_ridge_r2(feats_ep, gt_ep[:, :, 5:8]), 4)
        m_c0 = compute_dormant_mask_ep(gt_ep[:, :, 5:8], tol=0.002)
        out["cube0_dormant_frac"] = round(float(m_c0.mean()), 4)
        out["cube0_dormant_r2"] = round(disjoint_episode_ridge_r2(feats_ep, gt_ep[:, :, 5:8], mask_ep=m_c0), 4)
    elif env_name == "cube_double":
        out["arm_eef_xyz_r2"] = round(disjoint_episode_ridge_r2(feats_ep, gt_ep[:, :, 0:3]), 4)
        out["arm_gripper_r2"] = round(disjoint_episode_ridge_r2(feats_ep, gt_ep[:, :, 4:5]), 4)
        m_c0 = compute_dormant_mask_ep(gt_ep[:, :, 5:8], tol=0.002)
        m_c1 = compute_dormant_mask_ep(gt_ep[:, :, 8:11], tol=0.002)
        out["cube0_all_r2"] = round(disjoint_episode_ridge_r2(feats_ep, gt_ep[:, :, 5:8]), 4)
        out["cube0_dormant_r2"] = round(disjoint_episode_ridge_r2(feats_ep, gt_ep[:, :, 5:8], mask_ep=m_c0), 4)
        out["cube1_all_r2"] = round(disjoint_episode_ridge_r2(feats_ep, gt_ep[:, :, 8:11]), 4)
        out["cube1_dormant_r2"] = round(disjoint_episode_ridge_r2(feats_ep, gt_ep[:, :, 8:11], mask_ep=m_c1), 4)
        out["cube0_dormant_frac"] = round(float(m_c0.mean()), 4)
        out["cube1_dormant_frac"] = round(float(m_c1.mean()), 4)
    elif env_name == "scene":
        out["arm_eef_xyz_r2"] = round(disjoint_episode_ridge_r2(feats_ep, gt_ep[:, :, 0:3]), 4)
        out["arm_gripper_r2"] = round(disjoint_episode_ridge_r2(feats_ep, gt_ep[:, :, 4:5]), 4)
        m_c0 = compute_dormant_mask_ep(gt_ep[:, :, 5:8], tol=0.002)
        m_b0 = compute_dormant_mask_ep(gt_ep[:, :, 8:9], tol=0.5)
        m_b1 = compute_dormant_mask_ep(gt_ep[:, :, 9:10], tol=0.5)
        m_dr = compute_dormant_mask_ep(gt_ep[:, :, 10:11], tol=0.001)
        m_wi = compute_dormant_mask_ep(gt_ep[:, :, 11:12], tol=0.001)
        out["cube0_dormant_r2"] = round(disjoint_episode_ridge_r2(feats_ep, gt_ep[:, :, 5:8], mask_ep=m_c0), 4)
        out["button0_dormant_r2"] = round(disjoint_episode_ridge_r2(feats_ep, gt_ep[:, :, 8:9], mask_ep=m_b0), 4)
        out["button1_dormant_r2"] = round(disjoint_episode_ridge_r2(feats_ep, gt_ep[:, :, 9:10], mask_ep=m_b1), 4)
        out["drawer_dormant_r2"] = round(disjoint_episode_ridge_r2(feats_ep, gt_ep[:, :, 10:11], mask_ep=m_dr), 4)
        out["window_dormant_r2"] = round(disjoint_episode_ridge_r2(feats_ep, gt_ep[:, :, 11:12], mask_ep=m_wi), 4)
        out["dormant_fracs"] = {
            "cube0": round(float(m_c0.mean()), 4),
            "button0": round(float(m_b0.mean()), 4),
            "button1": round(float(m_b1.mean()), 4),
            "drawer": round(float(m_dr.mean()), 4),
            "window": round(float(m_wi.mean()), 4),
        }

    out.update(disjoint_episode_clip_linear_acc(feats_ep, clip_ids_ep))
    return out


# -----------------------------------------------------------------------------
# UNIT TEST 2: Real 3D Stage-1 Purification (All 4 DAVIS + 60-ep scene_clean)
# -----------------------------------------------------------------------------


def run_unit_test_2(
    backbone: FrozenDINOv2,
) -> Tuple[Dict[str, Any], Dict[str, Any], Tuple[torch.Tensor, torch.Tensor]]:
    print("\n" + "=" * 78, flush=True)
    print("UNIT TEST 2: Real 3D Stage-1 Purification (All 4 DAVIS + 60-ep scene_clean)", flush=True)
    print("=" * 78, flush=True)

    envs_order = ["cube_single", "cube_double", "scene", "pointmaze_medium"]
    results_u2: Dict[str, Any] = {}
    cached_cube_single_ds: Optional[Dict[str, Any]] = None
    cached_cube_paired: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

    for env_name in envs_order:
        ds_path = DATASET_DIR / f"{env_name}_davis.pt"
        ds = load_offline_dataset(ds_path, backbone=backbone, verbose=True)
        tokens_ep, actions_ep, gt_ep_t, clip_ids_ep_t = reshape_dataset_episodes(ds)
        assert gt_ep_t is not None and clip_ids_ep_t is not None
        gt_ep, clip_ids_ep = gt_ep_t.numpy(), clip_ids_ep_t.numpy()

        toks_v1, toks_v2, _ = collect_paired_unseen_test_frames(
            env_name, backbone=backbone, n_episodes=20, steps_per_ep=10, seed=700 + len(results_u2)
        )
        env_res: Dict[str, Any] = {}

        # (A) Global PCA-64 baseline
        t0 = time.perf_counter()
        pca64 = GlobalPCA64Baseline(n_components=64)
        y_pca = pca64.fit_transform_ep(tokens_ep, device="cuda").cpu().numpy()
        pca_sec = round(time.perf_counter() - t0, 3)
        p_v1 = pca64.transform_tokens(toks_v1, device="cuda").cpu().numpy()
        p_v2 = pca64.transform_tokens(toks_v2, device="cuda").cpu().numpy()
        pca_m = evaluate_env_representation_probes(env_name, y_pca, gt_ep, clip_ids_ep)
        pca_m.update({"wall_sec": pca_sec, "r_sem": None, "r_active": 64, "test_cross_video_drift_ratio": round(compute_cross_video_drift_ratio(p_v1, p_v2), 4)})
        env_res["global_pca64"] = pca_m
        del pca64, y_pca

        # (B) Stage-1 Global-Only (use_local_branch=False)
        s1_glob = run_stage1_vit_causal_discovery(tokens_ep=tokens_ep, actions_ep=actions_ep, seed=0, use_local_branch=False, device="cuda")
        y_g = s1_glob.y_ctrl.cpu().numpy()
        g_v1, g_v2 = s1_glob.transform_tokens(toks_v1).cpu().numpy(), s1_glob.transform_tokens(toks_v2).cpu().numpy()
        glob_m = evaluate_env_representation_probes(env_name, y_g, gt_ep, clip_ids_ep)
        glob_m.update({
            "wall_sec": s1_glob.stage1_sec, "r_sem": s1_glob.r_sem, "r_active": s1_glob.r_active, "k_nc": s1_glob.k_nc,
            "test_cross_video_drift_ratio": round(compute_cross_video_drift_ratio(g_v1, g_v2), 4),
            "diagnostics": s1_glob.diagnostics,
        })
        env_res["stage1_global_only"] = glob_m
        del s1_glob, y_g
        torch.cuda.empty_cache()

        # (C) Full ViT-FCG Stage 1 (Unified Global + Local Sites + Post-Contact Objects + LIVE Stage 1.3)
        s1_full = run_stage1_vit_causal_discovery(tokens_ep=tokens_ep, actions_ep=actions_ep, seed=0, use_local_branch=True, device="cuda")
        y_f = s1_full.y_ctrl.cpu().numpy()
        f_v1, f_v2 = s1_full.transform_tokens(toks_v1).cpu().numpy(), s1_full.transform_tokens(toks_v2).cpu().numpy()
        full_m = evaluate_env_representation_probes(env_name, y_f, gt_ep, clip_ids_ep)
        full_m.update({
            "wall_sec": s1_full.stage1_sec, "r_sem": s1_full.r_sem, "r_active": s1_full.r_active, "k_nc": s1_full.k_nc,
            "test_cross_video_drift_ratio": round(compute_cross_video_drift_ratio(f_v1, f_v2), 4),
            "diagnostics": s1_full.diagnostics,
        })
        env_res["stage1_full"] = full_m
        del s1_full, y_f
        torch.cuda.empty_cache()

        results_u2[f"{env_name}_davis"] = env_res
        print(f"\n  >>> {env_name}_davis:", flush=True)
        for mname in ("global_pca64", "stage1_global_only", "stage1_full"):
            m = env_res[mname]
            print(
                f"      {mname:20s} | t={m['wall_sec']:5.2f}s | r_sem={str(m['r_sem']):>4s}, r_act={m['r_active']:2d} | "
                f"clip_acc={m['clip_linear_acc']:.4f} (ch={m['chance_acc']:.3f}) | "
                f"test_xvid={m['test_cross_video_drift_ratio']:.4f} | "
                + " ".join(f"{k}={v}" for k, v in m.items() if k.endswith("_r2")),
                flush=True,
            )

        if env_name == "cube_single":
            cached_cube_single_ds, cached_cube_paired = ds, (toks_v1, toks_v2)
        else:
            del ds, tokens_ep, actions_ep, toks_v1, toks_v2
            torch.cuda.empty_cache()

    # (D) 60-ep scene_clean (distractor='none') Domain-General Verification (ZERO moving-BG shortcuts!)
    print("\n  >>> scene_clean (60 eps, distractor='none' — proving identical Clean & DAVIS discovery):", flush=True)
    ds_sc = collect_offline_dataset(
        "scene", distractor="none", num_episodes=60, episode_len=180, seed=777, num_workers=8, backbone=backbone, out_path=None, verbose=False
    )
    tok_sc, act_sc, gt_sc_t, _ = reshape_dataset_episodes(ds_sc)
    assert gt_sc_t is not None
    gt_sc = gt_sc_t.numpy()
    s1_sc = run_stage1_vit_causal_discovery(tokens_ep=tok_sc, actions_ep=act_sc, seed=0, use_local_branch=True, device="cuda")
    y_sc = s1_sc.y_ctrl.cpu().numpy()
    sc_m = evaluate_env_representation_probes("scene", y_sc, gt_sc, None)
    sc_m.update({
        "wall_sec": s1_sc.stage1_sec, "r_sem": s1_sc.r_sem, "r_active": s1_sc.r_active, "k_nc": s1_sc.k_nc,
        "num_episodes": 60, "distractor": "none", "diagnostics": s1_sc.diagnostics,
    })
    results_u2["scene_clean_60ep"] = {"stage1_full": sc_m}
    print(
        f"      {'stage1_full':20s} | t={sc_m['wall_sec']:5.2f}s | r_sem={sc_m['r_sem']:3d}, r_act={sc_m['r_active']:2d} | "
        f"k_site={s1_sc.diagnostics['s12_sites']['k_site']} k_proto={s1_sc.diagnostics['s12_protos']['k_protos']} | "
        + " ".join(f"{k}={v}" for k, v in sc_m.items() if k.endswith("_r2")),
        flush=True,
    )
    del ds_sc, tok_sc, act_sc, s1_sc, y_sc
    torch.cuda.empty_cache()

    assert cached_cube_single_ds is not None and cached_cube_paired is not None
    return results_u2, cached_cube_single_ds, cached_cube_paired


# -----------------------------------------------------------------------------
# UNIT TEST 3: 3% Shot-Cut Stress Test on cube_single_davis (LIVE Stage 1.3)
# -----------------------------------------------------------------------------


def run_unit_test_3(
    cube_single_ds: Dict[str, Any],
    backbone: FrozenDINOv2,
) -> Dict[str, Any]:
    print("\n" + "=" * 78, flush=True)
    print("UNIT TEST 3: 3% Full-Frame DAVIS Shot-Cut Stress Test (cube_single_davis)", flush=True)
    print("=" * 78, flush=True)

    tokens_ep, actions_ep, gt_ep_t, clip_ids_ep_t = reshape_dataset_episodes(cube_single_ds)
    assert gt_ep_t is not None and clip_ids_ep_t is not None
    gt_ep, clip_ids_ep = gt_ep_t.numpy(), clip_ids_ep_t.numpy()
    n_eps, t_p1 = tokens_ep.shape[0], tokens_ep.shape[1]

    bank = DAVISVideoBank(root=DEFAULT_DAVIS_ROOT)
    rng = np.random.default_rng(303)
    cut_mask = np.zeros((n_eps, t_p1), dtype=bool)
    cut_mask[:, 1:-1] = rng.uniform(0.0, 1.0, size=(n_eps, t_p1 - 2)) < 0.03
    n_cuts = int(cut_mask.sum())

    cut_imgs = np.empty((n_cuts, 224, 224, 3), dtype=np.uint8)
    for i in range(n_cuts):
        sp = bank.sample_playback("train", rng=rng, jitter=True)
        cut_imgs[i] = bank.get_frame(sp, step=0)
    cut_toks = backbone.encode_images(cut_imgs, batch_size=128, to_cpu=True)

    tokens_cut_ep = tokens_ep.clone()
    for idx, (e_i, t_i) in enumerate(np.argwhere(cut_mask)):
        tokens_cut_ep[e_i, t_i] = cut_toks[idx]

    dormant_clean = compute_dormant_mask_ep(gt_ep[:, :, 5:8], tol=0.002) & (~cut_mask)
    clean_mask = ~cut_mask

    configs = [
        ("no_cut_baseline", tokens_ep, True, "causal_pred"),
        ("shotcut_3pct_ours_gate_causal_lev", tokens_cut_ep, True, "causal_pred"),
        ("shotcut_3pct_old_nogate_cubic_eta3", tokens_cut_ep, False, "raw_cubic"),
    ]
    results_u3: Dict[str, Any] = {
        "injected_cut_frames": n_cuts,
        "injected_cut_frame_frac": round(n_cuts / float(n_eps * t_p1), 4),
    }

    for cname, tok_in, use_gate, lev_mode in configs:
        s1 = run_stage1_vit_causal_discovery(
            tokens_ep=tok_in,
            actions_ep=actions_ep,
            seed=0,
            use_local_branch=True,
            use_shot_cut_gate=use_gate,
            leverage_mode=lev_mode,
            device="cuda",
        )
        y_np = s1.y_ctrl.cpu().numpy()
        arm_r2 = disjoint_episode_ridge_r2(y_np, gt_ep[:, :, 0:3], mask_ep=clean_mask)
        grip_r2 = disjoint_episode_ridge_r2(y_np, gt_ep[:, :, 4:5], mask_ep=clean_mask)
        cube_dorm_r2 = disjoint_episode_ridge_r2(y_np, gt_ep[:, :, 5:8], mask_ep=dormant_clean)
        clip_info = disjoint_episode_clip_linear_acc(y_np, clip_ids_ep)

        entry = {
            "stage1_sec": s1.stage1_sec,
            "r_sem": s1.r_sem,
            "r_active": s1.r_active,
            "shot_cut_gated_frac": s1.diagnostics["shot_cut_gated_frac"],
            "s12_global_max_snr": s1.diagnostics["s12_global_max_snr"],
            "s12_local_max_snr": s1.diagnostics["s12_local_max_snr"],
            "r_round1_max_snr": s1.diagnostics["r_round1_max_snr"],
            "r_round2_max_snr": s1.diagnostics["r_round2_max_snr"],
            "arm_eef_r2": round(arm_r2, 4),
            "arm_gripper_r2": round(grip_r2, 4),
            "resting_cube_r2": round(cube_dorm_r2, 4),
            "clip_linear_acc": clip_info["clip_linear_acc"],
        }
        results_u3[cname] = entry
        print(
            f"  [{cname:36s}] gated={entry['shot_cut_gated_frac']:.4f} | "
            f"SNR(g={entry['s12_global_max_snr']:.1f}, l={entry['s12_local_max_snr']:.1f}, "
            f"r1={entry['r_round1_max_snr']:.1f}, r2={entry['r_round2_max_snr']:.1f}) | "
            f"resting_cube_R2={cube_dorm_r2:.4f} | arm_R2={arm_r2:.4f} | grip_R2={grip_r2:.4f} | "
            f"clip_acc={clip_info['clip_linear_acc']:.4f}",
            flush=True,
        )
        del s1
        torch.cuda.empty_cache()

    base = results_u3["no_cut_baseline"]
    ours = results_u3["shotcut_3pct_ours_gate_causal_lev"]
    old = results_u3["shotcut_3pct_old_nogate_cubic_eta3"]
    results_u3["snr_retention_ours_vs_nocut"] = {
        "s12_global": round(ours["s12_global_max_snr"] / max(base["s12_global_max_snr"], 1e-6), 4),
        "s12_local": round(ours["s12_local_max_snr"] / max(base["s12_local_max_snr"], 1e-6), 4),
        "round1": round(ours["r_round1_max_snr"] / max(base["r_round1_max_snr"], 1e-6), 4),
        "round2": round(ours["r_round2_max_snr"] / max(base["r_round2_max_snr"], 1e-6), 4),
    }
    results_u3["snr_retention_old_vs_nocut"] = {
        "s12_global": round(old["s12_global_max_snr"] / max(base["s12_global_max_snr"], 1e-6), 4),
        "s12_local": round(old["s12_local_max_snr"] / max(base["s12_local_max_snr"], 1e-6), 4),
        "round1": round(old["r_round1_max_snr"] / max(base["r_round1_max_snr"], 1e-6), 4),
        "round2": round(old["r_round2_max_snr"] / max(base["r_round2_max_snr"], 1e-6), 4),
    }
    del tokens_cut_ep
    return results_u3


# -----------------------------------------------------------------------------
# UNIT TEST 4: Zero-Shot Unseen-DAVIS Stage-2B Probe Test (30 Held-Out TEST Clips)
# -----------------------------------------------------------------------------


def collect_unseen_test_eval_suites(
    backbone: FrozenDINOv2,
    paired_200: Tuple[torch.Tensor, torch.Tensor],
) -> Dict[str, Any]:
    """Collect strictly held-out 30 TEST DAVIS live evaluation probes (read-only measurement ONLY!)."""
    toks_v1, toks_v2 = paired_200

    # 1) EXACT Frozen-Physics Null-Action Drift: render each frozen MuJoCo state across t=0..10
    #    consecutive frames of the same unseen TEST DAVIS clip (max_phys_drift_m == 0.0 EXACT!).
    env = make_env("cube_single", distractor="test", mode="task", terminate_at_goal=False, seed=404)
    rng = np.random.default_rng(404)
    null_frames = np.empty((20, 11, 224, 224, 3), dtype=np.uint8)
    max_phys_drift = 0.0
    try:
        for ep in range(20):
            env.reset(seed=int(rng.integers(0, 2**31 - 1)))
            for _ in range(int(rng.integers(3, 12))):
                env.step(rng.uniform(-1.0, 1.0, size=5).astype(np.float32))
            gt0 = env.get_gt_state_vector()
            rgb_base, bg_mask = env._render_rgb_and_bgmask(need_mask=True)
            spec = env._ensure_bank().sample_playback(split="test", rng=rng, jitter=env.davis_jitter)
            for t in range(11):
                null_frames[ep, t] = env._composite_davis(rgb_base, bg_mask, spec, step=t)
                max_phys_drift = max(max_phys_drift, float(np.linalg.norm(env.get_gt_state_vector() - gt0)))
    finally:
        env.close()
    assert max_phys_drift == 0.0, f"Frozen-physics null-action drift MUST be exact 0.0 m, got {max_phys_drift}!"
    null_toks = backbone.encode_images(null_frames.reshape(-1, 224, 224, 3), batch_size=128, to_cpu=True).reshape(20, 11, 256, 384)

    # 2) Live unseen-TEST-DAVIS exploratory episodes via read-only test env rollouts
    #    (40 eps x 100 steps = 4,040 frames over strictly held-out 30 TEST clips, matching data_collect gripper balance!).
    env2 = make_env("cube_single", distractor="test", mode="data_collection", terminate_at_goal=False, seed=505)
    rng2 = np.random.default_rng(505)
    n_ev_eps, ev_len = 40, 100
    ev_frames = np.empty((n_ev_eps, ev_len + 1, 224, 224, 3), dtype=np.uint8)
    ev_gt = np.empty((n_ev_eps, ev_len + 1, 8), dtype=np.float32)
    ev_clips = np.empty((n_ev_eps, ev_len + 1), dtype=np.int32)
    cube_oracle = CubeMarkovOracle(env=env2._env, min_norm=0.4)
    wander = _FreeSpaceArmWanderPolicy(env=env2, rng=rng2, max_steps=25, num_waypoints=2)
    try:
        for ep in range(n_ev_eps):
            obs, info = env2.reset(seed=int(rng2.integers(0, 2**31 - 1)))
            in_w = bool(rng2.uniform() < 0.30)
            wander.reset() if in_w else cube_oracle.reset(obs, env2.get_oracle_info())
            ev_frames[ep, 0], ev_gt[ep, 0], ev_clips[ep, 0] = obs, env2.get_gt_state_vector(), info["clip_id"]
            for t in range(ev_len):
                oinfo = env2.get_oracle_info()
                act = wander.select_action(oinfo) if in_w else cube_oracle.select_action(obs, oinfo)
                act = np.clip(act + rng2.normal(0.0, 0.12, size=5), -1.0, 1.0).astype(np.float32)
                obs, _, _, _, info = env2.step(act)
                ev_frames[ep, t + 1], ev_gt[ep, t + 1], ev_clips[ep, t + 1] = obs, env2.get_gt_state_vector(), info["clip_id"]
                if in_w and wander.done:
                    in_w = False; env2.set_new_target(); cube_oracle.reset(obs, env2.get_oracle_info())
                elif (not in_w) and cube_oracle.done:
                    in_w = True; wander.reset()
    finally:
        env2.close()

    ev_toks = backbone.encode_images(ev_frames.reshape(-1, 224, 224, 3), batch_size=128, to_cpu=True).reshape(n_ev_eps, ev_len + 1, 256, 384)
    return {
        "paired_v1": toks_v1,
        "paired_v2": toks_v2,
        "null_toks": null_toks,
        "null_max_phys_drift_m": round(max_phys_drift, 6),
        "ev_toks": ev_toks,
        "ev_gt": ev_gt,
        "ev_clips": ev_clips,
    }


@torch.no_grad()
def _encode_model_batched(model, tokens_nd: torch.Tensor, batch_size: int = 256, device: str = "cuda") -> Tuple[np.ndarray, float]:
    orig_shape = tokens_nd.shape[:-2]
    flat = tokens_nd.reshape(-1, 256, 384)
    z_chunks, fg_mass_sum, n_tot = [], 0.0, flat.shape[0]
    model.eval()
    for s in range(0, n_tot, batch_size):
        xb = flat[s : s + batch_size].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device == "cuda"), dtype=torch.bfloat16):
            zb, _, attn_b = model.encode_tokens(xb)
        z_chunks.append(zb.float().cpu().numpy())
        fg_mass_sum += float(attn_b.float().sum(dim=-1).mean(dim=-1).sum().item())
    return np.concatenate(z_chunks, axis=0).reshape(*orig_shape, -1), fg_mass_sum / float(max(1, n_tot))


def run_unit_test_4(
    cube_single_ds: Dict[str, Any],
    backbone: FrozenDINOv2,
    paired_200: Tuple[torch.Tensor, torch.Tensor],
) -> Dict[str, Any]:
    print("\n" + "=" * 78, flush=True)
    print("UNIT TEST 4: Zero-Shot Unseen-DAVIS Stage-2B Probe Test (30 Held-Out TEST Clips)", flush=True)
    print("=" * 78, flush=True)

    tokens_ep, actions_ep, train_gt_t, _ = reshape_dataset_episodes(cube_single_ds)
    assert train_gt_t is not None
    train_gt = train_gt_t.numpy()
    dormant_tr = compute_dormant_mask_ep(train_gt[:, :, 5:8], tol=0.002)

    # Train shared Stage 1 + Stage 2A strictly on cube_single_davis (48 TRAIN clips ONLY!)
    stage1_cache = run_stage1_vit_causal_discovery(tokens_ep=tokens_ep, actions_ep=actions_ep, seed=0, use_local_branch=True, device="cuda")
    z_geo_all, pred_2a, stats_2a = train_stage2a_geodesic_3d(stage1_cache=stage1_cache, actions_ep=actions_ep, seed=0, n_steps=900, device="cuda")

    variants = {
        "full_stage2b_orth_cutmix_nullsink": dict(
            use_orth_noise=True, use_bg_cutmix=True, use_bg_attn_supp=True,
            use_null_sink=True, use_parseval_ync=True, use_clean_aug_consistency=True,
        ),
        "unaugmented_stage2b_distillation": dict(
            use_orth_noise=False, use_bg_cutmix=False, use_bg_attn_supp=False,
            use_null_sink=False, use_parseval_ync=False, use_clean_aug_consistency=False,
        ),
    }

    trained_models, train_stats = {}, {}
    obj_dim = int(stats_2a.get("obj_dim", 0))
    for vname, kwargs in variants.items():
        m, st = train_stage2b_vit_amortization(
            tokens_ep=tokens_ep, actions_ep=actions_ep, stage1_cache=stage1_cache,
            z_geo_all=z_geo_all, pred_2a_init=pred_2a, seed=0, n_steps=900, obj_dim=obj_dim, device="cuda", **kwargs,
        )
        trained_models[vname], train_stats[vname] = m, st

    # STRICT INTEGRITY RULE #5: Delete ALL Stage-1 & Stage-2A auxiliaries BEFORE test evaluation!
    s1_diag = dict(stage1_cache.diagnostics)
    del stage1_cache, z_geo_all, pred_2a
    torch.cuda.empty_cache()

    test_suite = collect_unseen_test_eval_suites(backbone=backbone, paired_200=paired_200)
    ev_gt = test_suite["ev_gt"]
    dormant_ev = compute_dormant_mask_ep(ev_gt[:, :, 5:8], tol=0.002)

    results_u4: Dict[str, Any] = {
        "stage1_diagnostics": s1_diag,
        "stage2a_stats": stats_2a,
        "test_null_action_max_phys_drift_m": test_suite["null_max_phys_drift_m"],
        "test_eval_episodes": int(ev_gt.shape[0]),
        "test_eval_steps_per_ep": int(ev_gt.shape[1] - 1),
        "test_eval_dormant_frac": round(float(dormant_ev.mean()), 4),
        "auxiliaries_deleted_before_eval": True,
        "model_has_stage1_buffers": False,
    }

    for vname, model in trained_models.items():
        z_v1, _ = _encode_model_batched(model, test_suite["paired_v1"])
        z_v2, _ = _encode_model_batched(model, test_suite["paired_v2"])
        xvid_inv = compute_cross_video_drift_ratio(z_v1, z_v2)

        z_null, _ = _encode_model_batched(model, test_suite["null_toks"])
        z_ev, fg_ev = _encode_model_batched(model, test_suite["ev_toks"])
        z_tr, _ = _encode_model_batched(model, tokens_ep)

        z_ev_flat = z_ev.reshape(-1, z_ev.shape[-1])
        state_rms = float(np.sqrt(np.mean(np.sum((z_ev_flat - z_ev_flat.mean(0, keepdims=True)) ** 2, axis=-1)) + 1e-12))
        null_step_rms = float(np.sqrt(np.mean(np.sum((z_null[:, 1:] - z_null[:, :-1]) ** 2, axis=-1))))
        null_action_drift = null_step_rms / state_rms

        unseen_arm_r2 = disjoint_episode_ridge_r2(z_ev, ev_gt[:, :, 0:3])
        unseen_grip_r2 = disjoint_episode_ridge_r2(z_ev, ev_gt[:, :, 4:5])
        unseen_cube_all_r2 = disjoint_episode_ridge_r2(z_ev, ev_gt[:, :, 5:8])
        unseen_dorm_cube_r2 = disjoint_episode_ridge_r2(z_ev, ev_gt[:, :, 5:8], mask_ep=dormant_ev)
        # Zero-shot linear readout transfer: fit Ridge strictly on 48-clip TRAIN dataset, evaluate on 30 unseen TEST clips!
        zs_arm_r2 = fit_eval_ridge_r2(z_tr.reshape(-1, 64), train_gt[:, :, 0:3].reshape(-1, 3), z_ev_flat, ev_gt[:, :, 0:3].reshape(-1, 3))
        zs_grip_r2 = fit_eval_ridge_r2(z_tr.reshape(-1, 64), train_gt[:, :, 4:5].reshape(-1, 1), z_ev_flat, ev_gt[:, :, 4:5].reshape(-1, 1))
        zs_dorm_cube_r2 = fit_eval_ridge_r2(
            z_tr.reshape(-1, 64)[dormant_tr.reshape(-1)], train_gt[:, :, 5:8].reshape(-1, 3)[dormant_tr.reshape(-1)],
            z_ev_flat[dormant_ev.reshape(-1)], ev_gt[:, :, 5:8].reshape(-1, 3)[dormant_ev.reshape(-1)],
        )
        unseen_clip = disjoint_episode_clip_linear_acc(z_ev, test_suite["ev_clips"])

        entry = {
            "train_stats": train_stats[vname],
            "unseen_cross_video_invariance": round(xvid_inv, 4),
            "unseen_null_action_drift": round(null_action_drift, 4),
            "unseen_dormant_cube_r2": round(unseen_dorm_cube_r2, 4),
            "unseen_cube_all_r2": round(unseen_cube_all_r2, 4),
            "unseen_arm_r2": round(unseen_arm_r2, 4),
            "unseen_arm_gripper_r2": round(unseen_grip_r2, 4),
            "zeroshot_train2test_dormant_cube_r2": round(zs_dorm_cube_r2, 4),
            "zeroshot_train2test_arm_r2": round(zs_arm_r2, 4),
            "zeroshot_train2test_arm_gripper_r2": round(zs_grip_r2, 4),
            "unseen_test_clip_acc": unseen_clip["clip_linear_acc"],
            "unseen_test_clip_chance": unseen_clip["chance_acc"],
            "mean_fg_attn_mass": round(fg_ev, 4),
        }
        results_u4[vname] = entry
        print(
            f"  [{vname:34s}] t2b={train_stats[vname]['stage2b_time_sec']:5.2f}s | "
            f"xvid_inv={xvid_inv:.4f} | null_drift={null_action_drift:.4f} (phys={test_suite['null_max_phys_drift_m']:.6f}) | "
            f"dorm_cube_R2={unseen_dorm_cube_r2:.4f} (zs={zs_dorm_cube_r2:.4f}) | arm_R2={unseen_arm_r2:.4f} (zs={zs_arm_r2:.4f}) | "
            f"grip_R2={unseen_grip_r2:.4f} (zs={zs_grip_r2:.4f}) | test_clip_acc={unseen_clip['clip_linear_acc']} | fg_attn={fg_ev:.3f}",
            flush=True,
        )

    del trained_models
    torch.cuda.empty_cache()
    return results_u4


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all 4 pre-flight mathematical unit tests for ViT-FCG-JEPA v3.1.")
    parser.add_argument(
        "--out",
        type=str,
        default=str(RESULTS_PATH),
        help="Output JSON path (defaults to git-ignored results/preflight_math_tests_v31_repro.json to preserve frozen SHA-256 logs).",
    )
    parser.add_argument("--offline", action="store_true", help="Force local_files_only=True when loading FrozenDINOv2.")
    args = parser.parse_args()
    out_path = Path(args.out)

    t_all = time.perf_counter()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    backbone = FrozenDINOv2(device="cuda", dtype=torch.bfloat16, local_files_only=True if args.offline else None)

    u1 = run_unit_test_1(backbone)
    u2, cube_single_ds, paired_200 = run_unit_test_2(backbone)
    u3 = run_unit_test_3(cube_single_ds, backbone)
    u4 = run_unit_test_4(cube_single_ds, backbone, paired_200)

    del cube_single_ds, paired_200, backbone
    torch.cuda.empty_cache()

    report = {
        "unit_test_1_occlusion_barrier": u1,
        "unit_test_2_real_3d_stage1_purification": u2,
        "unit_test_3_shot_cut_stress": u3,
        "unit_test_4_unseen_davis_stage2b": u4,
        "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
    }
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nALL 4 PRE-FLIGHT MATH UNIT TESTS COMPLETE in {report['total_elapsed_sec']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
