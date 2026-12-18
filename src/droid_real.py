"""Real-world robot video benchmark utilities on `lerobot/droid_100` (Stage C / #3).

Zero synthetic compositing, zero privileged observations, zero model modifications:
- Decodes `observation.images.exterior_image_1_left` (AV1, 320x180, 15 fps) directly via
  `ffmpeg -c:v libdav1d` and asserts exact 1-to-1 alignment with the 32,212 parquet rows.
- Extracts frozen `FrozenDINOv2` `(32212, 256, 384)` bf16 patch tokens ONCE into CPU RAM.
- Builds wrap-free 10D physical state `[x, y, z, sin/cos(r,p,y), grip]` and relative
  anti-leakage actions (`a[:, 0:6]` unchanged, `a[:, 6]` differenced strictly within
  original episode boundaries with `Δa_6[0] = 0`).
- Provides deterministic 5-fold episode-disjoint CV splits and 100% room-disjoint
  split-half chunking (`T_chunk = 64`, `t_p1 = 65`) for Stage-1 cross-fitting.
- Evaluates ALL 4 metric families + ALL 4 mandatory null/reference baselines on 100% of
  full variable-length held-out test episodes with train-only Ridge probes (`lam = 0.01 * N_tr`).
"""

from __future__ import annotations

import hashlib
import math
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.backbone import FrozenDINOv2
from src.baselines_3d import CFJEPA3DWorldModel, DinoWM3DModel
from src.eval_mpc_3d import UnifiedPlannerModelView

DROID_ROOT = Path("/tmp/vit_fcg_cache/droid_100")
FFMPEG_BIN = shutil.which("ffmpeg") or "/home/agentic_works/.local/bin/ffmpeg"
VIDEO_REL_PATH = "videos/observation.images.exterior_image_1_left/chunk-000/file-000.mp4"
PARQUET_REL_PATH = "data/chunk-000/file-000.parquet"
EPISODES_META_REL_PATH = "meta/episodes/chunk-000/file-000.parquet"

EXPECTED_NUM_FRAMES = 32212
EXPECTED_NUM_EPISODES = 100
RAW_H, RAW_W = 180, 320
DINO_SIZE = 224
RIDGE_LAM_FRAC = 0.01

STATE_SLICES: Dict[str, slice] = {
    "xyz": slice(0, 3),
    "ori_sincos": slice(3, 9),
    "grip": slice(9, 10),
    "phys_all": slice(0, 10),
}


@dataclass
class Droid100Data:
    tokens: torch.Tensor        # (32212, 256, 384) bfloat16 on CPU
    actions_rel: np.ndarray     # (32212, 7) float32 (anti-leakage Δa_6 within episodes)
    actions_raw: np.ndarray     # (32212, 7) float32 (read-only leakage audit only)
    states_10d: np.ndarray      # (32212, 10) float32 [x,y,z, sin/cos(r,p,y), grip]
    states_raw_7d: np.ndarray   # (32212, 7) float32 [x,y,z, r,p,y, grip]
    episode_ids: np.ndarray     # (32212,) int64
    frame_ids: np.ndarray       # (32212,) int64
    ep_starts: np.ndarray       # (100,) int64
    ep_lengths: np.ndarray      # (100,) int64
    decode_audit: Dict[str, Any]


# -----------------------------------------------------------------------------
# 1. AV1 Decoding, FrozenDINOv2 Extraction, State & Anti-Leakage Actions
# -----------------------------------------------------------------------------


def _build_wrap_free_state_10d(raw_7d: np.ndarray) -> np.ndarray:
    """Map [x, y, z, roll, pitch, yaw, grip] -> [x, y, z, sin(r), cos(r), sin(p), cos(p), sin(yw), cos(yw), grip]."""
    raw = np.asarray(raw_7d, dtype=np.float32)
    assert raw.ndim == 2 and raw.shape[1] == 7
    xyz = raw[:, 0:3]
    r, p, yw = raw[:, 3:4], raw[:, 4:5], raw[:, 5:6]
    grip = raw[:, 6:7]
    out = np.concatenate(
        [xyz, np.sin(r), np.cos(r), np.sin(p), np.cos(p), np.sin(yw), np.cos(yw), grip],
        axis=1,
    ).astype(np.float32)
    assert out.shape == (raw.shape[0], 10)
    return out


def _build_relative_actions(
    actions_raw: np.ndarray,
    ep_starts: np.ndarray,
    ep_lengths: np.ndarray,
) -> np.ndarray:
    """Keep a[:, 0:6] unchanged; replace a[:, 6] with within-episode Δa_6[t] = a_6[t] - a_6[t-1] (0 at ep start)."""
    a_rel = np.array(actions_raw, dtype=np.float32, copy=True)
    for e in range(len(ep_starts)):
        s = int(ep_starts[e])
        L = int(ep_lengths[e])
        a_rel[s, 6] = 0.0
        if L > 1:
            a_rel[s + 1 : s + L, 6] = actions_raw[s + 1 : s + L, 6] - actions_raw[s : s + L - 1, 6]
    # Hard anti-leakage assertion: every episode start has exact 0.0 in dim 6
    assert np.all(a_rel[ep_starts, 6] == 0.0), "Episode-start Δa_6 must be strictly 0.0!"
    return a_rel


def load_droid_100_in_ram(
    root: Path = DROID_ROOT,
    ffmpeg_bin: str = FFMPEG_BIN,
    device: str = "cuda",
    decode_batch: int = 256,
) -> Droid100Data:
    """Decode AV1 exterior_image_1_left and extract FrozenDINOv2 (32212, 256, 384) bf16 into CPU RAM."""
    t0 = time.perf_counter()
    pq_path = root / PARQUET_REL_PATH
    mp4_path = root / VIDEO_REL_PATH
    ep_meta_path = root / EPISODES_META_REL_PATH
    assert pq_path.exists(), f"Missing parquet: {pq_path}"
    assert mp4_path.exists(), f"Missing video: {mp4_path}"

    table = pq.read_table(pq_path)
    n_rows = int(table.num_rows)
    assert n_rows == EXPECTED_NUM_FRAMES, f"Expected {EXPECTED_NUM_FRAMES} parquet rows, got {n_rows}"

    ep_ids = table["episode_index"].to_numpy().astype(np.int64)
    fr_ids = table["frame_index"].to_numpy().astype(np.int64)
    actions_raw = np.stack(table["action"].to_pylist(), axis=0).astype(np.float32)
    states_raw_7d = np.stack(table["observation.state"].to_pylist(), axis=0).astype(np.float32)

    ep_lengths = np.bincount(ep_ids, minlength=EXPECTED_NUM_EPISODES).astype(np.int64)
    assert len(ep_lengths) == EXPECTED_NUM_EPISODES and int(ep_lengths.sum()) == n_rows
    ep_starts = np.concatenate([[0], np.cumsum(ep_lengths)[:-1]]).astype(np.int64)
    for e in range(EXPECTED_NUM_EPISODES):
        s, L = int(ep_starts[e]), int(ep_lengths[e])
        assert np.all(ep_ids[s : s + L] == e), f"Non-contiguous episode {e}"
        assert np.all(fr_ids[s : s + L] == np.arange(L)), f"Non-monotonic frame_index in episode {e}"

    states_10d = _build_wrap_free_state_10d(states_raw_7d)
    actions_rel = _build_relative_actions(actions_raw, ep_starts, ep_lengths)

    # Load first-3-episode RGB mean reference from meta/episodes for 1-to-1 alignment verification
    ep_meta = pq.read_table(ep_meta_path)
    ref_means_3 = [
        np.asarray(ep_meta["stats/observation.images.exterior_image_1_left/mean"][i].as_py(), dtype=np.float64).reshape(3)
        for i in range(3)
    ]

    # Stream-decode AV1 via libdav1d and encode directly with FrozenDINOv2 (zero raw RGB video stored in RAM!)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    backbone = FrozenDINOv2(device=dev, dtype=torch.bfloat16, local_files_only=True)
    tokens_cpu = torch.empty((n_rows, 256, 384), dtype=torch.bfloat16)

    frame_bytes = RAW_H * RAW_W * 3
    cmd = [
        ffmpeg_bin,
        "-v", "error",
        "-c:v", "libdav1d",
        "-i", str(mp4_path),
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=decode_batch * frame_bytes)
    assert proc.stdout is not None and proc.stderr is not None

    decoded = 0
    ep_rgb_sum = np.zeros((3, 3), dtype=np.float64)
    ep_rgb_cnt = np.zeros((3,), dtype=np.int64)
    ep0_end = int(ep_starts[2] + ep_lengths[2])

    try:
        while True:
            raw_chunk = proc.stdout.read(decode_batch * frame_bytes)
            if not raw_chunk:
                break
            rem = len(raw_chunk) % frame_bytes
            if rem != 0:
                # Top up partial read until exact frame boundary or EOF
                parts = [raw_chunk]
                need = frame_bytes - rem
                while need > 0:
                    more = proc.stdout.read(need)
                    if not more:
                        break
                    parts.append(more)
                    need -= len(more)
                raw_chunk = b"".join(parts)
            assert len(raw_chunk) % frame_bytes == 0, f"Truncated RGB frame bytes: {len(raw_chunk)}"
            b = len(raw_chunk) // frame_bytes
            assert decoded + b <= n_rows, f"Decoded more frames ({decoded + b}) than parquet ({n_rows})!"

            arr = np.frombuffer(raw_chunk, dtype=np.uint8).reshape(b, RAW_H, RAW_W, 3)

            # Accumulate RGB mean sanity check on episodes 0, 1, 2
            if decoded < ep0_end:
                for local_i in range(b):
                    gi = decoded + local_i
                    if gi >= ep0_end:
                        break
                    ei = int(ep_ids[gi])
                    if ei < 3:
                        ep_rgb_sum[ei] += arr[local_i].mean(axis=(0, 1)) / 255.0
                        ep_rgb_cnt[ei] += 1

            # Resize 180x320 -> 224x224 cleanly on GPU and encode with FrozenDINOv2
            with torch.no_grad():
                x_u8 = torch.from_numpy(np.ascontiguousarray(arr)).to(dev, non_blocking=True)
                x_nchw = x_u8.permute(0, 3, 1, 2).contiguous().float()
                x_224 = F.interpolate(
                    x_nchw, size=(DINO_SIZE, DINO_SIZE), mode="bicubic", align_corners=False, antialias=True
                ).clamp_(0.0, 255.0).round().to(torch.uint8)
                x_hwc = x_224.permute(0, 2, 3, 1).contiguous()
                toks = backbone.encode_images(x_hwc, batch_size=decode_batch, to_cpu=True)
                tokens_cpu[decoded : decoded + b].copy_(toks)

            decoded += b
    finally:
        proc.stdout.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="replace")
        proc.stderr.close()
        rc = proc.wait()

    assert rc == 0, f"ffmpeg failed with rc={rc}: {stderr_out}"
    assert decoded == n_rows, f"Frame count mismatch: decoded={decoded} vs parquet={n_rows}!"

    # Check episode 0..2 RGB mean alignment vs metadata (tolerant to LeRobot's 100-frame subsampling in meta)
    rgb_diffs = []
    for ei in range(3):
        dec_mean = ep_rgb_sum[ei] / max(1, int(ep_rgb_cnt[ei]))
        diff = float(np.max(np.abs(dec_mean - ref_means_3[ei])))
        rgb_diffs.append(round(diff, 4))
        assert diff < 0.03, f"RGB alignment mismatch on ep {ei}: decoded={dec_mean} vs meta={ref_means_3[ei]}"

    del backbone
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Action leakage correlation audit
    same_ep = ep_ids[:-1] == ep_ids[1:]
    corr_raw_a6_next_g = float(np.corrcoef(actions_raw[:-1][same_ep, 6], states_raw_7d[1:][same_ep, 6])[0, 1])
    corr_rel_a6_next_g = float(np.corrcoef(actions_rel[:-1][same_ep, 6], states_raw_7d[1:][same_ep, 6])[0, 1])
    corr_rel_a6_dg = float(
        np.corrcoef(
            actions_rel[:-1][same_ep, 6],
            states_raw_7d[1:][same_ep, 6] - states_raw_7d[:-1][same_ep, 6],
        )[0, 1]
    )

    decode_audit = {
        "video_path": str(mp4_path),
        "parquet_path": str(pq_path),
        "decoded_frames": int(decoded),
        "parquet_frames": int(n_rows),
        "exact_1to1_frame_match": bool(decoded == n_rows),
        "ep0_2_rgb_mean_max_abs_diff_vs_meta": rgb_diffs,
        "decode_and_dinov2_sec": round(time.perf_counter() - t0, 2),
        "tokens_shape": list(tokens_cpu.shape),
        "tokens_dtype": str(tokens_cpu.dtype),
        "act_raw_std": [round(float(x), 5) for x in actions_raw.std(axis=0)],
        "act_rel_std": [round(float(x), 5) for x in actions_rel.std(axis=0)],
        "corr_raw_a6_vs_next_grip": round(corr_raw_a6_next_g, 5),
        "corr_rel_da6_vs_next_grip": round(corr_rel_a6_next_g, 5),
        "corr_rel_da6_vs_delta_grip": round(corr_rel_a6_dg, 5),
    }

    return Droid100Data(
        tokens=tokens_cpu,
        actions_rel=actions_rel,
        actions_raw=actions_raw,
        states_10d=states_10d,
        states_raw_7d=states_raw_7d,
        episode_ids=ep_ids,
        frame_ids=fr_ids,
        ep_starts=ep_starts,
        ep_lengths=ep_lengths,
        decode_audit=decode_audit,
    )


# -----------------------------------------------------------------------------
# 2. 5-Fold Episode-Disjoint Splits & Room-Disjoint Split-Half Chunking
# -----------------------------------------------------------------------------


def get_5fold_splits(seed: int = 2026) -> List[Tuple[List[int], List[int]]]:
    """Return 5 deterministic episode-disjoint (train_eps[80], test_eps[20]) splits."""
    perm = np.random.RandomState(seed).permutation(EXPECTED_NUM_EPISODES)
    splits: List[Tuple[List[int], List[int]]] = []
    for f in range(5):
        test_eps = perm[20 * f : 20 * (f + 1)].tolist()
        train_eps = np.concatenate([perm[: 20 * f], perm[20 * (f + 1) :]]).tolist()
        assert len(train_eps) == 80 and len(test_eps) == 20
        assert set(train_eps).isdisjoint(set(test_eps))
        splits.append((train_eps, test_eps))
    return splits


def build_room_disjoint_chunked_train_dataset(
    data: Droid100Data,
    train_eps: Sequence[int],
    test_eps: Sequence[int],
    fold: int,
    t_chunk: int = 64,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Build 100% room-disjoint split-half chunked training dataset (`t_p1 = t_chunk + 1 = 65`).

    Splits the 80 train episodes into strictly disjoint halves (`train_eps[:40]` vs `train_eps[40:]`),
    slices non-overlapping 65-frame chunks within each episode (skipping `L < 65`), balances the two
    halves by evenly strided deterministic subsampling to `N_half = min(|pool_A|, |pool_B|)`, and
    concatenates `[pool_A_bal, pool_B_bal]` WITHOUT shuffling across halves so `vit_fcg_jepa.py`'s
    `slice(0, half)` vs `slice(half, n_eps)` is 100.0% room/episode-disjoint!
    """
    t_p1 = int(t_chunk) + 1
    train_eps_l = [int(e) for e in train_eps]
    test_eps_l = [int(e) for e in test_eps]
    assert set(train_eps_l).isdisjoint(set(test_eps_l))

    half_A_eps = train_eps_l[:40]
    half_B_eps = train_eps_l[40:]
    assert set(half_A_eps).isdisjoint(set(half_B_eps))

    skipped_short: List[int] = []

    def _slice_pool(ep_list: Sequence[int]) -> List[Tuple[int, int]]:
        chunks: List[Tuple[int, int]] = []  # (ep_id, global_start_idx)
        for e in ep_list:
            s = int(data.ep_starts[e])
            L = int(data.ep_lengths[e])
            if L < t_p1:
                skipped_short.append(int(e))
                continue
            n_c = L // t_p1
            for ci in range(n_c):
                chunks.append((int(e), s + ci * t_p1))
        return chunks

    pool_A = _slice_pool(half_A_eps)
    pool_B = _slice_pool(half_B_eps)
    n_half = min(len(pool_A), len(pool_B))
    assert n_half >= 16, f"Too few balanced chunks per half: {n_half}"

    def _balance_pool(pool: List[Tuple[int, int]], target: int) -> List[Tuple[int, int]]:
        if len(pool) == target:
            return list(pool)
        idx = np.linspace(0, len(pool) - 1, target).round().astype(int)
        assert len(np.unique(idx)) == target, "Strided balancing produced duplicate chunks!"
        return [pool[int(i)] for i in idx]

    bal_A = _balance_pool(pool_A, n_half)
    bal_B = _balance_pool(pool_B, n_half)
    all_chunks = bal_A + bal_B  # STRICTLY NO SHUFFLING ACROSS HALVES!

    chunk_ep_ids = [c[0] for c in all_chunks]
    set_A = set(chunk_ep_ids[:n_half])
    set_B = set(chunk_ep_ids[n_half:])
    assert set_A.isdisjoint(set_B), "Split-half chunk pools share an episode!"
    assert set_A.isdisjoint(set(test_eps_l)) and set_B.isdisjoint(set(test_eps_l))

    n_chunks = len(all_chunks)
    n_chunk_frames = n_chunks * t_p1
    tok_chunks = torch.empty((n_chunk_frames, 256, 384), dtype=torch.bfloat16)
    act_chunks = np.empty((n_chunk_frames, 7), dtype=np.float32)

    for ci, (e, g0) in enumerate(all_chunks):
        dst0, dst1 = ci * t_p1, (ci + 1) * t_p1
        tok_chunks[dst0:dst1].copy_(data.tokens[g0 : g0 + t_p1])
        act_chunks[dst0:dst1] = data.actions_rel[g0 : g0 + t_p1]
        # Verify strictly within single episode
        assert int(data.episode_ids[g0]) == e and int(data.episode_ids[g0 + t_p1 - 1]) == e

    train_ds: Dict[str, Any] = {
        "tokens": tok_chunks,
        "actions": torch.from_numpy(act_chunks),
        "episode_ids": torch.arange(n_chunks, dtype=torch.long).repeat_interleave(t_p1),
        "step_ids": torch.arange(t_p1, dtype=torch.long).repeat(n_chunks),
        "read_only_gt_states": None,  # Strictly zero GT states passed to world-model training!
        "clip_ids": None,
    }

    total_train_frames = sum(int(data.ep_lengths[e]) for e in train_eps_l)
    total_test_frames = sum(int(data.ep_lengths[e]) for e in test_eps_l)

    # Deterministic SHA-256 fingerprint of this fold's exact train/test split and test states
    h = hashlib.sha256()
    h.update(f"fold={fold}|t_chunk={t_chunk}|".encode())
    h.update(np.asarray(train_eps_l, dtype=np.int64).tobytes())
    h.update(np.asarray(test_eps_l, dtype=np.int64).tobytes())
    h.update(np.asarray(chunk_ep_ids, dtype=np.int64).tobytes())
    for e in test_eps_l:
        s, L = int(data.ep_starts[e]), int(data.ep_lengths[e])
        h.update(data.states_10d[s : s + L].tobytes())
    split_sha = h.hexdigest()

    split_meta = {
        "fold": int(fold),
        "split_sha256": split_sha,
        "train_eps": train_eps_l,
        "test_eps": test_eps_l,
        "train_half_A_eps": half_A_eps,
        "train_half_B_eps": half_B_eps,
        "skipped_short_train_eps": sorted(skipped_short),
        "t_chunk": int(t_chunk),
        "t_p1": int(t_p1),
        "n_chunks_A_raw": int(len(pool_A)),
        "n_chunks_B_raw": int(len(pool_B)),
        "n_half_balanced": int(n_half),
        "n_chunks_total": int(n_chunks),
        "n_chunk_frames": int(n_chunk_frames),
        "total_train_frames_full": int(total_train_frames),
        "total_test_frames_full": int(total_test_frames),
        "retained_train_frame_frac": round(float(n_chunk_frames) / float(total_train_frames), 4),
        "room_disjoint_split_half_verified": True,
        "train_test_disjoint_verified": True,
    }
    return train_ds, split_meta


# -----------------------------------------------------------------------------
# 3. Train-Only Ridge Probes, Multi-Step Rollouts & All 4 Metric Families
# -----------------------------------------------------------------------------


def fit_ridge_probe(x_tr: np.ndarray, y_tr: np.ndarray, lam_frac: float = RIDGE_LAM_FRAC) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit centered Ridge decoder with unpenalized intercept (`lam = lam_frac * N_tr`) strictly on train data."""
    x = np.asarray(x_tr, dtype=np.float64)
    y = np.asarray(y_tr, dtype=np.float64)
    if y.ndim == 1:
        y = y[:, None]
    mx = x.mean(axis=0, keepdims=True)
    sx = np.sqrt(x.var(axis=0, keepdims=True) + 1e-6)
    xn = (x - mx) / sx
    my = y.mean(axis=0, keepdims=True)
    lam = float(lam_frac) * float(len(xn))
    w = np.linalg.solve(xn.T @ xn + lam * np.eye(xn.shape[1], dtype=np.float64), xn.T @ (y - my))
    return mx, sx, w, my


def predict_ridge_probe(dec: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], x: np.ndarray) -> np.ndarray:
    mx, sx, w, my = dec
    x64 = np.asarray(x, dtype=np.float64)
    return ((x64 - mx) / sx) @ w + my


def r2_homogeneous(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.ndim == 1:
        yt = yt[:, None]
    if yp.ndim == 1:
        yp = yp[:, None]
    sst = float(np.sum((yt - yt.mean(axis=0, keepdims=True)) ** 2))
    if sst < 1e-12:
        return float("nan")
    return round(float(1.0 - np.sum((yt - yp) ** 2) / sst), 4)


def r2_per_dim_mean(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.ndim == 1:
        yt = yt[:, None]
    if yp.ndim == 1:
        yp = yp[:, None]
    r2s = []
    for d in range(yt.shape[1]):
        sst = float(np.sum((yt[:, d] - yt[:, d].mean()) ** 2))
        if sst > 1e-12:
            r2s.append(1.0 - float(np.sum((yt[:, d] - yp[:, d]) ** 2)) / sst)
    return float("nan") if not r2s else round(float(np.mean(r2s)), 4)


def _score_state_groups(y_true_10d: np.ndarray, y_pred_10d: np.ndarray, prefix: str = "") -> Dict[str, float]:
    xyz = r2_homogeneous(y_true_10d[:, 0:3], y_pred_10d[:, 0:3])
    ori = r2_homogeneous(y_true_10d[:, 3:9], y_pred_10d[:, 3:9])
    grip = r2_homogeneous(y_true_10d[:, 9:10], y_pred_10d[:, 9:10])
    pall = r2_per_dim_mean(y_true_10d, y_pred_10d)
    pmac = round((xyz + ori + grip) / 3.0, 4) if all(math.isfinite(v) for v in (xyz, ori, grip)) else float("nan")
    return {
        f"{prefix}xyz_r2": xyz,
        f"{prefix}ori_sincos_r2": ori,
        f"{prefix}grip_r2": grip,
        f"{prefix}phys_all_r2": pall,
        f"{prefix}phys_macro_r2": pmac,
    }


def _collect_full_episode_indices(data: Droid100Data, ep_list: Sequence[int]) -> np.ndarray:
    parts = [np.arange(int(data.ep_starts[e]), int(data.ep_starts[e]) + int(data.ep_lengths[e]), dtype=np.int64) for e in ep_list]
    return np.concatenate(parts, axis=0)


def _compute_grasp_event_mask(data: Droid100Data, ep_list: Sequence[int]) -> np.ndarray:
    """M_grasp = {(e, t): max_{|tau|<=3} |g_{e, t+tau} - g_{e, t+tau-1}| > 0.05}."""
    masks = []
    for e in ep_list:
        s, L = int(data.ep_starts[e]), int(data.ep_lengths[e])
        g = data.states_10d[s : s + L, 9]
        dg = np.zeros(L, dtype=np.float32)
        if L > 1:
            dg[1:] = np.abs(g[1:] - g[:-1])
        m = np.zeros(L, dtype=bool)
        for tt in range(L):
            lo = max(1, tt - 3)
            hi = min(L, tt + 4)
            if lo < hi and float(dg[lo:hi].max()) > 0.05:
                m[tt] = True
        masks.append(m)
    return np.concatenate(masks, axis=0)


def _compute_buffered_room_id_acc(
    z_by_ep: Dict[int, np.ndarray],
    test_eps: Sequence[int],
    gap_half: int = 8,
    lam_frac: float = RIDGE_LAM_FRAC,
) -> Dict[str, Any]:
    """20-way (or C-way for L >= 20) buffered Room/Episode-ID linear Ridge acc with 16-frame gap."""
    valid_eps = [int(e) for e in test_eps if z_by_ep[int(e)].shape[0] >= 2 * gap_half + 4]
    n_cls = len(valid_eps)
    x_tr_l, y_tr_l, x_ev_l, y_ev_l = [], [], [], []
    for ci, e in enumerate(valid_eps):
        ze = z_by_ep[e]
        L = ze.shape[0]
        mid = L // 2
        tr_sl = ze[: mid - gap_half]
        ev_sl = ze[mid + gap_half :]
        assert tr_sl.shape[0] >= 1 and ev_sl.shape[0] >= 1
        x_tr_l.append(tr_sl)
        y_tr_l.append(np.full((tr_sl.shape[0],), ci, dtype=np.int64))
        x_ev_l.append(ev_sl)
        y_ev_l.append(np.full((ev_sl.shape[0],), ci, dtype=np.int64))
    x_tr = np.concatenate(x_tr_l, axis=0)
    y_tr = np.concatenate(y_tr_l, axis=0)
    x_ev = np.concatenate(x_ev_l, axis=0)
    y_ev = np.concatenate(y_ev_l, axis=0)

    y_oh = np.zeros((len(y_tr), n_cls), dtype=np.float64)
    y_oh[np.arange(len(y_tr)), y_tr] = 1.0
    dec = fit_ridge_probe(x_tr, y_oh, lam_frac=lam_frac)
    logits = predict_ridge_probe(dec, x_ev)
    acc = float((np.argmax(logits, axis=1) == y_ev).mean())
    return {
        "room_id_acc": round(acc, 4),
        "room_id_chance": round(1.0 / float(n_cls), 4),
        "n_room_classes": int(n_cls),
        "room_id_train_frames": int(len(y_tr)),
        "room_id_eval_frames": int(len(y_ev)),
    }


def _wrapped_ori_error_deg(s10_a: np.ndarray, s10_b: np.ndarray) -> np.ndarray:
    """Mean wrapped angular error (degrees) across roll, pitch, yaw from [sin, cos] pairs."""
    errs = []
    for base in (3, 5, 7):
        sa, ca = s10_a[..., base], s10_a[..., base + 1]
        sb, cb = s10_b[..., base], s10_b[..., base + 1]
        # sin(a - b) = sa*cb - ca*sb, cos(a - b) = ca*cb + sa*sb
        diff = np.abs(np.arctan2(sa * cb - ca * sb, ca * cb + sa * sb))
        errs.append(diff * (180.0 / math.pi))
    return (errs[0] + errs[1] + errs[2]) / 3.0


def _compute_cross_episode_1nn_retrieval(
    z_by_ep: Dict[int, np.ndarray],
    data: Droid100Data,
    test_eps: Sequence[int],
    mu_tr: np.ndarray,
    std_tr: np.ndarray,
    max_per_ep: int = 100,
) -> Dict[str, float]:
    """Probe-free cross-episode 1-NN physical pose retrieval strictly in e_j != e_i."""
    zs, states, eids = [], [], []
    for e in test_eps:
        e = int(e)
        s0, L = int(data.ep_starts[e]), int(data.ep_lengths[e])
        n_sub = min(max_per_ep, L)
        idx = np.linspace(0, L - 1, n_sub).round().astype(int)
        zs.append(z_by_ep[e][idx])
        states.append(data.states_10d[s0 + idx])
        eids.append(np.full((n_sub,), e, dtype=np.int64))
    z_cat = np.concatenate(zs, axis=0).astype(np.float64)
    st_cat = np.concatenate(states, axis=0).astype(np.float64)
    ep_cat = np.concatenate(eids, axis=0)

    zn = (z_cat - mu_tr) / std_tr
    # Squared Euclidean distance matrix (N, N)
    sq_norm = np.sum(zn ** 2, axis=1, keepdims=True)
    dist2 = np.maximum(0.0, sq_norm + sq_norm.T - 2.0 * (zn @ zn.T))
    same_ep_mask = ep_cat[:, None] == ep_cat[None, :]
    dist2[same_ep_mask] = np.inf
    nn_idx = np.argmin(dist2, axis=1)
    assert np.all(ep_cat[nn_idx] != ep_cat), "1-NN selected same-episode frame!"

    st_nn = st_cat[nn_idx]
    xyz_cm = float(100.0 * np.mean(np.linalg.norm(st_cat[:, 0:3] - st_nn[:, 0:3], axis=1)))
    ori_deg = float(np.mean(_wrapped_ori_error_deg(st_cat, st_nn)))
    grip_err = float(np.mean(np.abs(st_cat[:, 9] - st_nn[:, 9])))
    return {
        "retr_xyz_cm": round(xyz_cm, 3),
        "retr_ori_deg": round(ori_deg, 3),
        "retr_grip": round(grip_err, 4),
        "retr_n_frames": int(len(ep_cat)),
    }


def _compute_exact_random_retrieval_floor(
    data: Droid100Data,
    test_eps: Sequence[int],
    max_per_ep: int = 100,
) -> Dict[str, float]:
    """Exact expected cross-episode retrieval error across ALL valid pairs (i, j) with e_j != e_i."""
    states, eids = [], []
    for e in test_eps:
        e = int(e)
        s0, L = int(data.ep_starts[e]), int(data.ep_lengths[e])
        n_sub = min(max_per_ep, L)
        idx = np.linspace(0, L - 1, n_sub).round().astype(int)
        states.append(data.states_10d[s0 + idx])
        eids.append(np.full((n_sub,), e, dtype=np.int64))
    st_cat = np.concatenate(states, axis=0).astype(np.float64)
    ep_cat = np.concatenate(eids, axis=0)
    n = len(ep_cat)
    diff_ep = ep_cat[:, None] != ep_cat[None, :]
    n_pairs = float(diff_ep.sum())

    # Exact xyz distance matrix
    xyz = st_cat[:, 0:3]
    d_xyz = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
    xyz_cm = float(100.0 * d_xyz[diff_ep].sum() / n_pairs)

    # Exact wrapped orientation error matrix
    ori_sum = 0.0
    for base in (3, 5, 7):
        s_v = st_cat[:, base]
        c_v = st_cat[:, base + 1]
        sin_d = s_v[:, None] * c_v[None, :] - c_v[:, None] * s_v[None, :]
        cos_d = c_v[:, None] * c_v[None, :] + s_v[:, None] * s_v[None, :]
        ang = np.abs(np.arctan2(sin_d, cos_d)) * (180.0 / math.pi)
        ori_sum += float(ang[diff_ep].sum())
    ori_deg = ori_sum / (3.0 * n_pairs)

    g = st_cat[:, 9]
    grip_err = float(np.abs(g[:, None] - g[None, :])[diff_ep].sum() / n_pairs)
    return {
        "retr_xyz_cm": round(xyz_cm, 3),
        "retr_ori_deg": round(ori_deg, 3),
        "retr_grip": round(grip_err, 4),
        "retr_n_frames": int(n),
    }


# -----------------------------------------------------------------------------
# 4. Mandatory 4 Null / Reference Baselines
# -----------------------------------------------------------------------------


def fit_frozen_dinov2_pca64(
    data: Droid100Data,
    train_eps: Sequence[int],
    device: str = "cuda",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fit 2x2-quadrant PCA-64 strictly on 80 train episodes' tokens (0 trainable params)."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    tr_idx = _collect_full_episode_indices(data, train_eps)
    sub = tr_idx[np.linspace(0, len(tr_idx) - 1, min(6000, len(tr_idx))).round().astype(int)]
    xq_list = []
    with torch.no_grad():
        for s in range(0, len(sub), 512):
            xb = data.tokens[sub[s : s + 512]].to(dev, non_blocking=True).float()
            xq = xb.reshape(xb.shape[0], 2, 8, 2, 8, 384).mean(dim=(2, 4)).reshape(xb.shape[0], -1)
            xq_list.append(xq)
        xq_all = torch.cat(xq_list, dim=0)
        mu = xq_all.mean(dim=0, keepdim=True)
        xc = (xq_all - mu).double()
        cov = 0.5 * (xc.T @ xc + (xc.T @ xc).T) / float(max(1, xc.shape[0] - 1))
        _, evecs = torch.linalg.eigh(cov)
        proj = torch.flip(evecs, [1])[:, :64].float().contiguous()
    return mu.float().cpu(), proj.cpu()


@torch.no_grad()
def encode_frozen_dinov2_pca64(
    tokens: torch.Tensor,
    mu: torch.Tensor,
    proj: torch.Tensor,
    device: str = "cuda",
    batch_size: int = 512,
) -> np.ndarray:
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    mu_g, proj_g = mu.to(dev), proj.to(dev)
    outs = []
    for s in range(0, tokens.shape[0], batch_size):
        xb = tokens[s : s + batch_size].to(dev, non_blocking=True).float()
        xq = xb.reshape(xb.shape[0], 2, 8, 2, 8, 384).mean(dim=(2, 4)).reshape(xb.shape[0], -1)
        outs.append(torch.matmul(xq - mu_g, proj_g).cpu().numpy())
    return np.concatenate(outs, axis=0)


def evaluate_null_and_reference_baselines(
    data: Droid100Data,
    train_eps: Sequence[int],
    test_eps: Sequence[int],
    horizons: Sequence[int] = (1, 5, 10, 15),
    device: str = "cuda",
) -> Dict[str, Any]:
    """Evaluate all 4 mandatory null/reference baselines on the exact same fold & lam."""
    tr_idx = _collect_full_episode_indices(data, train_eps)
    te_idx = _collect_full_episode_indices(data, test_eps)
    grasp_mask_te = _compute_grasp_event_mask(data, test_eps)

    # --- Null 1: Single-frame action leakage audit (a_rel vs a_raw) ---
    dec_st_rel = fit_ridge_probe(data.actions_rel[tr_idx], data.states_10d[tr_idx])
    pred_st_rel = predict_ridge_probe(dec_st_rel, data.actions_rel[te_idx])
    leak_st_rel = _score_state_groups(data.states_10d[te_idx], pred_st_rel)

    def _next_step_pairs(ep_list: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
        t_idx, n_idx = [], []
        for e in ep_list:
            s, L = int(data.ep_starts[e]), int(data.ep_lengths[e])
            if L > 1:
                t_idx.append(np.arange(s, s + L - 1, dtype=np.int64))
                n_idx.append(np.arange(s + 1, s + L, dtype=np.int64))
        return np.concatenate(t_idx), np.concatenate(n_idx)

    tr_t, tr_n = _next_step_pairs(train_eps)
    te_t, te_n = _next_step_pairs(test_eps)
    dec_sn_rel = fit_ridge_probe(data.actions_rel[tr_t], data.states_10d[tr_n])
    leak_sn_rel = _score_state_groups(data.states_10d[te_n], predict_ridge_probe(dec_sn_rel, data.actions_rel[te_t]))
    dec_sn_raw = fit_ridge_probe(data.actions_raw[tr_t], data.states_10d[tr_n])
    leak_sn_raw = _score_state_groups(data.states_10d[te_n], predict_ridge_probe(dec_sn_raw, data.actions_raw[te_t]))

    null1 = {
        "s_t_from_a_rel_t": leak_st_rel,
        "s_tp1_from_a_rel_t": leak_sn_rel,
        "s_tp1_from_a_raw_t_audit": leak_sn_raw,
    }

    # --- Null 3: Action-only dead-reckoning null (ZERO vision!) ---
    null3: Dict[str, Any] = {}
    for k in horizons:
        def _build_ak(ep_list: Sequence[int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            a_seqs, s_t0, s_tk = [], [], []
            for e in ep_list:
                s0, L = int(data.ep_starts[e]), int(data.ep_lengths[e])
                if L <= k + 1:
                    continue
                for tt in range(1, L - k):
                    g = s0 + tt
                    a_seqs.append(data.actions_rel[g : g + k].reshape(-1))
                    s_t0.append(data.states_10d[g])
                    s_tk.append(data.states_10d[g + k])
            return np.stack(a_seqs, axis=0), np.stack(s_t0, axis=0), np.stack(s_tk, axis=0)

        a_tr_k, s0_tr_k, sk_tr_k = _build_ak(train_eps)
        a_te_k, s0_te_k, sk_te_k = _build_ak(test_eps)
        dec_abs = fit_ridge_probe(a_tr_k, sk_tr_k)
        pred_abs = predict_ridge_probe(dec_abs, a_te_k)
        null3.update(_score_state_groups(sk_te_k, pred_abs, prefix=f"rollout_k{k}_abs_"))

        ds_tr_k = sk_tr_k - s0_tr_k
        ds_te_k = sk_te_k - s0_te_k
        dec_del = fit_ridge_probe(a_tr_k, ds_tr_k)
        pred_del = predict_ridge_probe(dec_del, a_te_k)
        null3.update(_score_state_groups(ds_te_k, pred_del, prefix=f"rollout_k{k}_delta_"))

        if k in (5, 10):
            gm = np.abs(ds_te_k[:, 9]) > 0.10
            null3[f"grasp_event_delta_grip_r2_k{k}"] = (
                r2_homogeneous(ds_te_k[gm, 9:10], pred_del[gm, 9:10]) if int(gm.sum()) >= 5 else float("nan")
            )
            null3[f"grasp_event_delta_grip_n_k{k}"] = int(gm.sum())

    # --- Reference 4: Frozen DINOv2 2x2-quadrant PCA-64 (0 trainable params) ---
    pca_mu, pca_proj = fit_frozen_dinov2_pca64(data, train_eps, device=device)
    z_tr_pca = encode_frozen_dinov2_pca64(data.tokens[tr_idx], pca_mu, pca_proj, device=device)
    z_te_pca = encode_frozen_dinov2_pca64(data.tokens[te_idx], pca_mu, pca_proj, device=device)
    dec_pca = fit_ridge_probe(z_tr_pca, data.states_10d[tr_idx])
    pred_te_pca = predict_ridge_probe(dec_pca, z_te_pca)

    pca_res: Dict[str, Any] = {"total_trainable_params": 0}
    pca_res.update(_score_state_groups(data.states_10d[te_idx], pred_te_pca, prefix="static_"))
    pca_res["grasp_event_grip_r2"] = r2_homogeneous(
        data.states_10d[te_idx][grasp_mask_te, 9:10], pred_te_pca[grasp_mask_te, 9:10]
    )
    z_by_ep_pca = {}
    cur = 0
    for e in test_eps:
        L = int(data.ep_lengths[e])
        z_by_ep_pca[int(e)] = z_te_pca[cur : cur + L]
        cur += L
    pca_res.update(_compute_buffered_room_id_acc(z_by_ep_pca, test_eps))
    pca_res.update(_compute_cross_episode_1nn_retrieval(z_by_ep_pca, data, test_eps, dec_pca[0], dec_pca[1]))

    # Constant-state null on PCA-64 (showing exact lazy-copy absolute R^2 vs <= 0 delta R^2)
    const_pca: Dict[str, Any] = {}
    for k in horizons:
        p0_l, s0_l, sk_l = [], [], []
        for e in test_eps:
            e = int(e)
            s0, L = int(data.ep_starts[e]), int(data.ep_lengths[e])
            if L <= k + 1:
                continue
            ze = z_by_ep_pca[e]
            pe = predict_ridge_probe(dec_pca, ze)
            p0_l.append(pe[1 : L - k])
            s0_l.append(data.states_10d[s0 + 1 : s0 + L - k])
            sk_l.append(data.states_10d[s0 + 1 + k : s0 + L])
        p0 = np.concatenate(p0_l, axis=0)
        s0_a = np.concatenate(s0_l, axis=0)
        sk_a = np.concatenate(sk_l, axis=0)
        const_pca.update(_score_state_groups(sk_a, p0, prefix=f"rollout_k{k}_abs_"))
        const_pca.update(_score_state_groups(sk_a - s0_a, np.zeros_like(sk_a), prefix=f"rollout_k{k}_delta_"))
    pca_res["constant_state_null"] = const_pca

    # --- Oracle GT-State Room-ID Floor + Exact Random Cross-Ep Retrieval Floor ---
    gt_by_ep = {int(e): data.states_10d[int(data.ep_starts[e]) : int(data.ep_starts[e]) + int(data.ep_lengths[e])] for e in test_eps}
    oracle_gt_room = _compute_buffered_room_id_acc(gt_by_ep, test_eps)
    rand_retr = _compute_exact_random_retrieval_floor(data, test_eps)

    return {
        "single_frame_action_leakage": null1,
        "action_only_dead_reckoning_null": null3,
        "frozen_dinov2_pca64": pca_res,
        "oracle_gt_state_room_id_floor": oracle_gt_room,
        "random_cross_ep_retrieval_floor": rand_retr,
        "test_grasp_event_frames": int(grasp_mask_te.sum()),
        "test_total_frames": int(len(te_idx)),
    }


# -----------------------------------------------------------------------------
# 5. Unified World-Model Evaluation on 100% of Full Held-Out Test Episodes
# -----------------------------------------------------------------------------


@torch.no_grad()
def evaluate_world_model_droid_fold(
    model: nn.Module,
    data: Droid100Data,
    train_eps: Sequence[int],
    test_eps: Sequence[int],
    horizons: Sequence[int] = (1, 5, 10, 15),
    device: str = "cuda",
) -> Dict[str, Any]:
    """Evaluate a trained world model on 100% of full variable-length held-out test episodes.

    Fits ALL `(mu_tr, std_tr)` and Ridge probes strictly on the 80 train episodes' full frames.
    Evaluates:
      1. Held-out unseen-room static 3D pose R^2 (xyz, ori_sincos, grip, phys_all)
      2. Multi-step open-loop rollouts k in {1, 5, 10, 15} (BOTH absolute R^2 and anti-lazy-copy
         displacement R^2_Δ, plus constant-state null check and latent cos/rel_mse)
      3. Rare-event grasp/release gripper fidelity (static + Δgrip k=5, 10)
      4. Buffered Room-ID Acc (16-frame gap) + probe-free cross-episode 1-NN pose retrieval
    """
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    view = UnifiedPlannerModelView(model)
    max_k = max(int(k) for k in horizons)

    tr_idx = _collect_full_episode_indices(data, train_eps)
    te_idx = _collect_full_episode_indices(data, test_eps)
    grasp_mask_te = _compute_grasp_event_mask(data, test_eps)

    def _encode_probe_indices(indices: np.ndarray, batch_size: int = 512) -> Tuple[np.ndarray, float]:
        zs = []
        fg_sum, cnt = 0.0, 0
        for s in range(0, len(indices), batch_size):
            tb = data.tokens[indices[s : s + batch_size]].to(dev, non_blocking=True)
            zb, fg = view.encode_probe(tb)
            zs.append(zb.cpu().numpy())
            fg_sum += fg * zb.shape[0]
            cnt += zb.shape[0]
        return np.concatenate(zs, axis=0), fg_sum / max(1, cnt)

    # 1. Encode ALL train & test frames and fit strictly train-only Ridge probe
    z_tr, _ = _encode_probe_indices(tr_idx)
    z_te, mean_fg_attn = _encode_probe_indices(te_idx)
    dec_10d = fit_ridge_probe(z_tr, data.states_10d[tr_idx], lam_frac=RIDGE_LAM_FRAC)
    pred_te_static = predict_ridge_probe(dec_10d, z_te)

    out: Dict[str, Any] = {
        "mean_fg_attn_mass": round(float(mean_fg_attn), 4),
        "probe_latent_dim": int(z_tr.shape[1]),
    }
    out.update(_score_state_groups(data.states_10d[te_idx], pred_te_static, prefix="static_"))
    out["grasp_event_grip_r2"] = r2_homogeneous(
        data.states_10d[te_idx][grasp_mask_te, 9:10], pred_te_static[grasp_mask_te, 9:10]
    )

    # Split test encodings back into per-episode arrays for exact variable-length eval
    z_by_ep: Dict[int, np.ndarray] = {}
    pred_static_by_ep: Dict[int, np.ndarray] = {}
    cur = 0
    for e in test_eps:
        e = int(e)
        L = int(data.ep_lengths[e])
        z_by_ep[e] = z_te[cur : cur + L]
        pred_static_by_ep[e] = pred_te_static[cur : cur + L]
        cur += L

    # 4. Buffered Room-ID Acc & Probe-Free Cross-Episode 1-NN Retrieval
    out.update(_compute_buffered_room_id_acc(z_by_ep, test_eps))
    out.update(_compute_cross_episode_1nn_retrieval(z_by_ep, data, test_eps, dec_10d[0], dec_10d[1]))

    # 2 & 3. Open-loop multi-step rollouts across ALL valid (e, t) with t >= 1, t + k < L_e
    anch_g: List[int] = []
    anch_rem: List[int] = []  # remaining steps L_e - 1 - t
    anch_a: List[np.ndarray] = []
    anch_s0: List[np.ndarray] = []
    anch_p0: List[np.ndarray] = []

    for e in test_eps:
        e = int(e)
        s0, L = int(data.ep_starts[e]), int(data.ep_lengths[e])
        if L < 3:
            continue
        pe = pred_static_by_ep[e]
        for tt in range(1, L - 1):
            rem = L - 1 - tt
            g = s0 + tt
            aseq = np.zeros((max_k, 7), dtype=np.float32)
            take = min(max_k, rem)
            aseq[:take] = data.actions_rel[g : g + take]
            anch_g.append(g)
            anch_rem.append(rem)
            anch_a.append(aseq)
            anch_s0.append(data.states_10d[g])
            anch_p0.append(pe[tt])

    ag = np.asarray(anch_g, dtype=np.int64)
    arem = np.asarray(anch_rem, dtype=np.int64)
    a_seq_all = np.stack(anch_a, axis=0)  # (N_anc, max_k, 7)
    s0_all = np.stack(anch_s0, axis=0)    # (N_anc, 10)
    p0_all = np.stack(anch_p0, axis=0)    # (N_anc, 10)
    n_anc = len(ag)

    # Precompute exact target latent mean mu_t[k] for streaming dino_wm cosine/rel_mse without RAM blowup
    dino_mu_t: Dict[int, torch.Tensor] = {}
    if view.kind == "dino_wm":
        assert isinstance(model, DinoWM3DModel)
        for k in horizons:
            mk = arem >= k
            idx_k = ag[mk] + k
            acc = torch.zeros((256, 384), device=dev, dtype=torch.float64)
            for s in range(0, len(idx_k), 256):
                tb = data.tokens[idx_k[s : s + 256]].to(dev, non_blocking=True)
                acc += view.encode_plan(tb).double().sum(dim=0)
            dino_mu_t[k] = (acc / float(len(idx_k))).float()

    # Streaming accumulators for latent cos & rel_mse + compact 64D/32D predicted probe states
    sum_var_t = {k: 0.0 for k in horizons}
    sum_mse_k = {k: 0.0 for k in horizons}
    sum_cos_k = {k: 0.0 for k in horizons}
    cnt_k = {k: 0 for k in horizons}
    pred_probe_k: Dict[int, List[np.ndarray]] = {k: [] for k in horizons}

    # For compact models, precompute per-anchor mean mu_t[k] from z_te directly
    compact_mu_t: Dict[int, np.ndarray] = {}
    if view.kind != "dino_wm":
        # Map global index -> row in z_te
        g_to_te = np.full((data.tokens.shape[0],), -1, dtype=np.int64)
        g_to_te[te_idx] = np.arange(len(te_idx), dtype=np.int64)
        for k in horizons:
            mk = arem >= k
            zt_k_all = z_te[g_to_te[ag[mk] + k]].astype(np.float64)
            compact_mu_t[k] = zt_k_all.mean(axis=0, keepdims=True)

    chunk = 64 if view.kind == "dino_wm" else 512
    for s in range(0, n_anc, chunk):
        e_i = min(n_anc, s + chunk)
        gs = ag[s:e_i]
        rems = arem[s:e_i]
        act_b = torch.from_numpy(a_seq_all[s:e_i]).to(dev, non_blocking=True)

        if view.kind == "dino_wm":
            assert isinstance(model, DinoWM3DModel)
            tok_prev = data.tokens[gs - 1].to(dev, non_blocking=True)
            tok_0 = data.tokens[gs].to(dev, non_blocking=True)
            x_prev = view.encode_plan(tok_prev)
            x_0 = view.encode_plan(tok_0)
            dx_0 = x_0 - x_prev
            with torch.amp.autocast("cuda", enabled=dev.type == "cuda", dtype=torch.bfloat16):
                traj = model.rollout(x_0, act_b, dx_0=dx_0)  # (B, max_k, 256, 384)
            for k in horizons:
                valid = rems >= k
                if not np.any(valid):
                    continue
                v_t = torch.from_numpy(valid).to(dev)
                zp = traj[v_t, k - 1].float()  # (Bv, 256, 384)
                tok_tk = data.tokens[gs[valid] + k].to(dev, non_blocking=True)
                zt = view.encode_plan(tok_tk).float()
                mu = dino_mu_t[k].unsqueeze(0)
                zt_c, zp_c = (zt - mu).double(), (zp - mu).double()
                sum_var_t[k] += float(zt_c.pow(2).sum(dim=(1, 2)).sum().item())
                sum_mse_k[k] += float((zp.double() - zt.double()).pow(2).sum(dim=(1, 2)).sum().item())
                num = (zp_c * zt_c).sum(dim=(1, 2))
                den = torch.sqrt(zp_c.pow(2).sum(dim=(1, 2))) * torch.sqrt(zt_c.pow(2).sum(dim=(1, 2))) + 1e-8
                sum_cos_k[k] += float((num / den).sum().item())
                cnt_k[k] += int(valid.sum())
                raw_k = zp * model.tok_std.float() + model.tok_mu.float()
                pred_probe_k[k].append(model.encode_probe_state(raw_k).cpu().numpy())
        else:
            z_prev = torch.from_numpy(z_te[g_to_te[gs - 1]]).to(dev, non_blocking=True).float()
            z_0 = torch.from_numpy(z_te[g_to_te[gs]]).to(dev, non_blocking=True).float()
            dz_0 = z_0 - z_prev
            if view.kind == "cf_jepa":
                assert isinstance(model, CFJEPA3DWorldModel)
                traj = model.rollout_ctrl(z_0, act_b, dz_c0=dz_0)
            else:
                traj = model.rollout(z_0, act_b, dz_0=dz_0)
            traj_np = traj.float().cpu().numpy()
            for k in horizons:
                valid = rems >= k
                if not np.any(valid):
                    continue
                zp = traj_np[valid, k - 1].astype(np.float64)
                zt = z_te[g_to_te[gs[valid] + k]].astype(np.float64)
                mu = compact_mu_t[k]
                zt_c, zp_c = zt - mu, zp - mu
                sum_var_t[k] += float(np.sum(zt_c ** 2))
                sum_mse_k[k] += float(np.sum((zp - zt) ** 2))
                num = np.sum(zp_c * zt_c, axis=-1)
                den = np.linalg.norm(zp_c, axis=-1) * np.linalg.norm(zt_c, axis=-1) + 1e-8
                sum_cos_k[k] += float(np.sum(num / den))
                cnt_k[k] += int(valid.sum())
                pred_probe_k[k].append(zp.astype(np.float32))

    # Score open-loop absolute R^2, anti-lazy-copy ΔR^2, constant-state null check, and grasp Δgrip
    const_null: Dict[str, Any] = {}
    for k in horizons:
        mk = arem >= k
        n_v = int(mk.sum())
        assert n_v == cnt_k[k] and n_v > 0
        out[f"rollout_n_pairs_k{k}"] = n_v
        out[f"rollout_rel_mse_k{k}"] = round(float(sum_mse_k[k] / (sum_var_t[k] + 1e-12)), 4)
        out[f"rollout_cos_k{k}"] = round(float(sum_cos_k[k] / float(n_v)), 4)

        zp_probe = np.concatenate(pred_probe_k[k], axis=0)
        pred_sk = predict_ridge_probe(dec_10d, zp_probe)
        true_s0 = s0_all[mk]
        true_sk = data.states_10d[ag[mk] + k]
        pred_s0 = p0_all[mk]

        # Absolute pose R^2(s_{t+k})
        out.update(_score_state_groups(true_sk, pred_sk, prefix=f"rollout_k{k}_abs_"))
        # Anti-lazy-copy displacement R^2_Δ(k): W_probe(ẑ_{t+k}) - W_probe(z_t) vs s_{t+k} - s_t
        pred_ds = pred_sk - pred_s0
        true_ds = true_sk - true_s0
        out.update(_score_state_groups(true_ds, pred_ds, prefix=f"rollout_k{k}_delta_"))

        # Constant-state null check (ẑ_{t+k} = z_t -> Δpred = 0 identically)
        const_null.update(_score_state_groups(true_sk, pred_s0, prefix=f"rollout_k{k}_abs_"))
        const_null.update(_score_state_groups(true_ds, np.zeros_like(true_ds), prefix=f"rollout_k{k}_delta_"))
        assert const_null[f"rollout_k{k}_delta_xyz_r2"] <= 1e-4, "Constant-state null ΔR² must be <= 0!"

        # Rare-event grasp/release Δgrip on |g_{t+k} - g_t| > 0.10
        if k in (5, 10):
            gm = np.abs(true_ds[:, 9]) > 0.10
            out[f"grasp_event_delta_grip_r2_k{k}"] = (
                r2_homogeneous(true_ds[gm, 9:10], pred_ds[gm, 9:10]) if int(gm.sum()) >= 5 else float("nan")
            )
            out[f"grasp_event_delta_grip_n_k{k}"] = int(gm.sum())
            const_null[f"grasp_event_delta_grip_r2_k{k}"] = (
                r2_homogeneous(true_ds[gm, 9:10], np.zeros((int(gm.sum()), 1), dtype=np.float64))
                if int(gm.sum()) >= 5
                else float("nan")
            )

    out["constant_state_null"] = const_null
    return out
