"""Offline play trajectory collector with parallel MuJoCo workers + Frozen DINOv2 caching.

Collects unlabeled `(tokens_bf16, actions, episode_ids, step_ids, dones,
clip_ids, read_only_gt_states)` datasets in `/tmp/vit_fcg_cache/datasets/` for:
- `pointmaze_medium`: BFS-waypoint + noisy exploratory play covering all corridors
- `cube_single`:      OGBench `CubeMarkovOracle` + free-space arm exploration (rare-contact)
- `cube_double`:      OGBench `CubeMarkovOracle` + free-space arm exploration (rare-contact)
- `scene`:            OGBench `{Cube,Button,Drawer,Window}MarkovOracle` + exploration (rare-contact)

Anti-reward-hacking contract:
- Stored observations are STRICTLY frozen DINOv2 `(N, 256, 384)` bf16 patch tokens
  extracted from `224x224` RGB images (opaque arm, hidden goal markers).
- `read_only_gt_states` is saved strictly for post-hoc linear probes and contact
  diagnostics — NEVER fed to models during training or MPC evaluation.
- Hard guard forbids collecting offline training data on the held-out `test` DAVIS split.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
from ogbench.manipspace.oracles.markov.button_markov import ButtonMarkovOracle
from ogbench.manipspace.oracles.markov.cube_markov import CubeMarkovOracle
from ogbench.manipspace.oracles.markov.drawer_markov import DrawerMarkovOracle
from ogbench.manipspace.oracles.markov.window_markov import WindowMarkovOracle

from src.backbone import FrozenDINOv2
from src.davis_loader import DEFAULT_DAVIS_ROOT
from src.envs_3d import ENV_NAMES, ManipSpace3DWrapper, PointMazeMediumWrapper, make_env

DEFAULT_DATASET_DIR = "/tmp/vit_fcg_cache/datasets"


class _FreeSpaceArmWanderPolicy:
    """Smooth free-space 3D UR5e arm wandering above tabletop (creates realistic occlusion & rare-contact)."""

    def __init__(
        self,
        env: ManipSpace3DWrapper,
        rng: np.random.Generator,
        max_steps: int = 45,
        num_waypoints: int = 2,
    ) -> None:
        self._env = env
        self._rng = rng
        self._max_steps = int(max_steps)
        self._num_waypoints = int(num_waypoints)
        self._step = 0
        self._wp_idx = 0
        self._done = False
        self._target_pos = np.zeros(3)
        self._target_yaw = 0.0
        self._target_grip = -1.0

    @property
    def done(self) -> bool:
        return self._done

    def _sample_waypoint(self) -> None:
        bounds = self._env._u._arm_sampling_bounds.copy()
        bounds[0, 2] = max(bounds[0, 2], 0.14)
        self._target_pos = self._rng.uniform(bounds[0], bounds[1])
        self._target_yaw = float(self._rng.uniform(-np.pi, np.pi))
        self._target_grip = float(self._rng.choice([-1.0, 1.0]))

    def reset(self) -> None:
        self._step = 0
        self._wp_idx = 0
        self._done = False
        self._sample_waypoint()

    def select_action(self, oracle_info: Dict[str, Any]) -> np.ndarray:
        eff_pos = oracle_info["proprio/effector_pos"]
        eff_yaw = float(oracle_info["proprio/effector_yaw"][0])
        diff = self._target_pos - eff_pos
        dist = float(np.linalg.norm(diff))
        action = np.zeros(5, dtype=np.float32)
        if dist > 1e-6:
            step_vec = diff * 5.0
            norm = float(np.linalg.norm(step_vec))
            if norm < 0.35:
                step_vec = step_vec / (norm + 1e-6) * 0.35
            action[:3] = step_vec
        yaw_diff = np.arctan2(np.sin(self._target_yaw - eff_yaw), np.cos(self._target_yaw - eff_yaw))
        action[3] = float(yaw_diff * 2.5)
        action[4] = self._target_grip

        self._step += 1
        if dist <= 0.04:
            self._wp_idx += 1
            if self._wp_idx >= self._num_waypoints:
                self._done = True
            else:
                self._sample_waypoint()
        if self._step >= self._max_steps:
            self._done = True
        return np.clip(action, -1.0, 1.0)


class _PointMazePlayPolicy:
    """BFS-waypoint + noisy exploratory play policy visiting all corridors cleanly."""

    def __init__(
        self,
        env: PointMazeMediumWrapper,
        rng: np.random.Generator,
        action_noise: float = 0.18,
        p_random: float = 0.08,
        waypoint_timeout: int = 110,
    ) -> None:
        self._env = env
        self._rng = rng
        self._action_noise = float(action_noise)
        self._p_random = float(p_random)
        self._waypoint_timeout = int(waypoint_timeout)
        self._waypoint_xy = np.zeros(2, dtype=np.float64)
        self._wp_steps = 0
        self._last_check_xy = np.zeros(2, dtype=np.float64)

    def _pick_new_waypoint(self) -> None:
        cur_xy = self._env._u.get_xy()
        cur_ij = self._env._u.xy_to_ij(cur_xy)
        best_xy = None
        best_d = -1
        for _ in range(30):
            cand = self._env.sample_valid_xy(rng=self._rng, margin=0.85)
            cand_ij = self._env._u.xy_to_ij(cand)
            d = self._env.bfs_cell_distance(cur_ij, cand_ij)
            if d >= 5:
                best_xy = cand
                break
            if d > best_d:
                best_d = d
                best_xy = cand
        self._waypoint_xy = best_xy if best_xy is not None else self._env.sample_valid_xy(rng=self._rng)
        self._wp_steps = 0
        self._last_check_xy = cur_xy.copy()

    def reset(self) -> None:
        self._pick_new_waypoint()

    def select_action(self) -> np.ndarray:
        cur_xy = self._env._u.get_xy()
        dist_wp = float(np.linalg.norm(self._waypoint_xy - cur_xy))
        stuck = (
            self._wp_steps > 0
            and (self._wp_steps % 16 == 0)
            and float(np.linalg.norm(cur_xy - self._last_check_xy)) < 0.35
        )
        if self._wp_steps % 16 == 0:
            self._last_check_xy = cur_xy.copy()

        if dist_wp <= 1.2 or self._wp_steps >= self._waypoint_timeout or stuck:
            self._pick_new_waypoint()

        cur_ij = self._env._u.xy_to_ij(cur_xy)
        wp_ij = self._env._u.xy_to_ij(self._waypoint_xy)
        if cur_ij == wp_ij:
            target_xy = self._waypoint_xy
        else:
            target_xy = self._env.get_oracle_subgoal(self._waypoint_xy)

        if self._rng.uniform() < self._p_random:
            action = self._rng.uniform(-1.0, 1.0, size=2)
        else:
            direction = target_xy - cur_xy
            norm = float(np.linalg.norm(direction))
            if norm > 1e-6:
                direction = direction / norm
            speed = float(self._rng.uniform(0.75, 1.0))
            action = direction * speed + self._rng.normal(0.0, self._action_noise, size=2)

        self._wp_steps += 1
        return np.clip(action, -1.0, 1.0).astype(np.float32)


def _is_manip_state_healthy(env: ManipSpace3DWrapper) -> bool:
    """Guard against rare MuJoCo contact-instability ejections in Scene data collection."""
    ws_lo = env._u._workspace_bounds[0] - 0.18
    ws_hi = env._u._workspace_bounds[1] + 0.18
    for i in range(env._u._num_cubes):
        pos = env._u._data.joint(f"object_joint_{i}").qpos[:3]
        if not np.all(np.isfinite(pos)) or np.any(pos < ws_lo) or np.any(pos > ws_hi):
            return False
    return True


def _rollout_one_episode(
    env: Any,
    env_name: str,
    ep_idx: int,
    episode_len: int,
    ep_seed: int,
    action_noise: float,
    p_random_action: float,
    max_subtask_steps: int = 80,
    max_retries: int = 8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Collect a single episode of (frames_u8, actions_f32, clip_ids_i32, gt_f32, retries)."""
    rng = np.random.default_rng(ep_seed)

    if env_name == "pointmaze_medium":
        maze_policy = _PointMazePlayPolicy(
            env=env,
            rng=rng,
            action_noise=action_noise,
            p_random=p_random_action,
        )
    elif env_name in ("cube_single", "cube_double"):
        cube_oracle = CubeMarkovOracle(env=env._env, min_norm=0.4)
        if env_name == "cube_single":
            p_wander = 0.72
            wander_policy = _FreeSpaceArmWanderPolicy(env=env, rng=rng, max_steps=65, num_waypoints=4)
        else:
            p_wander = 0.45
            wander_policy = _FreeSpaceArmWanderPolicy(env=env, rng=rng, max_steps=40, num_waypoints=2)
    else:
        scene_oracles = {
            "cube": CubeMarkovOracle(env=env._env, min_norm=0.4),
            "button": ButtonMarkovOracle(env=env._env, min_norm=0.4),
            "drawer": DrawerMarkovOracle(env=env._env, min_norm=0.4),
            "window": WindowMarkovOracle(env=env._env, min_norm=0.4),
        }
        p_wander = 0.20
        wander_policy = _FreeSpaceArmWanderPolicy(env=env, rng=rng, max_steps=25, num_waypoints=1)

    for attempt in range(max_retries):
        sub_seed = int(rng.integers(0, 2**31 - 1))
        obs, info = env.reset(seed=sub_seed)
        subtask_steps = 0

        if env_name == "pointmaze_medium":
            # Stratified start cell across free cells for uniform full-maze coverage
            cell = env._free_cells[(ep_idx * 3 + attempt) % len(env._free_cells)]
            cx, cy = env._u.ij_to_xy(cell)
            init_xy = np.array(
                [cx + rng.uniform(-0.8, 0.8), cy + rng.uniform(-0.8, 0.8)], dtype=np.float64
            )
            if not env.is_valid_xy(init_xy, margin=0.85):
                init_xy = np.array([cx, cy], dtype=np.float64)
            goal_xy = env.sample_valid_xy(rng=rng, margin=0.85)
            obs, info = env.set_task_xy(init_xy, goal_xy, resample_video=False)
            maze_policy.reset()
        elif env_name in ("cube_single", "cube_double"):
            in_wander = bool(rng.uniform() < p_wander)
            if in_wander:
                wander_policy.reset()
            else:
                cube_oracle.reset(obs, env.get_oracle_info())
        else:
            in_wander = bool(rng.uniform() < p_wander)
            if in_wander:
                wander_policy.reset()
            else:
                oinfo = env.get_oracle_info()
                scene_oracles[oinfo["privileged/target_task"]].reset(obs, oinfo)

        ep_frames = np.empty((episode_len + 1, 224, 224, 3), dtype=np.uint8)
        ep_actions = np.zeros((episode_len + 1, env.action_dim), dtype=np.float32)
        ep_clip_ids = np.empty((episode_len + 1,), dtype=np.int32)
        ep_gt = np.empty((episode_len + 1, len(env.gt_state_names)), dtype=np.float32)

        ep_frames[0] = obs
        ep_clip_ids[0] = info["clip_id"]
        ep_gt[0] = env.get_gt_state_vector()

        healthy = True
        for t in range(episode_len):
            if env_name == "pointmaze_medium":
                action = maze_policy.select_action()
            elif env_name in ("cube_single", "cube_double"):
                oinfo = env.get_oracle_info()
                if in_wander:
                    action = wander_policy.select_action(oinfo)
                else:
                    action = cube_oracle.select_action(obs, oinfo)
                if rng.uniform() < p_random_action:
                    action = rng.uniform(-1.0, 1.0, size=5)
                else:
                    action = action + rng.normal(0.0, action_noise, size=5)
                action = np.clip(action, -1.0, 1.0).astype(np.float32)
            else:
                oinfo = env.get_oracle_info()
                if in_wander:
                    action = wander_policy.select_action(oinfo)
                else:
                    cur_task = oinfo["privileged/target_task"]
                    action = scene_oracles[cur_task].select_action(obs, oinfo)
                if rng.uniform() < p_random_action:
                    action = rng.uniform(-1.0, 1.0, size=5)
                else:
                    action = action + rng.normal(0.0, action_noise, size=5)
                action = np.clip(action, -1.0, 1.0).astype(np.float32)

            ep_actions[t] = action
            obs, _, _, _, info = env.step(action)
            subtask_steps += 1

            if env_name != "pointmaze_medium" and not _is_manip_state_healthy(env):
                healthy = False
                break

            ep_frames[t + 1] = obs
            ep_clip_ids[t + 1] = info["clip_id"]
            ep_gt[t + 1] = env.get_gt_state_vector()

            if env_name in ("cube_single", "cube_double"):
                if in_wander and (wander_policy.done or subtask_steps >= max_subtask_steps):
                    in_wander = bool(rng.uniform() < p_wander * 0.5)
                    subtask_steps = 0
                    if in_wander:
                        wander_policy.reset()
                    else:
                        env.set_new_target()
                        cube_oracle.reset(obs, env.get_oracle_info())
                elif (not in_wander) and (cube_oracle.done or subtask_steps >= max_subtask_steps):
                    in_wander = bool(rng.uniform() < p_wander)
                    subtask_steps = 0
                    if in_wander:
                        wander_policy.reset()
                    else:
                        env.set_new_target()
                        cube_oracle.reset(obs, env.get_oracle_info())
            elif env_name == "scene":
                if in_wander and (wander_policy.done or subtask_steps >= max_subtask_steps):
                    in_wander = False
                    subtask_steps = 0
                    env.set_new_target()
                    oinfo = env.get_oracle_info()
                    scene_oracles[oinfo["privileged/target_task"]].reset(obs, oinfo)
                elif not in_wander:
                    oinfo = env.get_oracle_info()
                    cur_task = oinfo["privileged/target_task"]
                    if scene_oracles[cur_task].done or subtask_steps >= max_subtask_steps:
                        in_wander = bool(rng.uniform() < p_wander)
                        subtask_steps = 0
                        if in_wander:
                            wander_policy.reset()
                        else:
                            env.set_new_target()
                            oinfo = env.get_oracle_info()
                            scene_oracles[oinfo["privileged/target_task"]].reset(obs, oinfo)

        if healthy:
            return ep_frames, ep_actions, ep_clip_ids, ep_gt, attempt

    raise RuntimeError(f"Exceeded instability retry budget ({max_retries}) on {env_name} ep {ep_idx}")


# --- Persistent per-worker env state for spawn multiprocessing ---
_WORKER_ENV: Optional[Any] = None
_WORKER_ENV_NAME: str = ""


def _worker_init(env_name: str, distractor: str, davis_root: str) -> None:
    global _WORKER_ENV, _WORKER_ENV_NAME
    os.environ.setdefault("MUJOCO_GL", "egl")
    _WORKER_ENV_NAME = env_name
    mode = "data_collection" if env_name != "pointmaze_medium" else "task"
    _WORKER_ENV = make_env(
        env_name=env_name,
        distractor=distractor,
        davis_root=davis_root,
        mode=mode,
        terminate_at_goal=False,
        seed=0,
    )


def _worker_run_episode(args: Tuple[int, int, int, float, float]):
    ep_idx, episode_len, ep_seed, action_noise, p_random_action = args
    return _rollout_one_episode(
        env=_WORKER_ENV,
        env_name=_WORKER_ENV_NAME,
        ep_idx=ep_idx,
        episode_len=episode_len,
        ep_seed=ep_seed,
        action_noise=action_noise,
        p_random_action=p_random_action,
    )


def compute_contact_and_coverage_stats(
    env_name: str,
    gt_states: np.ndarray,
    episode_ids: np.ndarray,
    env: Optional[Any] = None,
) -> Dict[str, float]:
    """Compute exact per-object motion/contact fractions (within-episode transitions)."""
    same_ep = episode_ids[:-1] == episode_ids[1:]
    diffs = gt_states[1:][same_ep] - gt_states[:-1][same_ep]
    n_trans = int(diffs.shape[0])
    stats: Dict[str, float] = {"num_transitions": float(n_trans)}
    if n_trans == 0:
        return stats

    if env_name == "pointmaze_medium":
        step_dist = np.linalg.norm(diffs[:, 0:2], axis=-1)
        stats["agent_move_frac"] = float(np.mean(step_dist > 0.02))
        stats["mean_step_dist"] = float(np.mean(step_dist))
        close_after = False
        if env is None:
            env = make_env("pointmaze_medium", distractor="none", seed=0)
            close_after = True
        try:
            visited = set()
            for xy in gt_states[:, 0:2]:
                ij = env._u.xy_to_ij((float(xy[0]), float(xy[1])))
                if (
                    0 <= ij[0] < env._u.maze_map.shape[0]
                    and 0 <= ij[1] < env._u.maze_map.shape[1]
                    and env._u.maze_map[ij[0], ij[1]] == 0
                ):
                    visited.add(ij)
            stats["visited_cells"] = float(len(visited))
            stats["total_free_cells"] = float(len(env._free_cells))
            stats["cell_coverage_frac"] = float(len(visited) / max(len(env._free_cells), 1))
        finally:
            if close_after:
                env.close()
        return stats

    eef_dist = np.linalg.norm(diffs[:, 0:3], axis=-1)
    stats["arm_move_frac"] = float(np.mean(eef_dist > 0.005))

    if env_name == "cube_single":
        c0 = np.linalg.norm(diffs[:, 5:8], axis=-1)
        stats["cube0_move_frac"] = float(np.mean(c0 > 0.003))
        stats["cube0_dormant_frac"] = float(1.0 - stats["cube0_move_frac"])
    elif env_name == "cube_double":
        c0 = np.linalg.norm(diffs[:, 5:8], axis=-1)
        c1 = np.linalg.norm(diffs[:, 8:11], axis=-1)
        stats["cube0_move_frac"] = float(np.mean(c0 > 0.003))
        stats["cube1_move_frac"] = float(np.mean(c1 > 0.003))
        stats["cube0_dormant_frac"] = float(1.0 - stats["cube0_move_frac"])
        stats["cube1_dormant_frac"] = float(1.0 - stats["cube1_move_frac"])
        stats["any_cube_move_frac"] = float(np.mean((c0 > 0.003) | (c1 > 0.003)))
    elif env_name == "scene":
        c0 = np.linalg.norm(diffs[:, 5:8], axis=-1)
        b0 = np.abs(diffs[:, 8])
        b1 = np.abs(diffs[:, 9])
        dr = np.abs(diffs[:, 10])
        wi = np.abs(diffs[:, 11])
        stats["cube0_move_frac"] = float(np.mean(c0 > 0.003))
        stats["button0_toggle_frac"] = float(np.mean(b0 > 0.5))
        stats["button1_toggle_frac"] = float(np.mean(b1 > 0.5))
        stats["button0_toggles"] = float(np.sum(b0 > 0.5))
        stats["button1_toggles"] = float(np.sum(b1 > 0.5))
        stats["drawer_move_frac"] = float(np.mean(dr > 0.002))
        stats["window_move_frac"] = float(np.mean(wi > 0.002))
        stats["any_object_move_frac"] = float(
            np.mean((c0 > 0.003) | (b0 > 0.5) | (b1 > 0.5) | (dr > 0.002) | (wi > 0.002))
        )
    return stats


def _encode_episode_x264rgb(frames_u8: np.ndarray, crf: int = 8) -> bytes:
    """Compress (T+1, 224, 224, 3) uint8 RGB episode via libx264rgb (cos_sim >= 0.998 in DINOv2 space)."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError("ffmpeg binary not found for compact_video storage!")
    t, h, w, c = frames_u8.shape
    assert (h, w, c) == (224, 224, 3) and frames_u8.dtype == np.uint8
    tmp_dir = "/dev/shm" if os.path.isdir("/dev/shm") else None
    with tempfile.NamedTemporaryFile(dir=tmp_dir, suffix=".mkv", delete=True) as tf:
        proc = subprocess.Popen(
            [
                ffmpeg_bin, "-y", "-loglevel", "error",
                "-f", "rawvideo", "-vcodec", "rawvideo",
                "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", "30",
                "-i", "-",
                "-c:v", "libx264rgb", "-preset", "fast", "-crf", str(int(crf)),
                tf.name,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        _, stderr = proc.communicate(np.ascontiguousarray(frames_u8).tobytes())
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg encode failed (rc={proc.returncode}): {stderr.decode('utf-8', 'ignore')}")
        with open(tf.name, "rb") as f:
            return f.read()


def _decode_episode_x264rgb(blob: bytes, n_frames: int) -> np.ndarray:
    """Decode compact libx264rgb MKV blob back to writable (n_frames, 224, 224, 3) uint8 RGB array."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        raise RuntimeError("ffmpeg binary not found for compact_video loading!")
    tmp_dir = "/dev/shm" if os.path.isdir("/dev/shm") else None
    with tempfile.NamedTemporaryFile(dir=tmp_dir, suffix=".mkv", delete=True) as tf:
        tf.write(blob)
        tf.flush()
        proc = subprocess.Popen(
            [
                ffmpeg_bin, "-loglevel", "error",
                "-i", tf.name,
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        raw, stderr = proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg decode failed (rc={proc.returncode}): {stderr.decode('utf-8', 'ignore')}")
        expected_bytes = n_frames * 224 * 224 * 3
        assert len(raw) == expected_bytes, f"Decoded bytes mismatch: {len(raw)} != {expected_bytes}"
        return np.frombuffer(raw, dtype=np.uint8).reshape(n_frames, 224, 224, 3).copy()


def load_offline_dataset(
    path: str | Path,
    backbone: Optional[FrozenDINOv2] = None,
    encode_batch_size: int = 128,
    decode_workers: int = 8,
    device: str = "cuda",
    verbose: bool = False,
) -> Dict[str, Any]:
    """Load an offline dataset (.pt), transparently decoding compact x264rgb blobs through FrozenDINOv2."""
    t0 = time.perf_counter()
    ds = torch.load(str(path), map_location="cpu", weights_only=False)
    if "tokens" in ds and ds["tokens"] is not None:
        return ds

    assert "video_blobs" in ds, f"Dataset {path} has neither 'tokens' nor 'video_blobs'!"
    blobs: List[bytes] = ds["video_blobs"]
    ep_len_p1 = int(ds["meta"]["episode_len"]) + 1
    own_bb = backbone is None
    if backbone is None:
        backbone = FrozenDINOv2(device=device, dtype=torch.bfloat16, local_files_only=True)

    try:
        token_chunks: List[torch.Tensor] = []
        with ThreadPoolExecutor(max_workers=max(1, int(decode_workers))) as ex:
            for ep_frames in ex.map(lambda b: _decode_episode_x264rgb(b, ep_len_p1), blobs):
                ep_toks = backbone.encode_images(ep_frames, batch_size=encode_batch_size, to_cpu=True)
                token_chunks.append(ep_toks)
        ds["tokens"] = torch.cat(token_chunks, dim=0)
        if verbose:
            dt = time.perf_counter() - t0
            print(
                f"[load] {Path(path).name}: decoded+encoded {ds['tokens'].shape[0]} frames "
                f"-> {tuple(ds['tokens'].shape)} bf16 in {dt:.2f}s",
                flush=True,
            )
        return ds
    finally:
        if own_bb:
            del backbone


def collect_offline_dataset(
    env_name: str,
    distractor: str = "train",
    num_episodes: int = 20,
    episode_len: int = 200,
    seed: int = 0,
    davis_root: str = DEFAULT_DAVIS_ROOT,
    out_path: Optional[str] = None,
    backbone: Optional[FrozenDINOv2] = None,
    encode_batch_size: int = 128,
    action_noise: float = 0.12,
    p_random_action: float = 0.05,
    num_workers: int = 8,
    compact_video: bool = False,
    video_crf: int = 8,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Collect offline unlabeled play trajectories and cache as FrozenDINOv2 tokens or compact x264rgb video."""
    assert env_name in ENV_NAMES, f"Unknown env_name '{env_name}'"
    assert distractor in ("none", "train", "val", "test"), f"Invalid distractor '{distractor}'"
    if distractor == "test":
        raise ValueError(
            "ANTI-LEAKAGE GUARD: Never collect offline training data on the strictly held-out 'test' DAVIS split!"
        )

    t_start = time.perf_counter()
    rng = np.random.default_rng(seed)
    ep_seeds = [int(rng.integers(0, 2**31 - 1)) for _ in range(num_episodes)]

    own_backbone = (not compact_video) and (backbone is None)
    if (not compact_video) and backbone is None:
        backbone = FrozenDINOv2(device="cuda", dtype=torch.bfloat16, local_files_only=True)

    # Probe gt_state_names cheaply without keeping extra renderers open
    gt_names_map = {
        "pointmaze_medium": ["agent_x", "agent_y", "agent_vx", "agent_vy"],
        "cube_single": [
            "eef_x", "eef_y", "eef_z", "eef_yaw", "gripper",
            "cube0_x", "cube0_y", "cube0_z",
        ],
        "cube_double": [
            "eef_x", "eef_y", "eef_z", "eef_yaw", "gripper",
            "cube0_x", "cube0_y", "cube0_z", "cube1_x", "cube1_y", "cube1_z",
        ],
        "scene": [
            "eef_x", "eef_y", "eef_z", "eef_yaw", "gripper",
            "cube0_x", "cube0_y", "cube0_z",
            "button0_state", "button1_state", "drawer_pos", "window_pos",
        ],
    }

    all_token_chunks: List[torch.Tensor] = []
    all_video_blobs: List[bytes] = []
    all_actions: List[np.ndarray] = []
    all_episode_ids: List[np.ndarray] = []
    all_step_ids: List[np.ndarray] = []
    all_dones: List[np.ndarray] = []
    all_clip_ids: List[np.ndarray] = []
    all_gt_states: List[np.ndarray] = []
    total_retries = 0

    eff_workers = min(max(1, int(num_workers)), num_episodes)
    tasks = [
        (ep_idx, episode_len, ep_seeds[ep_idx], action_noise, p_random_action)
        for ep_idx in range(num_episodes)
    ]

    try:
        if eff_workers == 1:
            mode = "data_collection" if env_name != "pointmaze_medium" else "task"
            env = make_env(
                env_name=env_name,
                distractor=distractor,
                davis_root=davis_root,
                mode=mode,
                terminate_at_goal=False,
                seed=seed,
            )
            try:
                for ep_idx, ep_len, ep_sd, a_noise, p_rand in tasks:
                    ep_frames, ep_actions, ep_clip_ids, ep_gt, rtr = _rollout_one_episode(
                        env, env_name, ep_idx, ep_len, ep_sd, a_noise, p_rand
                    )
                    total_retries += rtr
                    if compact_video:
                        all_video_blobs.append(_encode_episode_x264rgb(ep_frames, crf=video_crf))
                    else:
                        assert backbone is not None
                        ep_tokens = backbone.encode_images(ep_frames, batch_size=encode_batch_size, to_cpu=True)
                        all_token_chunks.append(ep_tokens)
                    all_actions.append(ep_actions)
                    all_episode_ids.append(np.full((ep_len + 1,), ep_idx, dtype=np.int32))
                    all_step_ids.append(np.arange(ep_len + 1, dtype=np.int32))
                    dones = np.zeros((ep_len + 1,), dtype=bool)
                    dones[-1] = True
                    all_dones.append(dones)
                    all_clip_ids.append(ep_clip_ids)
                    all_gt_states.append(ep_gt)
            finally:
                env.close()
        else:
            ctx = mp.get_context("spawn")
            with ctx.Pool(
                processes=eff_workers,
                initializer=_worker_init,
                initargs=(env_name, distractor, davis_root),
            ) as pool:
                for ep_idx, (ep_frames, ep_actions, ep_clip_ids, ep_gt, rtr) in enumerate(
                    pool.imap(_worker_run_episode, tasks, chunksize=1)
                ):
                    total_retries += rtr
                    if compact_video:
                        all_video_blobs.append(_encode_episode_x264rgb(ep_frames, crf=video_crf))
                    else:
                        assert backbone is not None
                        ep_tokens = backbone.encode_images(ep_frames, batch_size=encode_batch_size, to_cpu=True)
                        all_token_chunks.append(ep_tokens)
                    all_actions.append(ep_actions)
                    all_episode_ids.append(np.full((episode_len + 1,), ep_idx, dtype=np.int32))
                    all_step_ids.append(np.arange(episode_len + 1, dtype=np.int32))
                    dones = np.zeros((episode_len + 1,), dtype=bool)
                    dones[-1] = True
                    all_dones.append(dones)
                    all_clip_ids.append(ep_clip_ids)
                    all_gt_states.append(ep_gt)

        actions_np = np.concatenate(all_actions, axis=0)
        episode_ids_np = np.concatenate(all_episode_ids, axis=0)
        step_ids_np = np.concatenate(all_step_ids, axis=0)
        dones_np = np.concatenate(all_dones, axis=0)
        clip_ids_np = np.concatenate(all_clip_ids, axis=0)
        gt_states_np = np.concatenate(all_gt_states, axis=0)
        n_frames_tot = int(actions_np.shape[0])

        contact_stats = compute_contact_and_coverage_stats(
            env_name=env_name,
            gt_states=gt_states_np,
            episode_ids=episode_ids_np,
            env=None,
        )
        elapsed = time.perf_counter() - t_start

        dataset: Dict[str, Any] = {
            "env_name": env_name,
            "distractor": distractor,
            "actions": torch.from_numpy(actions_np),
            "episode_ids": torch.from_numpy(episode_ids_np),
            "step_ids": torch.from_numpy(step_ids_np),
            "dones": torch.from_numpy(dones_np),
            "clip_ids": torch.from_numpy(clip_ids_np),
            "read_only_gt_states": torch.from_numpy(gt_states_np),
            "gt_state_names": list(gt_names_map[env_name]),
            "contact_stats": contact_stats,
            "meta": {
                "num_episodes": num_episodes,
                "episode_len": episode_len,
                "num_frames": n_frames_tot,
                "seed": seed,
                "num_workers": eff_workers,
                "elapsed_sec": round(elapsed, 2),
                "fps": round(n_frames_tot / max(elapsed, 1e-6), 1),
                "retries": total_retries,
                "storage_format": f"x264rgb_crf{video_crf}" if compact_video else "dinov2_bf16",
            },
        }
        if compact_video:
            dataset["video_blobs"] = all_video_blobs
            dataset["video_crf"] = int(video_crf)
        else:
            dataset["tokens"] = torch.cat(all_token_chunks, dim=0)

        if out_path is not None:
            out_file = Path(out_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            tmp_file = out_file.with_suffix(out_file.suffix + ".tmp")
            torch.save(dataset, tmp_file)
            os.replace(tmp_file, out_file)

        if verbose:
            print(
                f"[collect] {env_name} ({distractor}): N={n_frames_tot} frames "
                f"({num_episodes} eps x {episode_len} steps, w={eff_workers}, fmt={dataset['meta']['storage_format']}) "
                f"in {elapsed:.1f}s ({dataset['meta']['fps']:.1f} fps) | stats={contact_stats}"
            )

        return dataset
    finally:
        if own_backbone and backbone is not None:
            del backbone


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Collect offline Distracting OGBench-3D DINOv2 play dataset.")
    parser.add_argument("--env", required=True, choices=list(ENV_NAMES))
    parser.add_argument("--distractor", default="train", choices=["none", "train", "val"])
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--episode-len", type=int, default=200)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    out_path = args.out or os.path.join(
        DEFAULT_DATASET_DIR, f"{args.env}_{args.distractor}_ep{args.episodes}_L{args.episode_len}_s{args.seed}.pt"
    )
    collect_offline_dataset(
        env_name=args.env,
        distractor=args.distractor,
        num_episodes=args.episodes,
        episode_len=args.episode_len,
        seed=args.seed,
        num_workers=args.workers,
        out_path=out_path,
        verbose=True,
    )
