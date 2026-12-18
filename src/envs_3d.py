"""Clean, un-hackable 224x224 Distracting OGBench-3D + DAVIS-2017 MuJoCo wrappers.

Supported environments:
- `pointmaze_medium` (`pointmaze-medium-v0`)
- `cube_single`      (`visual-cube-single-v0`)
- `cube_double`      (`visual-cube-double-v0`)
- `scene`            (`visual-scene-v0`)

Anti-reward-hacking invariants enforced by construction:
1. Observations are STRICTLY `(224, 224, 3)` uint8 RGB images — zero proprioception,
   zero object coordinates, zero segmentation masks ever leaked to models.
2. Manipulation environments strictly use `pixel_transparent_arm=False` (opaque 3D
   UR5e + Robotiq arm) and `visualize_info=False` (no target ghosts, no color hints).
3. `pointmaze_medium` completely hides the pink `target` geom (alpha=0, material
   alpha=0, size=1e-6, z=-100m) during both live and goal renders.
4. Manipulation goal images use `render_neutral_arm_goal(...)` placing the UR5e arm
   in a fixed deterministic neutral home pose well above/away from all objects
   (zero arm-to-object correlation).
5. All DAVIS-2017 goal images render over an INDEPENDENT, DIFFERENT clip from the
   same split (`exclude_clip=live_clip`), with strict train/val/test disjointness.
6. Success metrics use OGBench's exact unmodified physical checks (`compute_success`
   / `_compute_successes`). Read-only GT states for post-hoc linear probes are
   exposed strictly via `get_gt_state()` / `get_gt_state_vector()`.
"""

from __future__ import annotations

import os
from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")

import gymnasium as gym
import mujoco
import numpy as np
import ogbench  # noqa: F401 - registers OGBench gymnasium envs
from ogbench.manipspace import lie

from src.davis_loader import (
    DEFAULT_DAVIS_ROOT,
    ClipPlaybackSpec,
    DAVISVideoBank,
    get_davis_bank,
)

ENV_NAMES = ("pointmaze_medium", "cube_single", "cube_double", "scene")
VALID_DISTRACTORS = ("none", "train", "val", "test")

# Fixed neutral home end-effector pose well above/behind tabletop workspace
# (centered in Y, tucked toward base in X, high in Z) so it NEVER occludes
# cubes/buttons/drawer/window and gives ZERO hint about target locations.
NEUTRAL_HOME_EFF_POS = np.array([0.24, 0.0, 0.35], dtype=np.float64)

_MJ_STATE_SPEC = int(mujoco.mjtState.mjSTATE_INTEGRATION)
_MJ_OBJ_GEOM = int(mujoco.mjtObj.mjOBJ_GEOM)


def _snapshot_mujoco_state(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Capture the complete MuJoCo integration state (qpos, qvel, act, ctrl, mocap, eq_active, warmstart)."""
    n = mujoco.mj_stateSize(model, _MJ_STATE_SPEC)
    buf = np.empty(n, dtype=np.float64)
    mujoco.mj_getState(model, data, buf, _MJ_STATE_SPEC)
    return buf


def _restore_mujoco_state(model: mujoco.MjModel, data: mujoco.MjData, buf: np.ndarray) -> None:
    """Restore the complete MuJoCo integration state bit-for-bit including derived kinematics & warmstart."""
    mujoco.mj_setState(model, data, buf, _MJ_STATE_SPEC)
    mujoco.mj_forward(model, data)
    # Re-apply exact integration state so qacc_warmstart is bit-identical to pre-snapshot.
    mujoco.mj_setState(model, data, buf, _MJ_STATE_SPEC)


class BaseDistracting3DEnv:
    """Common interface for all 4 Distracting OGBench-3D wrappers."""

    env_name: str
    action_dim: int
    gt_state_names: List[str]

    def __init__(
        self,
        distractor: str = "none",
        davis_root: str = DEFAULT_DAVIS_ROOT,
        davis_jitter: bool = True,
        seed: int = 0,
    ) -> None:
        if distractor not in VALID_DISTRACTORS:
            raise ValueError(f"distractor must be one of {VALID_DISTRACTORS}, got '{distractor}'")
        self.distractor = distractor
        self.davis_root = davis_root
        self.davis_jitter = davis_jitter
        self._davis_bank: Optional[DAVISVideoBank] = (
            get_davis_bank(davis_root) if distractor != "none" else None
        )
        self._rng = np.random.default_rng(seed)
        self._current_spec: Optional[ClipPlaybackSpec] = None
        self._step_count: int = 0

    def _ensure_bank(self) -> DAVISVideoBank:
        if self._davis_bank is None:
            self._davis_bank = get_davis_bank(self.davis_root)
        return self._davis_bank

    @property
    def current_clip_name(self) -> Optional[str]:
        return None if self._current_spec is None else self._current_spec.clip_name

    @property
    def current_clip_id(self) -> int:
        return -1 if self._current_spec is None else self._current_spec.clip_id

    def _sample_episode_video(self, rng: Optional[np.random.Generator] = None) -> None:
        if self.distractor == "none":
            self._current_spec = None
            return
        bank = self._ensure_bank()
        r = self._rng if rng is None else rng
        self._current_spec = bank.sample_playback(
            split=self.distractor,
            rng=r,
            exclude_clip=None,
            jitter=self.davis_jitter,
        )

    def _composite_davis(
        self,
        rgb: np.ndarray,
        bg_mask: np.ndarray,
        spec: Optional[ClipPlaybackSpec],
        step: int,
    ) -> np.ndarray:
        if spec is None:
            return rgb
        bank = self._ensure_bank()
        bg = bank.get_frame(spec, step)
        out = rgb.copy()
        out[bg_mask] = bg[bg_mask]
        return out

    def _public_info(self, success: float) -> Dict[str, Any]:
        """Minimal leak-free info dict returned by public reset()/step()."""
        return {
            "success": float(success),
            "clip_id": self.current_clip_id,
            "clip_name": self.current_clip_name,
            "step": self._step_count,
        }


class PointMazeMediumWrapper(BaseDistracting3DEnv):
    """224x224 Distracting PointMaze-Medium wrapper with hidden goal marker."""

    env_name = "pointmaze_medium"
    action_dim = 2
    gt_state_names = ["agent_x", "agent_y", "agent_vx", "agent_vy"]

    def __init__(
        self,
        distractor: str = "none",
        davis_root: str = DEFAULT_DAVIS_ROOT,
        davis_jitter: bool = True,
        terminate_at_goal: bool = False,
        add_noise_to_goal: bool = True,
        seed: int = 0,
    ) -> None:
        super().__init__(
            distractor=distractor,
            davis_root=davis_root,
            davis_jitter=davis_jitter,
            seed=seed,
        )
        self._env = gym.make(
            "pointmaze-medium-v0",
            width=224,
            height=224,
            ob_type="states",
            terminate_at_goal=terminate_at_goal,
            add_noise_to_goal=add_noise_to_goal,
        )
        self._u = self._env.unwrapped
        self.action_space = self._env.action_space
        self.observation_space = gym.spaces.Box(low=0, high=255, shape=(224, 224, 3), dtype=np.uint8)
        self.official_goal_tol: float = float(self._u._goal_tol)  # 1.0 in ogbench/locomaze/maze.py

        self._floor_geom_id = int(mujoco.mj_name2id(self._u.model, _MJ_OBJ_GEOM, "floor"))
        self._target_geom_id = int(mujoco.mj_name2id(self._u.model, _MJ_OBJ_GEOM, "target"))
        self._point_geom_id = int(mujoco.mj_name2id(self._u.model, _MJ_OBJ_GEOM, "pointbody"))
        assert self._floor_geom_id >= 0, "Failed to resolve PointMaze 'floor' geom ID!"
        assert self._target_geom_id >= 0, "Failed to resolve PointMaze 'target' geom ID!"
        assert self._point_geom_id >= 0, "Failed to resolve PointMaze 'pointbody' geom ID!"

        self._scene_option = mujoco.MjvOption()
        self._scene_option.sitegroup[:] = 0  # never render debug sites
        self._scene_option.geomgroup[5] = 0  # scene-graph exclusion for target geoms

        self._hide_target_geom()

        self._renderer = mujoco.Renderer(self._u.model, height=224, width=224)
        self._goal_data = mujoco.MjData(self._u.model)

        self._last_oracle_info: Dict[str, Any] = {}
        self._free_cells: List[Tuple[int, int]] = [
            (int(i), int(j))
            for i in range(self._u.maze_map.shape[0])
            for j in range(self._u.maze_map.shape[1])
            if self._u.maze_map[i, j] == 0
        ]

    def _hide_target_geom(self) -> None:
        """Completely and irreversibly hide the pink target marker from scene graph & rendering."""
        self._u.model.geom_group[self._target_geom_id] = 5
        self._scene_option.geomgroup[5] = 0
        self._scene_option.sitegroup[:] = 0
        self._u.model.geom_rgba[self._target_geom_id, 3] = 0.0
        mat_id = int(self._u.model.geom_matid[self._target_geom_id])
        if mat_id >= 0:
            self._u.model.mat_rgba[mat_id, 3] = 0.0
        self._u.model.geom_size[self._target_geom_id] = 1e-6
        self._u.model.geom_pos[self._target_geom_id] = np.array([0.0, 0.0, -100.0])
        mujoco.mj_kinematics(self._u.model, self._u.data)

    def _compute_bg_mask(self, seg: np.ndarray) -> np.ndarray:
        obj_ids = seg[:, :, 0]
        obj_types = seg[:, :, 1]
        is_geom = obj_types == _MJ_OBJ_GEOM
        assert not np.any(is_geom & (obj_ids == self._target_geom_id)), (
            "LEAK: target geom rendered in segmentation!"
        )
        return (obj_ids == -1) | (is_geom & (obj_ids == self._floor_geom_id))

    def _render_rgb_and_bgmask(
        self, need_mask: bool, data: Optional[mujoco.MjData] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        render_data = self._u.data if data is None else data
        if data is None:
            self._hide_target_geom()
        self._renderer.disable_segmentation_rendering()
        self._renderer.update_scene(
            render_data, camera=self._u.custom_camera, scene_option=self._scene_option
        )
        rgb = self._renderer.render().copy()
        if not need_mask:
            return rgb, None
        self._renderer.enable_segmentation_rendering()
        self._renderer.update_scene(
            render_data, camera=self._u.custom_camera, scene_option=self._scene_option
        )
        seg = self._renderer.render()
        self._renderer.disable_segmentation_rendering()
        bg_mask = self._compute_bg_mask(seg)
        return rgb, bg_mask

    def render_segmentation(self) -> Tuple[np.ndarray, np.ndarray]:
        """Read-only segmentation & background-mask renderer for audit verification."""
        self._hide_target_geom()
        self._renderer.enable_segmentation_rendering()
        self._renderer.update_scene(
            self._u.data, camera=self._u.custom_camera, scene_option=self._scene_option
        )
        seg = self._renderer.render().copy()
        self._renderer.disable_segmentation_rendering()
        bg_mask = self._compute_bg_mask(seg)
        return seg, bg_mask

    def render_current(self) -> np.ndarray:
        need_mask = self._current_spec is not None
        rgb, bg_mask = self._render_rgb_and_bgmask(need_mask=need_mask)
        if need_mask:
            rgb = self._composite_davis(rgb, bg_mask, self._current_spec, self._step_count)
        return rgb

    def render_with_video(
        self,
        video_split: str,
        exclude_clip: Optional[str] = None,
        rng: Optional[np.random.Generator] = None,
        step: int = 0,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Render the CURRENT physical state over a freshly sampled DAVIS clip (for cross-video invariance probes)."""
        if video_split not in VALID_DISTRACTORS:
            raise ValueError(f"Invalid video_split '{video_split}'")
        need_mask = video_split != "none"
        rgb, bg_mask = self._render_rgb_and_bgmask(need_mask=need_mask)
        spec: Optional[ClipPlaybackSpec] = None
        if need_mask:
            excl = self.current_clip_name if exclude_clip is None else exclude_clip
            bank = self._ensure_bank()
            r = self._rng if rng is None else rng
            spec = bank.sample_playback(
                split=video_split, rng=r, exclude_clip=excl, jitter=self.davis_jitter
            )
            rgb = self._composite_davis(rgb, bg_mask, spec, step=step)
        return rgb, {
            "clip_name": None if spec is None else spec.clip_name,
            "clip_id": -1 if spec is None else spec.clip_id,
            "video_split": video_split,
        }

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        _, raw_info = self._env.reset(seed=seed, options=options)
        self._hide_target_geom()
        mujoco.mj_forward(self._u.model, self._u.data)

        self._step_count = 0
        self._sample_episode_video()
        self._last_oracle_info = dict(raw_info)
        obs = self.render_current()
        success = float(self._u.compute_success())
        return obs, self._public_info(success)

    def set_task_xy(
        self,
        init_xy: Sequence[float],
        goal_xy: Sequence[float],
        resample_video: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Place agent at init_xy and set physical goal_xy without leaking target geom."""
        init_xy_arr = np.asarray(init_xy, dtype=np.float64)
        goal_xy_arr = np.asarray(goal_xy, dtype=np.float64)
        self._u.set_goal(goal_xy=goal_xy_arr)
        self._hide_target_geom()
        self._u.set_xy(init_xy_arr)
        self._u.data.qvel[:] = 0.0
        mujoco.mj_forward(self._u.model, self._u.data)
        self._step_count = 0
        if resample_video:
            self._sample_episode_video()
        obs = self.render_current()
        return obs, self._public_info(float(self._u.compute_success()))

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        _, reward, terminated, truncated, raw_info = self._env.step(action)
        self._step_count += 1
        self._last_oracle_info = dict(raw_info)
        obs = self.render_current()
        # Unmodified official OGBench success check (||xy - cur_goal_xy|| <= 1.0)
        success = float(raw_info["success"])
        return obs, float(reward), bool(terminated), bool(truncated), self._public_info(success)

    def render_goal_image(
        self,
        goal_xy: Optional[Sequence[float]] = None,
        video_split: Optional[str] = None,
        exclude_clip: Optional[str] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Render the agent ball at `goal_xy` over an INDEPENDENT different DAVIS clip."""
        target_xy = self._u.cur_goal_xy.copy() if goal_xy is None else np.asarray(goal_xy, dtype=np.float64)
        split = self.distractor if video_split is None else video_split
        if split not in VALID_DISTRACTORS:
            raise ValueError(f"Invalid video_split '{split}'")

        # Render strictly on dedicated scratch MjData so live self._u.data is NEVER mutated by a single byte.
        saved_state = _snapshot_mujoco_state(self._u.model, self._u.data)
        try:
            mujoco.mj_resetData(self._u.model, self._goal_data)
            self._goal_data.qpos[:2] = target_xy
            self._goal_data.qvel[:] = 0.0
            mujoco.mj_forward(self._u.model, self._goal_data)

            need_mask = split != "none"
            rgb, bg_mask = self._render_rgb_and_bgmask(need_mask=need_mask, data=self._goal_data)
            goal_spec: Optional[ClipPlaybackSpec] = None
            if need_mask:
                excl = self.current_clip_name if exclude_clip is None else exclude_clip
                bank = self._ensure_bank()
                r = self._rng if rng is None else rng
                goal_spec = bank.sample_playback(
                    split=split,
                    rng=r,
                    exclude_clip=excl,
                    jitter=self.davis_jitter,
                )
                assert excl is None or goal_spec.clip_name != excl, (
                    f"Cross-video violation: goal clip '{goal_spec.clip_name}' == live clip '{excl}'"
                )
                rgb = self._composite_davis(rgb, bg_mask, goal_spec, step=0)
        finally:
            assert np.array_equal(saved_state, _snapshot_mujoco_state(self._u.model, self._u.data)), (
                "Live PointMaze integration state unexpectedly changed during render_goal_image!"
            )

        goal_meta = {
            "goal_xy": target_xy.astype(np.float32),
            "goal_clip_name": None if goal_spec is None else goal_spec.clip_name,
            "goal_clip_id": -1 if goal_spec is None else goal_spec.clip_id,
            "video_split": split,
        }
        return rgb, goal_meta

    # --- Maze geometry & read-only evaluation/probe helpers ---

    def is_valid_xy(self, xy: Sequence[float], margin: float = 0.85) -> bool:
        """Check that `xy` is inside a free maze cell with clearance >= margin from wall edges."""
        x, y = float(xy[0]), float(xy[1])
        i, j = self._u.xy_to_ij((x, y))
        h, w = self._u.maze_map.shape
        if not (0 <= i < h and 0 <= j < w) or self._u.maze_map[i, j] != 0:
            return False
        cx, cy = self._u.ij_to_xy((i, j))
        half = self._u._maze_unit / 2.0  # 2.0
        # Check neighboring wall cells for clearance >= margin
        for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]:
            ni, nj = i + di, j + dj
            if 0 <= ni < h and 0 <= nj < w and self._u.maze_map[ni, nj] == 1:
                wx, wy = self._u.ij_to_xy((ni, nj))
                dx = max(abs(x - wx) - half, 0.0)
                dy = max(abs(y - wy) - half, 0.0)
                if np.hypot(dx, dy) < margin:
                    return False
        return True

    def sample_valid_xy(
        self, rng: Optional[np.random.Generator] = None, margin: float = 0.85, max_retries: int = 200
    ) -> np.ndarray:
        r = self._rng if rng is None else rng
        half = self._u._maze_unit / 2.0
        for _ in range(max_retries):
            cell = self._free_cells[int(r.integers(0, len(self._free_cells)))]
            cx, cy = self._u.ij_to_xy(cell)
            xy = np.array(
                [cx + r.uniform(-half + margin, half - margin), cy + r.uniform(-half + margin, half - margin)],
                dtype=np.float64,
            )
            if self.is_valid_xy(xy, margin=margin):
                return xy
        # Deterministic fallback to exact cell center (always valid)
        cell = self._free_cells[int(r.integers(0, len(self._free_cells)))]
        return np.array(self._u.ij_to_xy(cell), dtype=np.float64)

    def bfs_cell_distance(self, start_ij: Tuple[int, int], goal_ij: Tuple[int, int]) -> int:
        h, w = self._u.maze_map.shape
        dist = {start_ij: 0}
        q = deque([start_ij])
        while q:
            i, j = q.popleft()
            if (i, j) == goal_ij:
                return dist[(i, j)]
            for di, dj in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                ni, nj = i + di, j + dj
                if 0 <= ni < h and 0 <= nj < w and self._u.maze_map[ni, nj] == 0 and (ni, nj) not in dist:
                    dist[(ni, nj)] = dist[(i, j)] + 1
                    q.append((ni, nj))
        return -1

    def sample_cross_barrier_task(
        self,
        rng: Optional[np.random.Generator] = None,
        min_bfs_dist: int = 4,
        max_retries: int = 200,
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        """Sample diverse valid (init_xy, goal_xy) pair separated by maze barriers."""
        r = self._rng if rng is None else rng
        for _ in range(max_retries):
            init_xy = self.sample_valid_xy(rng=r)
            goal_xy = self.sample_valid_xy(rng=r)
            s_ij = self._u.xy_to_ij(init_xy)
            g_ij = self._u.xy_to_ij(goal_xy)
            bfs_d = self.bfs_cell_distance(s_ij, g_ij)
            # Require multi-turn / barrier separation (BFS >= min_bfs_dist)
            euclid_cells = np.linalg.norm(np.array(s_ij) - np.array(g_ij))
            if bfs_d >= min_bfs_dist and (bfs_d > euclid_cells + 0.5 or bfs_d >= min_bfs_dist + 2):
                return init_xy, goal_xy, bfs_d
        # Guaranteed fallback to official OGBench task1 [(1,1) -> (6,6)]
        t0 = self._u.task_infos[0]
        return (
            np.array(t0["init_xy"], dtype=np.float64),
            np.array(t0["goal_xy"], dtype=np.float64),
            self.bfs_cell_distance(t0["init_ij"], t0["goal_ij"]),
        )

    def get_oracle_subgoal(self, goal_xy: np.ndarray) -> np.ndarray:
        subgoal_xy, _ = self._u.get_oracle_subgoal(self._u.get_xy(), goal_xy)
        return subgoal_xy

    def get_gt_state(self) -> Dict[str, np.ndarray]:
        """Read-only ground-truth state strictly for post-hoc linear probes."""
        return {
            "agent_xy": self._u.data.qpos[:2].astype(np.float32).copy(),
            "agent_vel": self._u.data.qvel[:2].astype(np.float32).copy(),
        }

    def get_gt_state_vector(self) -> np.ndarray:
        gt = self.get_gt_state()
        return np.concatenate([gt["agent_xy"], gt["agent_vel"]], axis=0).astype(np.float32)

    def get_goal_metrics(self) -> Dict[str, float]:
        agent_xy = self._u.get_xy()
        goal_xy = self._u.cur_goal_xy
        dist = float(np.linalg.norm(agent_xy - goal_xy))
        return {
            "goal_dist": dist,
            "official_tol": self.official_goal_tol,
            "success": float(self._u.compute_success()),  # exact OGBench dist <= 1.0
            "success_tol_2": float(dist <= 2.0),
        }

    def get_oracle_info(self) -> Dict[str, Any]:
        return dict(self._last_oracle_info)

    def close(self) -> None:
        if getattr(self, "_renderer", None) is not None:
            self._renderer.close()
            self._renderer = None
        if getattr(self._u, "custom_renderer", None) is not None:
            self._u.custom_renderer.close()
            self._u.custom_renderer = None
        self._env.close()


class ManipSpace3DWrapper(BaseDistracting3DEnv):
    """224x224 opaque-arm Distracting OGBench manipulation wrapper.

    Supports `cube_single`, `cube_double`, and `scene` with:
    - `pixel_transparent_arm=False` (opaque realistic 3D UR5e + Robotiq)
    - `visualize_info=False` (zero target ghosts, zero success color hints)
    - `render_neutral_arm_goal(...)` (fixed neutral home arm, cross-video DAVIS)
    - Exact unmodified physical object success check (`_compute_successes()`).
    """

    GYM_IDS = {
        "cube_single": "visual-cube-single-v0",
        "cube_double": "visual-cube-double-v0",
        "scene": "visual-scene-v0",
    }

    def __init__(
        self,
        env_name: str,
        distractor: str = "none",
        davis_root: str = DEFAULT_DAVIS_ROOT,
        davis_jitter: bool = True,
        mode: str = "task",
        terminate_at_goal: bool = False,
        permute_blocks: bool = True,
        seed: int = 0,
    ) -> None:
        if env_name not in self.GYM_IDS:
            raise ValueError(f"Unknown manipulation env '{env_name}'. Expected one of {list(self.GYM_IDS)}")
        super().__init__(
            distractor=distractor,
            davis_root=davis_root,
            davis_jitter=davis_jitter,
            seed=seed,
        )
        self.env_name = env_name
        self.action_dim = 5
        self.mode = mode

        self._env = gym.make(
            self.GYM_IDS[env_name],
            width=224,
            height=224,
            mode=mode,
            pixel_transparent_arm=False,  # STRICT RULE #2: opaque realistic 3D arm
            visualize_info=False,         # STRICT RULE #1/3: zero target ghost / color leak
            terminate_at_goal=terminate_at_goal,
            permute_blocks=permute_blocks,
        )
        self._u = self._env.unwrapped
        self.action_space = self._env.action_space
        self.observation_space = gym.spaces.Box(low=0, high=255, shape=(224, 224, 3), dtype=np.uint8)

        if env_name == "cube_single":
            self.gt_state_names = [
                "eef_x", "eef_y", "eef_z", "eef_yaw", "gripper",
                "cube0_x", "cube0_y", "cube0_z",
            ]
        elif env_name == "cube_double":
            self.gt_state_names = [
                "eef_x", "eef_y", "eef_z", "eef_yaw", "gripper",
                "cube0_x", "cube0_y", "cube0_z",
                "cube1_x", "cube1_y", "cube1_z",
            ]
        else:
            self.gt_state_names = [
                "eef_x", "eef_y", "eef_z", "eef_yaw", "gripper",
                "cube0_x", "cube0_y", "cube0_z",
                "button0_state", "button1_state",
                "drawer_pos", "window_pos",
            ]

        self._initialized_model_cache = False
        self._floor_geom_id: int = -1
        self._target_geom_ids: List[int] = []
        self._gripper_joint_qpos_adrs: List[int] = []
        self._neutral_arm_qpos: Optional[np.ndarray] = None
        self._scene_option = mujoco.MjvOption()
        self._scene_option.sitegroup[:] = 0   # never render debug/target sites
        self._scene_option.geomgroup[5] = 0   # scene-graph exclusion for target geoms
        self._last_oracle_info: Dict[str, Any] = {}

    def _sync_scene_options(self) -> None:
        """Keep wrapper and underlying OGBench MjvOption strictly synchronized."""
        self._scene_option.sitegroup[:] = 0
        self._scene_option.geomgroup[5] = 0
        self._u._scene_option.sitegroup[:] = 0
        self._u._scene_option.geomgroup[5] = 0

    def _init_after_compile(self) -> None:
        if self._initialized_model_cache:
            self._sync_scene_options()
            return
        self._floor_geom_id = int(mujoco.mj_name2id(self._u.model, _MJ_OBJ_GEOM, "floor"))
        assert self._floor_geom_id >= 0, f"Failed to resolve 'floor' geom ID on {self.env_name}!"

        # Collect ALL target geoms (explicit list + name/body scan) and exclude via geomgroup 5.
        target_set = {
            int(gid) for sub in self._u._cube_target_geom_ids_list for gid in sub
        }
        for gid in range(self._u.model.ngeom):
            gname = mujoco.mj_id2name(self._u.model, _MJ_OBJ_GEOM, gid) or ""
            bname = mujoco.mj_id2name(
                self._u.model, mujoco.mjtObj.mjOBJ_BODY, int(self._u.model.geom_bodyid[gid])
            ) or ""
            if "target" in gname.lower() or "target" in bname.lower():
                target_set.add(int(gid))
        self._target_geom_ids = sorted(target_set)
        assert len(self._target_geom_ids) >= self._u._num_cubes, (
            f"Expected >= {self._u._num_cubes} target geoms, found {self._target_geom_ids}"
        )
        for gid in self._target_geom_ids:
            self._u.model.geom_group[gid] = 5
            self._u.model.geom_rgba[gid, 3] = 0.0

        self._gripper_joint_qpos_adrs = [
            int(self._u.model.jnt_qposadr[self._u.model.joint(j.full_identifier).id])
            for j in self._u._gripper_jnts
        ]

        # Precompute deterministic neutral home joint angles via IK once (verify zero qpos mutation).
        qpos_before_ik = self._u._data.qpos.copy()
        T_wp = lie.SE3.from_rotation_and_translation(
            rotation=self._u._effector_down_rotation,
            translation=NEUTRAL_HOME_EFF_POS,
        )
        T_wa = T_wp @ self._u._T_pa
        self._neutral_arm_qpos = self._u._ik.solve(
            pos=T_wa.translation(),
            quat=T_wa.rotation().wxyz,
            curr_qpos=self._u._home_qpos,
        ).copy()
        assert np.array_equal(qpos_before_ik, self._u._data.qpos), (
            "DiffIKController.solve unexpectedly mutated live env data.qpos!"
        )

        self._sync_scene_options()
        self._goal_data = mujoco.MjData(self._u.model)

        # Verify opaque arm and invisible target geoms.
        assert self._u._pixel_transparent_arm is False, "Arm MUST be opaque!"
        assert self._u._visualize_info is False, "visualize_info MUST be False!"
        self._initialized_model_cache = True

    def _assert_no_target_leak(self, seg: Optional[np.ndarray] = None) -> None:
        assert self._scene_option.geomgroup[5] == 0 and self._u._scene_option.geomgroup[5] == 0
        is_geom = None if seg is None else (seg[:, :, 1] == _MJ_OBJ_GEOM)
        obj_ids = None if seg is None else seg[:, :, 0]
        for gid in self._target_geom_ids:
            assert int(self._u.model.geom_group[gid]) == 5, (
                f"LEAK: target geom {gid} not excluded in geomgroup 5!"
            )
            assert float(self._u.model.geom(gid).rgba[3]) == 0.0, (
                f"LEAK: target geom {gid} has non-zero alpha!"
            )
            if seg is not None:
                assert not np.any(is_geom & (obj_ids == gid)), (
                    f"LEAK: target geom {gid} appeared in segmentation!"
                )

    def _compute_bg_mask(self, seg: np.ndarray) -> np.ndarray:
        self._assert_no_target_leak(seg)
        obj_ids = seg[:, :, 0]
        obj_types = seg[:, :, 1]
        is_geom = obj_types == _MJ_OBJ_GEOM
        return (obj_ids == -1) | (is_geom & (obj_ids == self._floor_geom_id))

    def _render_rgb_and_bgmask(
        self, need_mask: bool, data: Optional[mujoco.MjData] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        self._sync_scene_options()
        if data is None:
            rgb = self._u.render(
                camera="front_pixels",
                segmentation=False,
                scene_option=self._scene_option,
            ).copy()
            if not need_mask:
                self._assert_no_target_leak(None)
                return rgb, None
            seg = self._u.render(
                camera="front_pixels",
                segmentation=True,
                scene_option=self._scene_option,
            )
            bg_mask = self._compute_bg_mask(seg)
            return rgb, bg_mask

        # Render directly from dedicated scratch MjData using underlying renderer (zero live MjData touch).
        if self._u._renderer is None:
            self._u._initialize_renderer()
        renderer = self._u._renderer
        renderer.disable_depth_rendering()
        renderer.disable_segmentation_rendering()
        renderer.update_scene(data=data, camera="front_pixels", scene_option=self._scene_option)
        rgb = renderer.render().copy()
        if not need_mask:
            self._assert_no_target_leak(None)
            return rgb, None
        renderer.enable_segmentation_rendering()
        renderer.update_scene(data=data, camera="front_pixels", scene_option=self._scene_option)
        seg = renderer.render()
        renderer.disable_segmentation_rendering()
        bg_mask = self._compute_bg_mask(seg)
        return rgb, bg_mask

    def render_segmentation(self) -> Tuple[np.ndarray, np.ndarray]:
        """Read-only segmentation & background-mask renderer for audit verification."""
        self._sync_scene_options()
        seg = self._u.render(
            camera="front_pixels",
            segmentation=True,
            scene_option=self._scene_option,
        ).copy()
        bg_mask = self._compute_bg_mask(seg)
        return seg, bg_mask

    def render_current(self) -> np.ndarray:
        need_mask = self._current_spec is not None
        rgb, bg_mask = self._render_rgb_and_bgmask(need_mask=need_mask)
        if need_mask:
            rgb = self._composite_davis(rgb, bg_mask, self._current_spec, self._step_count)
        return rgb

    def render_with_video(
        self,
        video_split: str,
        exclude_clip: Optional[str] = None,
        rng: Optional[np.random.Generator] = None,
        step: int = 0,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Render the CURRENT physical state over a freshly sampled DAVIS clip (for cross-video invariance probes)."""
        if video_split not in VALID_DISTRACTORS:
            raise ValueError(f"Invalid video_split '{video_split}'")
        need_mask = video_split != "none"
        rgb, bg_mask = self._render_rgb_and_bgmask(need_mask=need_mask)
        spec: Optional[ClipPlaybackSpec] = None
        if need_mask:
            excl = self.current_clip_name if exclude_clip is None else exclude_clip
            bank = self._ensure_bank()
            r = self._rng if rng is None else rng
            spec = bank.sample_playback(
                split=video_split, rng=r, exclude_clip=excl, jitter=self.davis_jitter
            )
            rgb = self._composite_davis(rgb, bg_mask, spec, step=step)
        return rgb, {
            "clip_name": None if spec is None else spec.clip_name,
            "clip_id": -1 if spec is None else spec.clip_id,
            "video_split": video_split,
        }

    def _composite_from_rgb(self, rgb: np.ndarray) -> np.ndarray:
        """Composite DAVIS background onto an already-rendered RGB frame (avoids duplicate RGB pass)."""
        self._sync_scene_options()
        if self._current_spec is None:
            self._assert_no_target_leak(None)
            return rgb.copy()
        seg = self._u.render(
            camera="front_pixels",
            segmentation=True,
            scene_option=self._scene_option,
        )
        bg_mask = self._compute_bg_mask(seg)
        return self._composite_davis(rgb, bg_mask, self._current_spec, self._step_count)

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        _, raw_info = self._env.reset(seed=seed, options=options)
        self._init_after_compile()
        self._sync_scene_options()
        self._step_count = 0
        self._sample_episode_video()
        self._last_oracle_info = dict(raw_info)
        # Always render t=0 via unified render_current() so RGB & seg share identical MjvOption even on first reset.
        obs = self.render_current()
        return obs, self._public_info(float(self._u._success))

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self._sync_scene_options()
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        raw_rgb, reward, terminated, truncated, raw_info = self._env.step(action)
        self._step_count += 1
        self._last_oracle_info = dict(raw_info)
        obs = self._composite_from_rgb(raw_rgb)
        success = float(raw_info["success"])
        return obs, float(reward), bool(terminated), bool(truncated), self._public_info(success)

    def set_new_target(self) -> None:
        """Advance oracle target during offline data_collection mode without extra render."""
        assert self.mode == "data_collection", "set_new_target is only valid in data_collection mode"
        self._u.set_new_target(return_info=False)
        self._last_oracle_info = self._u.compute_ob_info()

    def get_current_task_goal_spec(self) -> Dict[str, Any]:
        """Read current episode's official OGBench physical goal configuration."""
        goal_xyzs = np.stack(
            [self._u._data.mocap_pos[mid].copy() for mid in self._u._cube_target_mocap_ids],
            axis=0,
        )
        spec: Dict[str, Any] = {"cube_xyzs": goal_xyzs}
        if self.env_name == "scene":
            spec["button_states"] = self._u._target_button_states.copy()
            spec["drawer_pos"] = float(self._u._target_drawer_pos)
            spec["window_pos"] = float(self._u._target_window_pos)
        return spec

    def render_neutral_arm_goal(
        self,
        goal_spec: Optional[Dict[str, Any]] = None,
        video_split: Optional[str] = None,
        exclude_clip: Optional[str] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Render goal image with UR5e arm at fixed neutral home pose over an independent DAVIS video.

        Eliminates arm-proximity reward hacking by placing the robot arm identically
        at `NEUTRAL_HOME_EFF_POS` (well above/behind workspace, gripper open) for
        every goal image regardless of target object locations.
        """
        self._init_after_compile()
        spec_dict = self.get_current_task_goal_spec() if goal_spec is None else goal_spec
        split = self.distractor if video_split is None else video_split
        if split not in VALID_DISTRACTORS:
            raise ValueError(f"Invalid video_split '{split}'")

        # Render strictly on dedicated scratch MjData so live self._u._data (including derived site_xpos & warmstart)
        # is NEVER touched by a single byte! On scene, only temporary visual colors are saved/restored.
        saved_state = _snapshot_mujoco_state(self._u._model, self._u._data)
        saved_geom_rgba = self._u._model.geom_rgba.copy() if self.env_name == "scene" else None
        saved_mat_rgba = self._u._model.mat_rgba.copy() if self.env_name == "scene" else None

        try:
            gdata = self._goal_data
            mujoco.mj_resetData(self._u._model, gdata)

            # 1. Fixed neutral home arm pose + open gripper + zero velocities.
            gdata.qvel[:] = 0.0
            gdata.qpos[self._u._arm_joint_ids] = self._neutral_arm_qpos
            for adr in self._gripper_joint_qpos_adrs:
                gdata.qpos[adr] = 0.0

            # 2. Place objects at exact goal configuration on scratch MjData.
            cube_xyzs = np.asarray(spec_dict["cube_xyzs"], dtype=np.float64)
            assert cube_xyzs.shape == (self._u._num_cubes, 3), (
                f"Expected cube_xyzs shape {(self._u._num_cubes, 3)}, got {cube_xyzs.shape}"
            )
            for i in range(self._u._num_cubes):
                gdata.joint(f"object_joint_{i}").qpos[:3] = cube_xyzs[i]
                gdata.joint(f"object_joint_{i}").qpos[3:] = lie.SO3.identity().wxyz.tolist()

            if self.env_name == "scene":
                goal_btns = np.asarray(spec_dict["button_states"], dtype=int)
                gdata.joint("drawer_slide").qpos[0] = float(spec_dict["drawer_pos"])
                gdata.joint("window_slide").qpos[0] = float(spec_dict["window_pos"])
                for i in range(self._u._num_buttons):
                    gdata.joint(f"buttonbox_joint_{i}").qpos[0] = 0.0
                    btn_col = self._u._colors["red" if goal_btns[i] == 0 else "white"]
                    for gid in self._u._button_geom_ids_list[i]:
                        self._u._model.geom(gid).rgba = btn_col
                self._u._model.material("drawer_handle").rgba = self._u._colors[
                    "red" if goal_btns[0] == 0 else "white"
                ]
                self._u._model.material("window_handle").rgba = self._u._colors[
                    "red" if goal_btns[1] == 0 else "white"
                ]

            mujoco.mj_forward(self._u._model, gdata)
            neutral_eff_pos = gdata.site_xpos[self._u._pinch_site_id].copy()

            # 3. Render RGB + segmentation from scratch MjData and composite independent DAVIS clip.
            need_mask = split != "none"
            rgb, bg_mask = self._render_rgb_and_bgmask(need_mask=need_mask, data=gdata)
            goal_clip: Optional[ClipPlaybackSpec] = None
            if need_mask:
                excl = self.current_clip_name if exclude_clip is None else exclude_clip
                bank = self._ensure_bank()
                r = self._rng if rng is None else rng
                goal_clip = bank.sample_playback(
                    split=split,
                    rng=r,
                    exclude_clip=excl,
                    jitter=self.davis_jitter,
                )
                assert excl is None or goal_clip.clip_name != excl, (
                    f"Cross-video violation: goal clip '{goal_clip.clip_name}' == live clip '{excl}'"
                )
                rgb = self._composite_davis(rgb, bg_mask, goal_clip, step=0)
        finally:
            if self.env_name == "scene" and saved_geom_rgba is not None and saved_mat_rgba is not None:
                self._u._model.geom_rgba[:] = saved_geom_rgba
                self._u._model.mat_rgba[:] = saved_mat_rgba
            assert np.array_equal(saved_state, _snapshot_mujoco_state(self._u._model, self._u._data)), (
                f"Live {self.env_name} integration state unexpectedly changed during render_neutral_arm_goal!"
            )

        goal_meta = {
            "neutral_eff_pos": neutral_eff_pos.astype(np.float32),
            "cube_xyzs": cube_xyzs.astype(np.float32),
            "goal_clip_name": None if goal_clip is None else goal_clip.clip_name,
            "goal_clip_id": -1 if goal_clip is None else goal_clip.clip_id,
            "video_split": split,
        }
        if self.env_name == "scene":
            goal_meta["button_states"] = np.asarray(spec_dict["button_states"], dtype=np.int32)
            goal_meta["drawer_pos"] = float(spec_dict["drawer_pos"])
            goal_meta["window_pos"] = float(spec_dict["window_pos"])
        return rgb, goal_meta

    # --- Read-only probe states & official physical success metrics ---

    def get_gt_state(self) -> Dict[str, np.ndarray]:
        """Read-only ground-truth state strictly for post-hoc linear probes."""
        eef_pos = self._u._data.site_xpos[self._u._pinch_site_id].astype(np.float32).copy()
        eef_yaw = np.array(
            [
                lie.SO3.from_matrix(
                    self._u._data.site_xmat[self._u._pinch_site_id].copy().reshape(3, 3)
                ).compute_yaw_radians()
            ],
            dtype=np.float32,
        )
        gripper = np.array(
            [np.clip(self._u._data.qpos[self._u._gripper_opening_joint_id] / 0.8, 0.0, 1.0)],
            dtype=np.float32,
        )
        gt: Dict[str, np.ndarray] = {
            "eef_pos": eef_pos,
            "eef_yaw": eef_yaw,
            "gripper": gripper,
        }
        for i in range(self._u._num_cubes):
            gt[f"cube_{i}_pos"] = self._u._data.joint(f"object_joint_{i}").qpos[:3].astype(np.float32).copy()
        if self.env_name == "scene":
            gt["button_states"] = self._u._cur_button_states.astype(np.float32).copy()
            gt["drawer_pos"] = self._u._data.joint("drawer_slide").qpos[:1].astype(np.float32).copy()
            gt["window_pos"] = self._u._data.joint("window_slide").qpos[:1].astype(np.float32).copy()
        return gt

    def get_gt_state_vector(self) -> np.ndarray:
        gt = self.get_gt_state()
        parts = [gt["eef_pos"], gt["eef_yaw"], gt["gripper"]]
        for i in range(self._u._num_cubes):
            parts.append(gt[f"cube_{i}_pos"])
        if self.env_name == "scene":
            parts.extend([gt["button_states"], gt["drawer_pos"], gt["window_pos"]])
        return np.concatenate(parts, axis=0).astype(np.float32)

    def get_goal_metrics(self) -> Dict[str, float]:
        """Exact unmodified OGBench physical object distances and success checks."""
        if self.env_name in ("cube_single", "cube_double"):
            cube_succ = self._u._compute_successes()
            metrics: Dict[str, float] = {
                "success": float(all(cube_succ)),
            }
            dists = []
            for i in range(self._u._num_cubes):
                obj_pos = self._u._data.joint(f"object_joint_{i}").qpos[:3]
                tar_pos = self._u._data.mocap_pos[self._u._cube_target_mocap_ids[i]]
                d = float(np.linalg.norm(obj_pos - tar_pos))
                metrics[f"cube_{i}_dist"] = d
                metrics[f"cube_{i}_success"] = float(cube_succ[i])
                dists.append(d)
            metrics["mean_cube_dist"] = float(np.mean(dists))
            return metrics

        cube_succ, btn_succ, drawer_succ, window_succ = self._u._compute_successes()
        obj_pos = self._u._data.joint("object_joint_0").qpos[:3]
        tar_pos = self._u._data.mocap_pos[self._u._cube_target_mocap_ids[0]]
        cube_dist = float(np.linalg.norm(obj_pos - tar_pos))
        drawer_err = float(abs(self._u._data.joint("drawer_slide").qpos[0] - self._u._target_drawer_pos))
        window_err = float(abs(self._u._data.joint("window_slide").qpos[0] - self._u._target_window_pos))
        return {
            "success": float(all(cube_succ) and all(btn_succ) and drawer_succ and window_succ),
            "cube_0_dist": cube_dist,
            "cube_0_success": float(cube_succ[0]),
            "button_0_success": float(btn_succ[0]),
            "button_1_success": float(btn_succ[1]),
            "drawer_err": drawer_err,
            "drawer_success": float(drawer_succ),
            "window_err": window_err,
            "window_success": float(window_succ),
        }

    def get_oracle_info(self) -> Dict[str, Any]:
        """Privileged OGBench info strictly for offline play oracle data collection."""
        return dict(self._last_oracle_info)

    def close(self) -> None:
        if getattr(self._u, "_renderer", None) is not None:
            self._u._renderer.close()
            self._u._renderer = None
        self._env.close()


def make_env(
    env_name: str,
    distractor: str = "none",
    davis_root: str = DEFAULT_DAVIS_ROOT,
    davis_jitter: bool = True,
    mode: str = "task",
    terminate_at_goal: bool = False,
    seed: int = 0,
    **kwargs,
) -> BaseDistracting3DEnv:
    """Unified factory for all 4 Distracting OGBench-3D 224x224 environments."""
    if env_name == "pointmaze_medium":
        return PointMazeMediumWrapper(
            distractor=distractor,
            davis_root=davis_root,
            davis_jitter=davis_jitter,
            terminate_at_goal=terminate_at_goal,
            seed=seed,
            **kwargs,
        )
    if env_name in ("cube_single", "cube_double", "scene"):
        return ManipSpace3DWrapper(
            env_name=env_name,
            distractor=distractor,
            davis_root=davis_root,
            davis_jitter=davis_jitter,
            mode=mode,
            terminate_at_goal=terminate_at_goal,
            seed=seed,
            **kwargs,
        )
    raise ValueError(f"Unknown env_name '{env_name}'. Expected one of {ENV_NAMES}.")
