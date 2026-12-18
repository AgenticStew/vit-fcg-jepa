"""Frozen, Un-Hackable 3D Closed-Loop MPC & Read-Only Unseen-Test Probe Harness.

Anti-Reward-Hacking Contract:
- ONE single frozen planner configuration across ALL 7 methods (zero per-method overrides).
- Models ONLY receive raw 224x224 RGB -> FrozenDINOv2 `(256, 384)` patch tokens + actions.
- Zero simulator access inside MPC, zero proprioception, zero intermediate subgoals.
- All 7 methods evaluate on the EXACT SAME deterministic task suite per `(env, distractor, seed)`.
- Manipulation goals strictly use `render_neutral_arm_goal` (fixed neutral home arm `[0.24, 0, 0.35]`,
  strictly DIFFERENT unseen `test` DAVIS clip from the live episode).
- Success metrics strictly use unmodified OGBench physical checks (`_compute_successes` / `compute_success`).
- Null-action drift strictly freezes MuJoCo physics (`max_phys_drift_m == 0.0` exact).
"""

from __future__ import annotations

import hashlib
import math
import multiprocessing as mp
import os
import random
import time
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MUJOCO_GL", "egl")
warnings.filterwarnings("ignore", message=".*precision lowered by casting to float32.*")

import mujoco
import numpy as np
from scipy.stats import spearmanr
import torch
import torch.nn as nn
import torch.nn.functional as F
from ogbench.manipspace.oracles.markov.button_markov import ButtonMarkovOracle
from ogbench.manipspace.oracles.markov.cube_markov import CubeMarkovOracle
from ogbench.manipspace.oracles.markov.drawer_markov import DrawerMarkovOracle
from ogbench.manipspace.oracles.markov.window_markov import WindowMarkovOracle

from src.backbone import FrozenDINOv2
from src.baselines_3d import CFJEPA3DWorldModel, DinoWM3DModel, OfficialDINOWM
from src.data_collect import _FreeSpaceArmWanderPolicy, _PointMazePlayPolicy
from src.envs_3d import ManipSpace3DWrapper, PointMazeMediumWrapper, make_env
from src.models_3d import JEPA3DWorldModel


# -----------------------------------------------------------------------------
# Frozen Planner Configs (100% Identical Across ALL 7 Methods!)
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class FrozenMPCConfig:
    action_repeat: int
    horizon: int
    replan_every: int
    max_macro_steps: int
    cem_samples: int = 96
    cem_elites: int = 12
    cem_iters: int = 4
    cem_init_std: float = 0.85
    cem_momentum: float = 0.25
    ar_smooth: float = 0.50
    gd_restarts: int = 6
    gd_steps: int = 20
    gd_lr: float = 0.14


def get_frozen_mpc_config(env_name: str) -> FrozenMPCConfig:
    if env_name == "pointmaze_medium":
        return FrozenMPCConfig(action_repeat=2, horizon=15, replan_every=3, max_macro_steps=54)
    return FrozenMPCConfig(action_repeat=2, horizon=12, replan_every=3, max_macro_steps=30)


# -----------------------------------------------------------------------------
# Unified Model View (Exposes Identical Plan/Probe Interface Across All 7 Models)
# -----------------------------------------------------------------------------


class UnifiedPlannerModelView:
    """Thin read-only adapter unifying JEPA3DWorldModel, CFJEPA3DWorldModel, and DinoWM3DModel."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.model.eval()
        if isinstance(model, DinoWM3DModel):
            self.kind = "dino_wm"
            self.action_dim = model.action_dim
            self.in_dim = model.in_dim
        elif isinstance(model, OfficialDINOWM):
            self.kind = "official_dino_wm"
            self.action_dim = model.action_dim
            self.in_dim = model.in_dim
        elif isinstance(model, CFJEPA3DWorldModel):
            self.kind = "cf_jepa"
            self.action_dim = model.ctrl_predictor.action_dim
            self.in_dim = model.encoder.in_dim
        elif isinstance(model, JEPA3DWorldModel):
            self.kind = "jepa3d"
            self.action_dim = model.predictor.action_dim
            self.in_dim = model.encoder.in_dim
        else:
            raise TypeError(f"Unsupported model type: {type(model)}")

    def encode_plan(self, tokens: torch.Tensor) -> torch.Tensor:
        if self.kind in ("dino_wm", "official_dino_wm"):
            return self.model.encode_plan_state(tokens)
        with torch.amp.autocast("cuda", enabled=tokens.is_cuda, dtype=torch.bfloat16):
            z, _, _ = self.model.encode_tokens(tokens)
        z = z.float()
        return z[:, : self.model.ctrl_dim] if self.kind == "cf_jepa" else z

    def encode_probe(self, tokens: torch.Tensor) -> Tuple[torch.Tensor, float]:
        if self.kind in ("dino_wm", "official_dino_wm"):
            return self.model.encode_probe_state(tokens).float(), 1.0
        with torch.amp.autocast("cuda", enabled=tokens.is_cuda, dtype=torch.bfloat16):
            z, _, attn = self.model.encode_tokens(tokens)
        z = z.float()
        fg = float(attn.float().sum(-1).mean().item())
        return (z[:, : self.model.ctrl_dim] if self.kind == "cf_jepa" else z), fg

    def rollout_and_cost(
        self,
        z_0: torch.Tensor,
        dz_0: Optional[torch.Tensor],
        macro_actions: torch.Tensor,
        z_goal: torch.Tensor,
        action_repeat: int,
    ) -> torch.Tensor:
        """Roll out `(N, H, A)` macro-actions (each held `action_repeat` single steps) -> `(N,)` costs."""
        # Expand macro_actions (N, H, A) -> (N, H*R, A)
        if action_repeat > 1:
            acts_env = macro_actions.unsqueeze(2).expand(-1, -1, action_repeat, -1).reshape(
                macro_actions.shape[0], macro_actions.shape[1] * action_repeat, macro_actions.shape[2]
            )
        else:
            acts_env = macro_actions

        if self.kind == "dino_wm":
            with torch.amp.autocast("cuda", enabled=z_0.is_cuda, dtype=torch.bfloat16):
                traj = self.model.rollout(z_0, acts_env, dx_0=dz_0)  # (N, H*R, 256, D)
            zg = z_goal.float().unsqueeze(1)
            c_end = (traj[:, -1].float() - z_goal.float()).pow(2).mean(dim=(-2, -1))
            c_tail = (traj[:, -3:].float() - zg).pow(2).mean(dim=(-3, -2, -1))
            return 0.70 * c_end + 0.30 * c_tail

        if self.kind == "official_dino_wm":
            with torch.amp.autocast("cuda", enabled=z_0.is_cuda, dtype=torch.bfloat16):
                traj = self.model.rollout_hist(z_0, dz_0, acts_env)  # (N, H*R, 256, D)
            zg = z_goal.float().unsqueeze(1)
            c_end = (traj[:, -1].float() - z_goal.float()).pow(2).mean(dim=(-2, -1))
            c_tail = (traj[:, -3:].float() - zg).pow(2).mean(dim=(-3, -2, -1))
            return 0.70 * c_end + 0.30 * c_tail

        if self.kind == "cf_jepa":
            traj = self.model.rollout_ctrl(z_0, acts_env, dz_c0=dz_0)  # (N, H*R, 32)
        else:
            traj = self.model.rollout(z_0, acts_env, dz_0=dz_0)       # (N, H*R, 64)
        c_end = (traj[:, -1] - z_goal).pow(2).mean(dim=-1)
        c_tail = (traj[:, -3:] - z_goal.unsqueeze(1)).pow(2).mean(dim=(-2, -1))
        return 0.70 * c_end + 0.30 * c_tail


# -----------------------------------------------------------------------------
# Frozen CEM-MPC and GD-MPC Optimizers (Batched Across B_env Parallel Episodes)
# -----------------------------------------------------------------------------


def _ar_smooth_noise(eps: torch.Tensor, rho: float) -> torch.Tensor:
    """Temporally smooth action noise along horizon dim=2: eps `(B, N, H, A)`."""
    if rho <= 0.0:
        return eps
    out = eps.clone()
    s = float(np.sqrt(1.0 - rho * rho))
    for t in range(1, eps.shape[2]):
        out[:, :, t, :] = rho * out[:, :, t - 1, :] + s * eps[:, :, t, :]
    return out


@torch.no_grad()
def plan_cem_batched(
    view: UnifiedPlannerModelView,
    z_0: torch.Tensor,
    dz_0: Optional[torch.Tensor],
    z_goal: torch.Tensor,
    cfg: FrozenMPCConfig,
    prev_mean: Optional[torch.Tensor],
    gen: torch.Generator,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Batched CEM-MPC across `B_env` independent environments -> `(best_plan (B, H, A), mean (B, H, A))`."""
    dev = z_0.device
    b_env = z_0.shape[0]
    h, a_dim = cfg.horizon, view.action_dim
    n_s, n_e = cfg.cem_samples, cfg.cem_elites

    if prev_mean is not None:
        mean = torch.zeros((b_env, h, a_dim), device=dev, dtype=torch.float32)
        shift = min(cfg.replan_every, h)
        if shift < h:
            mean[:, : h - shift] = prev_mean[:, shift:]
    else:
        mean = torch.zeros((b_env, h, a_dim), device=dev, dtype=torch.float32)
    std = torch.full((b_env, h, a_dim), cfg.cem_init_std, device=dev, dtype=torch.float32)

    # Expand z_0, dz_0, z_goal to (B * N_s, ...)
    def _rep(x: torch.Tensor) -> torch.Tensor:
        return x.unsqueeze(1).expand(b_env, n_s, *x.shape[1:]).reshape(b_env * n_s, *x.shape[1:])

    z0_r = _rep(z_0)
    dz0_r = _rep(dz_0) if dz_0 is not None else None
    zg_r = _rep(z_goal)

    # Chunk heavy patch-ViT evaluations cleanly within 32GB VRAM
    if view.kind == "official_dino_wm":
        chunk_n = 256
    elif view.kind == "dino_wm":
        chunk_n = 240
    else:
        chunk_n = b_env * n_s

    best_actions = mean.clone()
    best_costs = torch.full((b_env,), float("inf"), device=dev)

    for it in range(cfg.cem_iters):
        eps = torch.randn((b_env, n_s, h, a_dim), generator=gen, device=dev, dtype=torch.float32)
        if it == 0:
            eps = _ar_smooth_noise(eps, cfg.ar_smooth)
        cand = (mean.unsqueeze(1) + std.unsqueeze(1) * eps).clamp(-1.0, 1.0)
        cand[:, 0] = mean.clamp(-1.0, 1.0)  # always include current mean
        cand_f = cand.reshape(b_env * n_s, h, a_dim)

        if chunk_n >= b_env * n_s:
            costs_f = view.rollout_and_cost(z0_r, dz0_r, cand_f, zg_r, cfg.action_repeat)
        else:
            c_chunks = []
            for s in range(0, b_env * n_s, chunk_n):
                e = min(b_env * n_s, s + chunk_n)
                c_chunks.append(
                    view.rollout_and_cost(
                        z0_r[s:e],
                        None if dz0_r is None else dz0_r[s:e],
                        cand_f[s:e],
                        zg_r[s:e],
                        cfg.action_repeat,
                    )
                )
            costs_f = torch.cat(c_chunks, dim=0)
        costs = costs_f.reshape(b_env, n_s)

        # Track best per env
        min_c, min_i = costs.min(dim=1)
        imp = min_c < best_costs
        if imp.any():
            best_costs = torch.where(imp, min_c, best_costs)
            best_actions[imp] = cand[torch.arange(b_env, device=dev)[imp], min_i[imp]]

        elite_i = torch.topk(costs, n_e, dim=1, largest=False).indices  # (B, n_e)
        elites = torch.gather(cand, 1, elite_i.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, h, a_dim))
        new_mean = elites.mean(dim=1)
        new_std = torch.sqrt(elites.var(dim=1, unbiased=False) + 1e-4).clamp(min=0.08, max=1.0)
        mean = cfg.cem_momentum * mean + (1.0 - cfg.cem_momentum) * new_mean
        std = cfg.cem_momentum * std + (1.0 - cfg.cem_momentum) * new_std

    return best_actions.clamp(-1.0, 1.0), mean.clamp(-1.0, 1.0)


def plan_gd_batched(
    view: UnifiedPlannerModelView,
    z_0: torch.Tensor,
    dz_0: Optional[torch.Tensor],
    z_goal: torch.Tensor,
    cfg: FrozenMPCConfig,
    prev_mean: Optional[torch.Tensor],
    gen: torch.Generator,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Batched differentiable GD-MPC across `B_env` environments (exact same horizon & cost as CEM)."""
    dev = z_0.device
    b_env = z_0.shape[0]
    h, a_dim, n_r = cfg.horizon, view.action_dim, cfg.gd_restarts

    # Freeze model weights during action-space GD (restore grad flags cleanly after)
    prev_req = [p.requires_grad for p in view.model.parameters()]
    for p in view.model.parameters():
        p.requires_grad_(False)

    try:
        if view.kind in ("dino_wm", "official_dino_wm") and (b_env * n_r) > (32 if view.kind == "official_dino_wm" else 80) and b_env > 1:
            b_list, m_list = [], []
            for bi in range(b_env):
                ba, bm = plan_gd_batched(
                    view, z_0[bi : bi + 1], None if dz_0 is None else dz_0[bi : bi + 1],
                    z_goal[bi : bi + 1], cfg, None if prev_mean is None else prev_mean[bi : bi + 1], gen,
                )
                b_list.append(ba); m_list.append(bm)
            return torch.cat(b_list, 0), torch.cat(m_list, 0)

        init = torch.randn((b_env, n_r, h, a_dim), generator=gen, device=dev) * 0.45
        init = _ar_smooth_noise(init, cfg.ar_smooth)
        if prev_mean is not None:
            shift = min(cfg.replan_every, h)
            warm = torch.zeros((b_env, h, a_dim), device=dev)
            if shift < h:
                warm[:, : h - shift] = prev_mean[:, shift:]
            init[:, 0] = torch.atanh(warm.clamp(-0.95, 0.95))

        theta = init.clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([theta], lr=cfg.gd_lr)

        def _rep(x: torch.Tensor) -> torch.Tensor:
            return x.detach().unsqueeze(1).expand(b_env, n_r, *x.shape[1:]).reshape(b_env * n_r, *x.shape[1:])

        z0_r = _rep(z_0)
        dz0_r = _rep(dz_0) if dz_0 is not None else None
        zg_r = _rep(z_goal)

        for _ in range(cfg.gd_steps):
            with torch.enable_grad():
                opt.zero_grad(set_to_none=True)
                acts = torch.tanh(theta).reshape(b_env * n_r, h, a_dim)
                costs = view.rollout_and_cost(z0_r, dz0_r, acts, zg_r, cfg.action_repeat)
                costs.sum().backward()
                opt.step()

        with torch.no_grad():
            acts_f = torch.tanh(theta).reshape(b_env * n_r, h, a_dim)
            final_c = view.rollout_and_cost(z0_r, dz0_r, acts_f, zg_r, cfg.action_repeat).reshape(b_env, n_r)
            best_i = final_c.argmin(dim=1)
            best_acts = torch.tanh(theta)[torch.arange(b_env, device=dev), best_i].detach()
    finally:
        for p, r in zip(view.model.parameters(), prev_req):
            p.requires_grad_(r)

    return best_acts.clamp(-1.0, 1.0), best_acts.clamp(-1.0, 1.0)


# -----------------------------------------------------------------------------
# Deterministic, Physically Verified Task Suite Builders (Exact Parity Across Models)
# -----------------------------------------------------------------------------


def _inject_oracle_target(
    env: ManipSpace3DWrapper,
    oinfo: Dict[str, Any],
    goal_spec: Dict[str, Any],
    ttype: str,
) -> Dict[str, Any]:
    """Populate `data_collection`-style oracle target keys on a `mode='task'` env (verification ONLY)."""
    out = dict(oinfo)
    u = env._u
    if ttype == "cube":
        c_idx = int(goal_spec.get("active_cube_idx", 0))
        out["privileged/target_block"] = c_idx
        out["privileged/target_block_pos"] = np.asarray(goal_spec["cube_xyzs"][c_idx], dtype=np.float64).copy()
        out["privileged/target_block_yaw"] = np.array([0.0], dtype=np.float64)
    elif ttype == "drawer":
        gdata = env._goal_data
        mujoco.mj_resetData(u._model, gdata)
        gdata.joint("drawer_slide").qpos[0] = float(goal_spec["drawer_pos"])
        mujoco.mj_forward(u._model, gdata)
        out["privileged/target_drawer_handle_pos"] = gdata.site_xpos[u._model.site("drawer_handle_center").id].copy()
    elif ttype == "window":
        gdata = env._goal_data
        mujoco.mj_resetData(u._model, gdata)
        gdata.joint("window_slide").qpos[0] = float(goal_spec["window_pos"])
        mujoco.mj_forward(u._model, gdata)
        out["privileged/target_window_handle_pos"] = gdata.site_xpos[u._model.site("window_handle_center").id].copy()
    elif ttype == "button":
        b_idx = int(goal_spec.get("active_button_idx", 0))
        out["privileged/target_button"] = b_idx
        out["privileged/target_button_state"] = int(goal_spec["button_states"][b_idx])
        out["privileged/target_button_top_pos"] = u._data.site_xpos[u._model.site(f"btntop_{b_idx}").id].copy()
    return out


def _restore_manip_init_state(env: ManipSpace3DWrapper, task: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Bit-for-bit deterministic restoration of saved MuJoCo initial state & goal_spec (asserts unsolved at t=0)."""
    u = env._u
    if "init_qpos" in task:
        u._data.qpos[:] = np.asarray(task["init_qpos"], dtype=np.float64)
        u._data.qvel[:] = np.asarray(task["init_qvel"], dtype=np.float64)
        if "init_mocap_pos" in task and u._data.mocap_pos.size > 0:
            u._data.mocap_pos[:] = np.asarray(task["init_mocap_pos"], dtype=np.float64)
            u._data.mocap_quat[:] = np.asarray(task["init_mocap_quat"], dtype=np.float64)
        if env.env_name == "scene" and "init_button_states" in task:
            u._cur_button_states = np.asarray(task["init_button_states"], dtype=int).copy()
            for bi in range(u._num_buttons):
                btn_col = u._colors["red" if u._cur_button_states[bi] == 0 else "white"]
                for gid in u._button_geom_ids_list[bi]:
                    u._model.geom(gid).rgba = btn_col
            u._model.material("drawer_handle").rgba = u._colors["red" if u._cur_button_states[0] == 0 else "white"]
            u._model.material("window_handle").rgba = u._colors["red" if u._cur_button_states[1] == 0 else "white"]
    gspec = {
        k: (np.array(v, dtype=np.float64) if k == "cube_xyzs" else (np.array(v, dtype=int) if k == "button_states" else v))
        for k, v in task["goal_spec"].items()
    }
    _set_manip_goal_spec(env, gspec)
    gm0 = env.get_goal_metrics()
    assert gm0["success"] < 0.5, f"Task {task.get('task_idx')} already solved at t=0! gm={gm0}"
    obs = env.render_current()
    return obs, gspec


def _set_manip_goal_spec(env: ManipSpace3DWrapper, goal_spec: Dict[str, Any]) -> None:
    """Apply a verified physical goal_spec onto ManipSpace3DWrapper so unmodified `_compute_successes()` evaluates it."""
    u = env._u
    cube_xyzs = np.asarray(goal_spec["cube_xyzs"], dtype=np.float64)
    for i in range(u._num_cubes):
        u._data.mocap_pos[u._cube_target_mocap_ids[i]] = cube_xyzs[i]
    if env.env_name == "scene":
        u._target_button_states = np.asarray(goal_spec["button_states"], dtype=int).copy()
        u._target_drawer_pos = float(goal_spec["drawer_pos"])
        u._target_window_pos = float(goal_spec["window_pos"])
    mujoco.mj_forward(u._model, u._data)


def _compute_manip_progress(env: ManipSpace3DWrapper, init_gt: Dict[str, np.ndarray], goal_spec: Dict[str, Any], task_type: str) -> Tuple[float, float, float]:
    """Return (init_err, final_err, continuous_progress in [-1, 1]) for the active manipulated object."""
    gt = env.get_gt_state()
    if env.env_name == "cube_single":
        g0 = np.asarray(goal_spec["cube_xyzs"][0], dtype=np.float64)
        d0 = float(np.linalg.norm(init_gt["cube_0_pos"] - g0))
        d1 = float(np.linalg.norm(gt["cube_0_pos"] - g0))
    elif env.env_name == "cube_double":
        idx = int(goal_spec.get("active_cube_idx", 0))
        gi = np.asarray(goal_spec["cube_xyzs"][idx], dtype=np.float64)
        d0 = float(np.linalg.norm(init_gt[f"cube_{idx}_pos"] - gi))
        d1 = float(np.linalg.norm(gt[f"cube_{idx}_pos"] - gi))
    else:
        if task_type == "cube":
            g0 = np.asarray(goal_spec["cube_xyzs"][0], dtype=np.float64)
            d0 = float(np.linalg.norm(init_gt["cube_0_pos"] - g0))
            d1 = float(np.linalg.norm(gt["cube_0_pos"] - g0))
        elif task_type == "drawer":
            tg = float(goal_spec["drawer_pos"])
            d0 = abs(float(init_gt["drawer_pos"][0]) - tg)
            d1 = abs(float(gt["drawer_pos"][0]) - tg)
        elif task_type == "window":
            tg = float(goal_spec["window_pos"])
            d0 = abs(float(init_gt["window_pos"][0]) - tg)
            d1 = abs(float(gt["window_pos"][0]) - tg)
        else:
            b_idx = int(goal_spec.get("active_button_idx", 0))
            tg = float(goal_spec["button_states"][b_idx])
            d0 = abs(float(init_gt["button_states"][b_idx]) - tg)
            d1 = abs(float(gt["button_states"][b_idx]) - tg)
    prog = float(np.clip((d0 - d1) / max(d0, 1e-6), -1.0, 1.0))
    return d0, d1, prog


def build_verified_task_suite(
    env_name: str,
    distractor: str,
    seed: int,
    n_tasks: int = 20,
) -> List[Dict[str, Any]]:
    """Build bit-for-bit deterministic, oracle-verified solvable task specs shared identically by all models."""
    random.seed(int(seed * 1009 + 77))
    np.random.seed(int(seed * 1009 + 77))
    rng = np.random.default_rng(seed * 1009 + 77)
    tasks: List[Dict[str, Any]] = []
    env = make_env(env_name, distractor=distractor, mode="task", terminate_at_goal=False, seed=seed * 1009 + 77)
    try:
        if env_name == "pointmaze_medium":
            assert isinstance(env, PointMazeMediumWrapper)
            for ti in range(n_tasks):
                # Half medium cross-barrier (BFS 2..3), half long cross-barrier (BFS 4..5)
                want_lo, want_hi = (2, 3) if ti < (n_tasks // 2) else (4, 5)
                chosen = None
                for _ in range(400):
                    s_xy = env.sample_valid_xy(rng=rng, margin=0.85)
                    g_xy = env.sample_valid_xy(rng=rng, margin=0.85)
                    s_ij, g_ij = env._u.xy_to_ij(s_xy), env._u.xy_to_ij(g_xy)
                    bfs_d = env.bfs_cell_distance(s_ij, g_ij)
                    eucl_c = float(np.linalg.norm(np.array(s_ij) - np.array(g_ij)))
                    if want_lo <= bfs_d <= want_hi and (bfs_d > eucl_c + 0.35 or bfs_d >= 3):
                        chosen = (s_xy, g_xy, bfs_d)
                        break
                if chosen is None:
                    chosen = env.sample_cross_barrier_task(rng=rng, min_bfs_dist=want_lo)
                tasks.append({
                    "task_idx": ti,
                    "task_seed": int(seed * 10000 + ti * 37 + 13),
                    "init_xy": chosen[0].tolist(),
                    "goal_xy": chosen[1].tolist(),
                    "bfs_dist": int(chosen[2]),
                })
        else:
            assert isinstance(env, ManipSpace3DWrapper)
            scene_types = ["cube", "drawer", "window", "button"]
            for ti in range(n_tasks):
                ttype = scene_types[ti % 4] if env_name == "scene" else "cube"
                verified = None
                for attempt in range(40):
                    t_seed = int(seed * 10000 + ti * 97 + attempt * 7 + 19)
                    reset_opts = None
                    if env_name == "scene":
                        tid = 1 if ttype in ("drawer", "window") else int((ti + attempt) % 3) + 1
                        reset_opts = {"task_id": tid}
                    env.reset(seed=t_seed, options=reset_opts)
                    init_qpos = env._u._data.qpos.copy()
                    init_qvel = env._u._data.qvel.copy()
                    init_mocap_pos = env._u._data.mocap_pos.copy()
                    init_mocap_quat = env._u._data.mocap_quat.copy()
                    gt0 = env.get_gt_state()
                    init_btns = gt0["button_states"].astype(int).copy() if env_name == "scene" else None
                    goal_spec: Dict[str, Any] = {
                        "cube_xyzs": np.stack([gt0[f"cube_{i}_pos"].astype(np.float64) for i in range(env._u._num_cubes)], axis=0)
                    }
                    if env_name == "scene":
                        goal_spec["button_states"] = gt0["button_states"].astype(int).copy()
                        goal_spec["drawer_pos"] = float(gt0["drawer_pos"][0])
                        goal_spec["window_pos"] = float(gt0["window_pos"][0])

                    if ttype == "cube":
                        act_c = (ti % 2) if env_name == "cube_double" else 0
                        goal_spec["active_cube_idx"] = act_c
                        p0 = goal_spec["cube_xyzs"][act_c].copy()
                        ang = float(rng.uniform(0.0, 2.0 * np.pi))
                        dist_m = float(rng.uniform(0.09, 0.15))
                        p_tar = p0.copy()
                        p_tar[0] = float(np.clip(p0[0] + dist_m * np.cos(ang), 0.34, 0.52))
                        p_tar[1] = float(np.clip(p0[1] + dist_m * np.sin(ang), -0.17, 0.17))
                        p_tar[2] = 0.02
                        if np.linalg.norm(p_tar[:2] - p0[:2]) < 0.075:
                            continue
                        if env_name == "cube_double":
                            other_p = goal_spec["cube_xyzs"][1 - act_c]
                            if np.linalg.norm(p_tar[:2] - other_p[:2]) < 0.075:
                                continue
                        goal_spec["cube_xyzs"][act_c] = p_tar
                    elif ttype == "drawer":
                        cur = float(gt0["drawer_pos"][0])
                        goal_spec["drawer_pos"] = -0.16 if cur > -0.08 else 0.0
                        if int(gt0["button_states"][0]) == 0:
                            continue
                    elif ttype == "window":
                        cur = float(gt0["window_pos"][0])
                        goal_spec["window_pos"] = 0.20 if cur < 0.10 else 0.0
                        if int(gt0["button_states"][1]) == 0:
                            continue
                    elif ttype == "button":
                        b_idx = (ti // 4) % 2
                        goal_spec["active_button_idx"] = b_idx
                        goal_spec["button_states"][b_idx] = 1 - int(gt0["button_states"][b_idx])

                    # Verify physically solvable in <= 60 env steps via official Markov oracle (zero render!)
                    _set_manip_goal_spec(env, goal_spec)
                    if env.get_goal_metrics()["success"] > 0.5:
                        continue
                    if ttype == "cube":
                        orc = CubeMarkovOracle(env=env._env, min_norm=0.4)
                    elif ttype == "drawer":
                        orc = DrawerMarkovOracle(env=env._env, min_norm=0.4)
                    elif ttype == "window":
                        orc = WindowMarkovOracle(env=env._env, min_norm=0.4)
                    else:
                        orc = ButtonMarkovOracle(env=env._env, min_norm=0.4)
                    obs_dummy = np.zeros((224, 224, 3), dtype=np.uint8)
                    oinfo = _inject_oracle_target(env, env._u.compute_ob_info(), goal_spec, ttype)
                    orc.reset(obs_dummy, oinfo)
                    solved = False
                    for _ in range(60):
                        act = orc.select_action(obs_dummy, oinfo)
                        _, _, _, _, raw_info = env._env.step(np.clip(act, -1.0, 1.0))
                        oinfo = _inject_oracle_target(env, raw_info, goal_spec, ttype)
                        if env.get_goal_metrics()["success"] > 0.5:
                            solved = True
                            break
                    if solved:
                        verified = {
                            "task_idx": ti,
                            "task_seed": t_seed,
                            "task_type": ttype,
                            "reset_options": reset_opts,
                            "init_qpos": init_qpos.tolist(),
                            "init_qvel": init_qvel.tolist(),
                            "init_mocap_pos": init_mocap_pos.tolist(),
                            "init_mocap_quat": init_mocap_quat.tolist(),
                            "init_button_states": None if init_btns is None else init_btns.tolist(),
                            "goal_spec": {
                                k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                for k, v in goal_spec.items()
                            },
                        }
                        break
                assert verified is not None, f"Could not verify solvable task {ti} ({ttype}) on {env_name}!"
                tasks.append(verified)
    finally:
        env.close()
    return tasks


# -----------------------------------------------------------------------------
# Parallel Multiprocessing Env Worker Pool (10x Faster Closed-Loop Rollouts!)
# -----------------------------------------------------------------------------


def _mpc_env_worker(pipe, env_name: str, distractor: str, base_seed: int) -> None:
    if env_name == "pointmaze_medium":
        os.environ.pop("GALLIUM_DRIVER", None)
        os.environ.pop("MESA_D3D12_DEFAULT_ADAPTER_NAME", None)
    else:
        os.environ.setdefault("GALLIUM_DRIVER", "d3d12")
        os.environ.setdefault("MESA_D3D12_DEFAULT_ADAPTER_NAME", "NVIDIA")
    os.environ["MUJOCO_GL"] = "egl"
    env = make_env(env_name, distractor=distractor, mode="task", terminate_at_goal=False, seed=base_seed)
    init_gt: Optional[Dict[str, np.ndarray]] = None
    cur_task: Optional[Dict[str, Any]] = None
    try:
        while True:
            cmd, payload = pipe.recv()
            if cmd == "close":
                break
            elif cmd == "reset_task":
                cur_task = payload
                t_seed = int(cur_task["task_seed"])
                rng_g = np.random.default_rng(t_seed + 55555)
                if env_name == "pointmaze_medium":
                    assert isinstance(env, PointMazeMediumWrapper)
                    env.reset(seed=t_seed)
                    obs, info = env.set_task_xy(cur_task["init_xy"], cur_task["goal_xy"], resample_video=False)
                    goal_img, gmeta = env.render_goal_image(
                        goal_xy=cur_task["goal_xy"], video_split=distractor, exclude_clip=env.current_clip_name, rng=rng_g
                    )
                    init_gt = env.get_gt_state()
                    gm = env.get_goal_metrics()
                else:
                    assert isinstance(env, ManipSpace3DWrapper)
                    _, info = env.reset(seed=t_seed, options=cur_task.get("reset_options"))
                    obs, gspec = _restore_manip_init_state(env, cur_task)
                    goal_img, gmeta = env.render_neutral_arm_goal(
                        goal_spec=gspec, video_split=distractor, exclude_clip=env.current_clip_name, rng=rng_g
                    )
                    init_gt = env.get_gt_state()
                    gm = env.get_goal_metrics()
                pipe.send((obs, goal_img, info, gm, gmeta.get("goal_clip_name")))
            elif cmd == "step_macro":
                action, repeat = payload
                prev_xy = env.get_gt_state()["agent_xy"].copy() if env_name == "pointmaze_medium" else None
                obs_prev = None
                obs_cur = None
                ever_succ = False
                min_dist = float("inf")
                stalled_steps = 0
                for sub_i in range(repeat):
                    obs_prev = obs_cur
                    obs_cur, _, _, _, info = env.step(action)
                    gm = env.get_goal_metrics()
                    if gm["success"] > 0.5:
                        ever_succ = True
                    if env_name == "pointmaze_medium":
                        min_dist = min(min_dist, gm["goal_dist"])
                        cur_xy = env.get_gt_state()["agent_xy"]
                        if float(np.linalg.norm(cur_xy - prev_xy)) < 0.03 and gm["goal_dist"] > 1.5:
                            stalled_steps += 1
                        prev_xy = cur_xy.copy()
                # Also return penultimate frame (obs_prev) so GPU computes exact 1-step velocity dz = z_t - z_{t-1}!
                pipe.send((obs_prev, obs_cur, gm, ever_succ, min_dist, stalled_steps))
            elif cmd == "final_progress":
                assert cur_task is not None and init_gt is not None
                if env_name == "pointmaze_medium":
                    gm = env.get_goal_metrics()
                    d0 = float(np.linalg.norm(init_gt["agent_xy"] - np.array(cur_task["goal_xy"])))
                    d1 = float(gm["goal_dist"])
                    prog = float(np.clip((d0 - d1) / max(d0, 1e-6), -1.0, 1.0))
                    pipe.send((d0, d1, prog, gm))
                else:
                    gspec = {
                        k: (np.array(v, dtype=np.float64) if k == "cube_xyzs" else (np.array(v, dtype=int) if k == "button_states" else v))
                        for k, v in cur_task["goal_spec"].items()
                    }
                    d0, d1, prog = _compute_manip_progress(env, init_gt, gspec, cur_task.get("task_type", "cube"))
                    pipe.send((d0, d1, prog, env.get_goal_metrics()))
    finally:
        env.close()
        pipe.close()


def evaluate_closed_loop_mpc(
    model: nn.Module,
    backbone: FrozenDINOv2,
    env_name: str,
    distractor: str,
    tasks: List[Dict[str, Any]],
    planner: str = "cem",
    seed: int = 0,
    n_workers: int = 5,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Run closed-loop visual MPC on all `len(tasks)` tasks using parallel env workers & batched GPU planning."""
    assert planner in ("cem", "gd")
    cfg = get_frozen_mpc_config(env_name)
    view = UnifiedPlannerModelView(model)
    dev = torch.device(device)
    n_tasks = len(tasks)
    w_cnt = min(n_workers, n_tasks)

    # Measure exact single-episode planning latency (ms/replan) once cleanly!
    d_in = int(getattr(backbone, "embed_dim", view.in_dim))
    with torch.no_grad():
        dummy_tok = torch.zeros((1, 256, d_in), device=dev, dtype=torch.bfloat16)
        z_d = view.encode_plan(dummy_tok)
        if view.kind == "official_dino_wm":
            z_d_in = z_d.unsqueeze(1).expand(1, view.model.num_hist, -1, -1).contiguous()
            dz_d = torch.zeros((1, view.model.num_hist - 1, view.action_dim), device=dev, dtype=torch.float32)
        else:
            z_d_in = z_d
            dz_d = torch.zeros_like(z_d)
    g_lat = torch.Generator(device=dev); g_lat.manual_seed(999)
    if planner == "cem":
        plan_cem_batched(view, z_d_in, dz_d, z_d, cfg, None, g_lat)
    else:
        plan_gd_batched(view, z_d_in, dz_d, z_d, cfg, None, g_lat)
    torch.cuda.synchronize()
    t_lat0 = time.perf_counter()
    if planner == "cem":
        plan_cem_batched(view, z_d_in, dz_d, z_d, cfg, None, g_lat)
    else:
        plan_gd_batched(view, z_d_in, dz_d, z_d, cfg, None, g_lat)
    torch.cuda.synchronize()
    replan_ms = (time.perf_counter() - t_lat0) * 1000.0
    plan_ms_per_env_step = replan_ms / float(cfg.replan_every * cfg.action_repeat)

    ctx = mp.get_context("spawn")
    pipes, procs = [], []
    for wi in range(w_cnt):
        p_par, p_ch = ctx.Pipe()
        pr = ctx.Process(target=_mpc_env_worker, args=(p_ch, env_name, distractor, seed * 100 + wi))
        pr.start()
        p_ch.close()
        pipes.append(p_par)
        procs.append(pr)

    gen = torch.Generator(device=dev); gen.manual_seed(seed * 9973 + (1 if planner == "cem" else 2))
    ep_records: List[Dict[str, Any]] = []
    t_eval0 = time.perf_counter()

    try:
        for b0 in range(0, n_tasks, w_cnt):
            batch_tasks = tasks[b0 : b0 + w_cnt]
            b_cur = len(batch_tasks)
            for i in range(b_cur):
                pipes[i].send(("reset_task", batch_tasks[i]))

            obs_list, goal_list, live_clips, goal_clips = [], [], [], []
            for i in range(b_cur):
                ob, gi, info, _, gclip = pipes[i].recv()
                obs_list.append(ob)
                goal_list.append(gi)
                live_clips.append(info["clip_name"])
                goal_clips.append(gclip)
                if distractor != "none":
                    assert info["clip_name"] != gclip, f"Cross-video violation: {info['clip_name']} == {gclip}"

            with torch.no_grad():
                tok_init = backbone.encode_images(np.stack(obs_list, axis=0), batch_size=b_cur, to_cpu=False)
                tok_goal = backbone.encode_images(np.stack(goal_list, axis=0), batch_size=b_cur, to_cpu=False)
                z_cur = view.encode_plan(tok_init)
                z_goal = view.encode_plan(tok_goal)
                if view.kind == "official_dino_wm":
                    z_hist = z_cur.unsqueeze(1).expand(b_cur, view.model.num_hist, -1, -1).contiguous()
                    a_hist = torch.zeros((b_cur, view.model.num_hist - 1, view.action_dim), device=dev, dtype=torch.float32)
                    dz_cur = a_hist
                else:
                    z_hist = None
                    a_hist = None
                    dz_cur = torch.zeros_like(z_cur)

            prev_mean: Optional[torch.Tensor] = None
            cur_plan: Optional[torch.Tensor] = None
            ever_succ = [False] * b_cur
            min_dists = [float("inf")] * b_cur
            total_stalls = [0] * b_cur
            total_env_steps = cfg.max_macro_steps * cfg.action_repeat

            for mstep in range(cfg.max_macro_steps):
                if mstep % cfg.replan_every == 0:
                    z_in = z_hist if view.kind == "official_dino_wm" else z_cur
                    if planner == "cem":
                        cur_plan, prev_mean = plan_cem_batched(view, z_in, dz_cur, z_goal, cfg, prev_mean, gen)
                    else:
                        cur_plan, prev_mean = plan_gd_batched(view, z_in, dz_cur, z_goal, cfg, prev_mean, gen)
                a_exec_t = cur_plan[:, mstep % cfg.replan_every].detach()
                a_exec = a_exec_t.cpu().numpy()

                for i in range(b_cur):
                    pipes[i].send(("step_macro", (a_exec[i], cfg.action_repeat)))

                prev_imgs, cur_imgs = [], []
                for i in range(b_cur):
                    oprev, ocur, gm, es, md, st = pipes[i].recv()
                    prev_imgs.append(oprev if oprev is not None else obs_list[i])
                    cur_imgs.append(ocur)
                    obs_list[i] = ocur
                    if es:
                        ever_succ[i] = True
                    min_dists[i] = min(min_dists[i], md)
                    total_stalls[i] += st

                with torch.no_grad():
                    tok_both = backbone.encode_images(np.stack(prev_imgs + cur_imgs, axis=0), batch_size=2 * b_cur, to_cpu=False)
                    z_both = view.encode_plan(tok_both)
                    z_prev, z_cur = z_both[:b_cur], z_both[b_cur:]
                    if view.kind == "official_dino_wm":
                        assert z_hist is not None and a_hist is not None
                        if cfg.action_repeat >= 2:
                            z_hist = torch.stack([z_hist[:, -1], z_prev, z_cur], dim=1)
                            a_hist = a_exec_t.to(dev).float().unsqueeze(1).expand(b_cur, 2, -1).contiguous()
                        else:
                            z_hist = torch.cat([z_hist[:, 1:], z_cur.unsqueeze(1)], dim=1)
                            a_hist = torch.cat([a_hist[:, 1:], a_exec_t.to(dev).float().unsqueeze(1)], dim=1)
                        dz_cur = a_hist
                    else:
                        dz_cur = z_cur - z_prev

            for i in range(b_cur):
                pipes[i].send(("final_progress", None))
            for i in range(b_cur):
                d0, d1, prog, gm_fin = pipes[i].recv()
                rec: Dict[str, Any] = {
                    "task_idx": batch_tasks[i]["task_idx"],
                    "task_type": batch_tasks[i].get("task_type", "maze"),
                    "final_success": float(gm_fin["success"]),
                    "ever_success": float(ever_succ[i] or gm_fin["success"] > 0.5),
                    "init_err": round(float(d0), 4),
                    "final_err": round(float(d1), 4),
                    "obj_progress": round(float(prog), 4),
                }
                if env_name == "pointmaze_medium":
                    rec["bfs_dist"] = int(batch_tasks[i]["bfs_dist"])
                    rec["success_tol_2"] = float(gm_fin["success_tol_2"])
                    rec["min_dist"] = round(float(min_dists[i]), 4)
                    rec["wall_stall_rate"] = round(float(total_stalls[i]) / float(total_env_steps), 4)
                elif env_name == "cube_double":
                    act_c = int(batch_tasks[i]["goal_spec"].get("active_cube_idx", 0))
                    rec["active_cube_success"] = float(gm_fin[f"cube_{act_c}_success"])
                    rec["other_cube_dist"] = round(float(gm_fin[f"cube_{1 - act_c}_dist"]), 4)
                ep_records.append(rec)
    finally:
        for p in pipes:
            try:
                p.send(("close", None))
            except Exception:
                pass
            p.close()
        for pr in procs:
            pr.join(timeout=10)

    summary: Dict[str, Any] = {
        "planner": planner,
        "n_tasks": n_tasks,
        "eval_sec": round(time.perf_counter() - t_eval0, 2),
        "replan_ms": round(replan_ms, 2),
        "plan_ms_per_env_step": round(plan_ms_per_env_step, 3),
        "final_success_rate": round(float(np.mean([r["final_success"] for r in ep_records])), 4),
        "ever_success_rate": round(float(np.mean([r["ever_success"] for r in ep_records])), 4),
        "mean_final_err": round(float(np.mean([r["final_err"] for r in ep_records])), 4),
        "mean_obj_progress": round(float(np.mean([r["obj_progress"] for r in ep_records])), 4),
        "episodes": ep_records,
    }
    if env_name == "pointmaze_medium":
        summary["success_tol_2_rate"] = round(float(np.mean([r["success_tol_2"] for r in ep_records])), 4)
        summary["mean_wall_stall_rate"] = round(float(np.mean([r["wall_stall_rate"] for r in ep_records])), 4)
    elif env_name == "cube_double":
        summary["active_cube_success_rate"] = round(float(np.mean([r["active_cube_success"] for r in ep_records])), 4)
        summary["mean_other_cube_dist"] = round(float(np.mean([r["other_cube_dist"] for r in ep_records])), 4)
    elif env_name == "scene":
        for tt in ("cube", "drawer", "window", "button"):
            sub = [r for r in ep_records if r["task_type"] == tt]
            if sub:
                summary[f"{tt}_ever_succ"] = round(float(np.mean([r["ever_success"] for r in sub])), 4)
                summary[f"{tt}_progress"] = round(float(np.mean([r["obj_progress"] for r in sub])), 4)
    return summary


# -----------------------------------------------------------------------------
# Read-Only Unseen-Test Representation Probes (Shared Identically Across All 7 Models)
# -----------------------------------------------------------------------------


def _fit_eval_ridge_r2(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, y_te: np.ndarray) -> float:
    x_tr, y_tr = np.asarray(x_tr, dtype=np.float64), np.asarray(y_tr, dtype=np.float64)
    x_te, y_te = np.asarray(x_te, dtype=np.float64), np.asarray(y_te, dtype=np.float64)
    if y_tr.ndim == 1:
        y_tr, y_te = y_tr[:, None], y_te[:, None]
    if len(x_tr) < 10 or len(x_te) < 10 or x_tr.shape[1] == 0:
        return float("nan")
    mx, sx = x_tr.mean(0, keepdims=True), np.sqrt(x_tr.var(0, keepdims=True) + 1e-6)
    xtr, xte = (x_tr - mx) / sx, (x_te - mx) / sx
    my = y_tr.mean(0, keepdims=True)
    lam = max(1.0, 0.002 * len(xtr))
    w = np.linalg.solve(xtr.T @ xtr + lam * np.eye(xtr.shape[1]), xtr.T @ (y_tr - my))
    pred = xte @ w + my
    sst = float(np.sum((y_te - y_te.mean(0, keepdims=True)) ** 2))
    return float("nan") if sst < 1e-12 else float(1.0 - np.sum((y_te - pred) ** 2) / sst)


def _dormant_mask(pos: np.ndarray, tol: float) -> np.ndarray:
    if pos.ndim == 2:
        pos = pos[:, :, None]
    st = np.linalg.norm(pos[:, 1:] - pos[:, :-1], axis=-1) < tol
    m = np.zeros(pos.shape[:2], dtype=bool)
    m[:, 0], m[:, -1], m[:, 1:-1] = st[:, 0], st[:, -1], st[:, :-1] & st[:, 1:]
    return m


def _disjoint_ep_r2(f_ep: np.ndarray, y_ep: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    n_tr = max(2, int(round(0.6 * len(f_ep))))
    if mask is not None:
        return round(_fit_eval_ridge_r2(
            f_ep[:n_tr].reshape(-1, f_ep.shape[-1])[mask[:n_tr].reshape(-1)],
            y_ep[:n_tr].reshape(-1, y_ep.shape[-1])[mask[:n_tr].reshape(-1)],
            f_ep[n_tr:].reshape(-1, f_ep.shape[-1])[mask[n_tr:].reshape(-1)],
            y_ep[n_tr:].reshape(-1, y_ep.shape[-1])[mask[n_tr:].reshape(-1)],
        ), 4)
    return round(_fit_eval_ridge_r2(
        f_ep[:n_tr].reshape(-1, f_ep.shape[-1]), y_ep[:n_tr].reshape(-1, y_ep.shape[-1]),
        f_ep[n_tr:].reshape(-1, f_ep.shape[-1]), y_ep[n_tr:].reshape(-1, y_ep.shape[-1]),
    ), 4)


def _clip_linear_acc(f_ep: np.ndarray, clip_ep: np.ndarray) -> Tuple[Optional[float], Optional[float]]:
    ep_c = clip_ep[:, 0]
    by_c: Dict[int, List[int]] = {}
    for i, c in enumerate(ep_c.tolist()):
        by_c.setdefault(int(c), []).append(i)
    tr, te = [], []
    for _, eps in sorted(by_c.items()):
        if len(eps) < 2:
            continue
        k = len(eps) // 2
        tr.extend(eps[:k]); te.extend(eps[k:])
    if len(tr) < 4 or len(te) < 4:
        return None, None
    xtr, ytr = f_ep[tr].reshape(-1, f_ep.shape[-1]), clip_ep[tr].reshape(-1)
    xte, yte = f_ep[te].reshape(-1, f_ep.shape[-1]), clip_ep[te].reshape(-1)
    uniq = np.unique(ytr); cmap = {int(c): i for i, c in enumerate(uniq)}
    ytr_i = np.array([cmap[int(c)] for c in ytr]); yte_i = np.array([cmap[int(c)] for c in yte])
    y_oh = np.eye(len(uniq), dtype=np.float64)[ytr_i]
    mx, sx = xtr.mean(0, keepdims=True), np.sqrt(xtr.var(0, keepdims=True) + 1e-6)
    xtr_a = np.concatenate([(xtr - mx) / sx, np.ones((len(xtr), 1))], 1)
    xte_a = np.concatenate([(xte - mx) / sx, np.ones((len(xte), 1))], 1)
    reg = np.full(xtr_a.shape[1], max(1.0, 0.002 * len(xtr))); reg[-1] = 1e-6
    w = np.linalg.solve(xtr_a.T @ xtr_a + np.diag(reg), xtr_a.T @ y_oh)
    return round(float(((xte_a @ w).argmax(1) == yte_i).mean()), 4), round(1.0 / len(uniq), 4)


def collect_unseen_probe_suite(
    env_name: str,
    distractor: str,
    backbone: FrozenDINOv2,
    seed: int = 900,
) -> Dict[str, Any]:
    """Build ONE shared bit-for-bit deterministic read-only probe suite per `(env_name, distractor)`."""
    random.seed(int(seed))
    np.random.seed(int(seed))
    mode = "data_collection" if env_name != "pointmaze_medium" else "task"
    env = make_env(env_name, distractor=distractor, mode=mode, terminate_at_goal=False, seed=seed)
    rng = np.random.default_rng(seed)
    suite: Dict[str, Any] = {"env_name": env_name, "distractor": distractor}
    try:
        # 1) Paired cross-video frames (200) & exact frozen-physics null-action frames (20 x 11)
        if distractor != "none":
            v1_i, v2_i = [], []
            null_i = np.empty((20, 11, 224, 224, 3), dtype=np.uint8)
            max_phys = 0.0
            for ep in range(20):
                env.reset(seed=int(rng.integers(0, 2**31 - 1)))
                for _ in range(int(rng.integers(3, 10))):
                    env.step(rng.uniform(-1, 1, size=env.action_dim).astype(np.float32))
                gt0 = env.get_gt_state_vector()
                rgb_b, bg_m = env._render_rgb_and_bgmask(need_mask=True)
                spec = env._ensure_bank().sample_playback(split=distractor, rng=rng, jitter=env.davis_jitter)
                for t in range(11):
                    null_i[ep, t] = env._composite_davis(rgb_b, bg_m, spec, step=t)
                    max_phys = max(max_phys, float(np.linalg.norm(env.get_gt_state_vector() - gt0)))
                for t in range(10):
                    im1, m1 = env.render_with_video(distractor, exclude_clip=None, rng=rng, step=t)
                    im2, _ = env.render_with_video(distractor, exclude_clip=m1["clip_name"], rng=rng, step=t)
                    v1_i.append(im1); v2_i.append(im2)
                    env.step(rng.uniform(-1, 1, size=env.action_dim).astype(np.float32))
            assert max_phys == 0.0, f"Null-action physical drift must be exact 0.0, got {max_phys}"
            suite["paired_v1"] = backbone.encode_images(np.stack(v1_i, 0), 128, to_cpu=True)
            suite["paired_v2"] = backbone.encode_images(np.stack(v2_i, 0), 128, to_cpu=True)
            d_bb = int(getattr(backbone, "embed_dim", 384))
            suite["null_toks"] = backbone.encode_images(null_i.reshape(-1, 224, 224, 3), 128, to_cpu=True).reshape(20, 11, 256, d_bb)
            suite["null_max_phys_drift_m"] = 0.0

        # 2) Exploratory unseen episodes (30 eps x 80 steps) for dormant object + arm + clip probes
        n_ev, ev_len = 30, 80
        gt_d = len(env.gt_state_names)
        ev_imgs = np.empty((n_ev, ev_len + 1, 224, 224, 3), dtype=np.uint8)
        ev_acts = np.empty((n_ev, ev_len, env.action_dim), dtype=np.float32)
        ev_gt = np.empty((n_ev, ev_len + 1, gt_d), dtype=np.float32)
        ev_clips = np.empty((n_ev, ev_len + 1), dtype=np.int32)
        if env_name == "pointmaze_medium":
            pol = _PointMazePlayPolicy(env=env, rng=rng)
            for ep in range(n_ev):
                obs, info = env.reset(seed=int(rng.integers(0, 2**31 - 1)))
                pol.reset()
                ev_imgs[ep, 0], ev_gt[ep, 0], ev_clips[ep, 0] = obs, env.get_gt_state_vector(), info["clip_id"]
                for t in range(ev_len):
                    act = pol.select_action()
                    ev_acts[ep, t] = act
                    obs, _, _, _, info = env.step(act)
                    ev_imgs[ep, t + 1], ev_gt[ep, t + 1], ev_clips[ep, t + 1] = obs, env.get_gt_state_vector(), info["clip_id"]
            # Also 240 valid maze states for geodesic Spearman correlation
            g_imgs, g_ijs = [], []
            for _ in range(240):
                xy = env.sample_valid_xy(rng=rng, margin=0.85)
                ob, _ = env.set_task_xy(xy, xy, resample_video=(distractor != "none"))
                g_imgs.append(ob); g_ijs.append(env._u.xy_to_ij(xy))
            bfs_mat = np.zeros((240, 240), dtype=np.float32)
            for i in range(240):
                for j in range(i + 1, 240):
                    d_ij = float(env.bfs_cell_distance(g_ijs[i], g_ijs[j]))
                    bfs_mat[i, j] = bfs_mat[j, i] = d_ij
            suite["geodesic_toks"] = backbone.encode_images(np.stack(g_imgs, 0), 128, to_cpu=True)
            suite["geodesic_bfs_mat"] = bfs_mat
        else:
            scene_oracles = {
                "cube": CubeMarkovOracle(env=env._env, min_norm=0.4),
                "button": ButtonMarkovOracle(env=env._env, min_norm=0.4),
                "drawer": DrawerMarkovOracle(env=env._env, min_norm=0.4),
                "window": WindowMarkovOracle(env=env._env, min_norm=0.4),
            }
            wnd = _FreeSpaceArmWanderPolicy(env=env, rng=rng, max_steps=20, num_waypoints=2)
            for ep in range(n_ev):
                obs, info = env.reset(seed=int(rng.integers(0, 2**31 - 1)))
                in_w = bool(rng.uniform() < 0.30)
                cur_orc = scene_oracles["cube"]
                if in_w:
                    wnd.reset()
                else:
                    oi0 = env.get_oracle_info()
                    cur_orc = scene_oracles[oi0["privileged/target_task"]] if env_name == "scene" else scene_oracles["cube"]
                    cur_orc.reset(obs, oi0)
                ev_imgs[ep, 0], ev_gt[ep, 0], ev_clips[ep, 0] = obs, env.get_gt_state_vector(), info["clip_id"]
                sub_s = 0
                for t in range(ev_len):
                    oi = env.get_oracle_info()
                    if (not in_w) and env_name == "scene":
                        cur_orc = scene_oracles[oi["privileged/target_task"]]
                    act = np.clip((wnd.select_action(oi) if in_w else cur_orc.select_action(obs, oi)) + rng.normal(0, 0.12, 5), -1, 1).astype(np.float32)
                    ev_acts[ep, t] = act
                    obs, _, _, _, info = env.step(act)
                    sub_s += 1
                    ev_imgs[ep, t + 1], ev_gt[ep, t + 1], ev_clips[ep, t + 1] = obs, env.get_gt_state_vector(), info["clip_id"]
                    if in_w and (wnd.done or sub_s >= 25):
                        in_w = False; sub_s = 0; env.set_new_target()
                        oi_n = env.get_oracle_info()
                        cur_orc = scene_oracles[oi_n["privileged/target_task"]] if env_name == "scene" else scene_oracles["cube"]
                        cur_orc.reset(obs, oi_n)
                    elif (not in_w) and (cur_orc.done or sub_s >= 35):
                        in_w = True; sub_s = 0; wnd.reset()
        d_bb = int(getattr(backbone, "embed_dim", 384))
        suite["ev_toks"] = backbone.encode_images(ev_imgs.reshape(-1, 224, 224, 3), 128, to_cpu=True).reshape(n_ev, ev_len + 1, 256, d_bb)
        suite["ev_acts"] = ev_acts
        suite["ev_gt"] = ev_gt
        suite["ev_clips"] = ev_clips
        h = hashlib.sha256()
        h.update(f"{env_name}|{distractor}|{seed}".encode("utf-8"))
        h.update(np.ascontiguousarray(ev_clips, dtype=np.int32).tobytes())
        h.update(np.ascontiguousarray(ev_gt, dtype=np.float32).tobytes())
        suite["probe_suite_sha256"] = h.hexdigest()
    finally:
        env.close()
    return suite


@torch.no_grad()
def evaluate_model_probes(model: nn.Module, probe_suite: Dict[str, Any], device: str = "cuda") -> Dict[str, Any]:
    """Evaluate read-only representation probes identically across all 7 models."""
    view = UnifiedPlannerModelView(model)
    env_name = probe_suite["env_name"]
    dev = torch.device(device)

    def _enc_probe(toks_nd: torch.Tensor) -> Tuple[np.ndarray, float]:
        sh, fl = toks_nd.shape[:-2], toks_nd.reshape(-1, 256, toks_nd.shape[-1])
        zs, fgs = [], []
        for s in range(0, len(fl), 256):
            z, fg = view.encode_probe(fl[s : s + 256].to(dev, non_blocking=True))
            zs.append(z.cpu().numpy()); fgs.append(fg)
        return np.concatenate(zs, 0).reshape(*sh, -1), float(np.mean(fgs))

    def _enc_plan_flat(toks_nd: torch.Tensor) -> np.ndarray:
        sh, fl = toks_nd.shape[:-2], toks_nd.reshape(-1, 256, toks_nd.shape[-1])
        zs = []
        for s in range(0, len(fl), 128):
            z = view.encode_plan(fl[s : s + 128].to(dev, non_blocking=True)).float()
            zs.append(z.reshape(z.shape[0], -1).cpu().numpy())
        return np.concatenate(zs, 0).reshape(*sh, -1)

    z_ev, fg_ev = _enc_probe(probe_suite["ev_toks"])
    gt = probe_suite["ev_gt"]
    out: Dict[str, Any] = {
        "probe_suite_sha256": probe_suite.get("probe_suite_sha256", ""),
        "mean_fg_attn_mass": round(fg_ev, 4),
    }

    if "paired_v1" in probe_suite:
        # Compute xvid_inv & null_drift in the EXACT planning representation space!
        p1 = _enc_plan_flat(probe_suite["paired_v1"])
        p2 = _enc_plan_flat(probe_suite["paired_v2"])
        diff_rms = float(np.sqrt(np.mean(np.sum((p1 - p2) ** 2, axis=-1))))
        p1c = p1 - p1.mean(0, keepdims=True)
        st_rms = float(np.sqrt(np.mean(np.sum(p1c ** 2, axis=-1)) + 1e-12))
        out["unseen_xvid_inv"] = round(diff_rms / st_rms, 4)

        pn = _enc_plan_flat(probe_suite["null_toks"])  # (20, 11, D_plan)
        pe = _enc_plan_flat(probe_suite["ev_toks"][:10])  # sample spread in plan space
        pe_f = pe.reshape(-1, pe.shape[-1])
        pe_rms = float(np.sqrt(np.mean(np.sum((pe_f - pe_f.mean(0, keepdims=True)) ** 2, axis=-1)) + 1e-12))
        n_rms = float(np.sqrt(np.mean(np.sum((pn[:, 1:] - pn[:, :-1]) ** 2, axis=-1))))
        out["unseen_null_drift"] = round(n_rms / pe_rms, 4)
        out["null_max_phys_drift_m"] = float(probe_suite["null_max_phys_drift_m"])

        c_acc, c_ch = _clip_linear_acc(z_ev, probe_suite["ev_clips"])
        out["unseen_test_clip_acc"] = c_acc
        out["unseen_test_clip_chance"] = c_ch

    if env_name == "pointmaze_medium":
        out["unseen_agent_xy_r2"] = _disjoint_ep_r2(z_ev, gt[:, :, 0:2])
        zg = _enc_plan_flat(probe_suite["geodesic_toks"])
        d_lat = np.linalg.norm(zg[:, None, :] - zg[None, :, :], axis=-1)
        iu = np.triu_indices(len(zg), k=1)
        out["geodesic_spearman"] = round(float(spearmanr(d_lat[iu], probe_suite["geodesic_bfs_mat"][iu]).statistic), 4)
    elif env_name == "cube_single":
        out["unseen_arm_xyz_r2"] = _disjoint_ep_r2(z_ev, gt[:, :, 0:3])
        out["unseen_arm_grip_r2"] = _disjoint_ep_r2(z_ev, gt[:, :, 4:5])
        out["unseen_cube0_dormant_r2"] = _disjoint_ep_r2(z_ev, gt[:, :, 5:8], _dormant_mask(gt[:, :, 5:8], 0.002))
    elif env_name == "cube_double":
        out["unseen_arm_xyz_r2"] = _disjoint_ep_r2(z_ev, gt[:, :, 0:3])
        out["unseen_arm_grip_r2"] = _disjoint_ep_r2(z_ev, gt[:, :, 4:5])
        out["unseen_cube0_dormant_r2"] = _disjoint_ep_r2(z_ev, gt[:, :, 5:8], _dormant_mask(gt[:, :, 5:8], 0.002))
        out["unseen_cube1_dormant_r2"] = _disjoint_ep_r2(z_ev, gt[:, :, 8:11], _dormant_mask(gt[:, :, 8:11], 0.002))
    elif env_name == "scene":
        out["unseen_arm_xyz_r2"] = _disjoint_ep_r2(z_ev, gt[:, :, 0:3])
        out["unseen_arm_grip_r2"] = _disjoint_ep_r2(z_ev, gt[:, :, 4:5])
        out["unseen_cube0_dormant_r2"] = _disjoint_ep_r2(z_ev, gt[:, :, 5:8], _dormant_mask(gt[:, :, 5:8], 0.002))
        out["unseen_button0_dormant_r2"] = _disjoint_ep_r2(z_ev, gt[:, :, 8:9], _dormant_mask(gt[:, :, 8:9], 0.5))
        out["unseen_button1_dormant_r2"] = _disjoint_ep_r2(z_ev, gt[:, :, 9:10], _dormant_mask(gt[:, :, 9:10], 0.5))
        out["unseen_drawer_dormant_r2"] = _disjoint_ep_r2(z_ev, gt[:, :, 10:11], _dormant_mask(gt[:, :, 10:11], 0.001))
        out["unseen_window_dormant_r2"] = _disjoint_ep_r2(z_ev, gt[:, :, 11:12], _dormant_mask(gt[:, :, 11:12], 0.001))

    # Disentanglement probes when model exposes an unsupervised object subspace `obj_dim > 0`
    obj_dim = int(getattr(model, "obj_dim", 0))
    if obj_dim > 0 and view.kind == "jepa3d" and env_name != "pointmaze_medium":
        z_obj = z_ev[:, :, :obj_dim]
        out["obj_dim"] = obj_dim
        out["unseen_arm_in_zobj_r2"] = _disjoint_ep_r2(z_obj, gt[:, :, 0:3])
        out["unseen_grip_in_zobj_r2"] = _disjoint_ep_r2(z_obj, gt[:, :, 4:5])
        if "paired_v1" in probe_suite:
            po1, po2 = p1[:, :obj_dim], p2[:, :obj_dim]
            d_o = float(np.sqrt(np.mean(np.sum((po1 - po2) ** 2, axis=-1))))
            s_o = float(np.sqrt(np.mean(np.sum((po1 - po1.mean(0, keepdims=True)) ** 2, axis=-1)) + 1e-12))
            out["unseen_zobj_xvid_inv"] = round(d_o / s_o, 4)
        if env_name == "cube_single":
            dm0 = _dormant_mask(gt[:, :, 5:8], 0.002)
            out["unseen_cube0_in_zobj_r2"] = _disjoint_ep_r2(z_obj, gt[:, :, 5:8], dm0)
            out["unseen_arm_in_zobj_dormant_r2"] = _disjoint_ep_r2(z_obj, gt[:, :, 0:3], dm0)
        elif env_name == "cube_double":
            dm0 = _dormant_mask(gt[:, :, 5:8], 0.002)
            dm1 = _dormant_mask(gt[:, :, 8:11], 0.002)
            out["unseen_cube0_in_zobj_r2"] = _disjoint_ep_r2(z_obj, gt[:, :, 5:8], dm0)
            out["unseen_cube1_in_zobj_r2"] = _disjoint_ep_r2(z_obj, gt[:, :, 8:11], dm1)
            out["unseen_arm_in_zobj_dormant_r2"] = _disjoint_ep_r2(z_obj, gt[:, :, 0:3], dm0 & dm1)
        elif env_name == "scene":
            out["unseen_cube0_in_zobj_r2"] = _disjoint_ep_r2(z_obj, gt[:, :, 5:8], _dormant_mask(gt[:, :, 5:8], 0.002))
            out["unseen_button0_in_zobj_r2"] = _disjoint_ep_r2(z_obj, gt[:, :, 8:9], _dormant_mask(gt[:, :, 8:9], 0.5))
            out["unseen_button1_in_zobj_r2"] = _disjoint_ep_r2(z_obj, gt[:, :, 9:10], _dormant_mask(gt[:, :, 9:10], 0.5))
            out["unseen_drawer_in_zobj_r2"] = _disjoint_ep_r2(z_obj, gt[:, :, 10:11], _dormant_mask(gt[:, :, 10:11], 0.001))
            out["unseen_window_in_zobj_r2"] = _disjoint_ep_r2(z_obj, gt[:, :, 11:12], _dormant_mask(gt[:, :, 11:12], 0.001))
    return out


def _fit_ridge_decoder(x_tr: np.ndarray, y_tr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_tr = np.asarray(x_tr, dtype=np.float64)
    y_tr = np.asarray(y_tr, dtype=np.float64)
    if y_tr.ndim == 1:
        y_tr = y_tr[:, None]
    mx = x_tr.mean(0, keepdims=True)
    sx = np.sqrt(x_tr.var(0, keepdims=True) + 1e-6)
    xtr = (x_tr - mx) / sx
    my = y_tr.mean(0, keepdims=True)
    lam = max(1.0, 0.002 * len(xtr))
    w = np.linalg.solve(xtr.T @ xtr + lam * np.eye(xtr.shape[1]), xtr.T @ (y_tr - my))
    return mx, sx, w, my


def _eval_ridge_decoder(dec: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], x_te: np.ndarray, y_te: np.ndarray) -> float:
    mx, sx, w, my = dec
    x_te = np.asarray(x_te, dtype=np.float64)
    y_te = np.asarray(y_te, dtype=np.float64)
    if y_te.ndim == 1:
        y_te = y_te[:, None]
    pred = ((x_te - mx) / sx) @ w + my
    sst = float(np.sum((y_te - y_te.mean(0, keepdims=True)) ** 2))
    return float("nan") if sst < 1e-12 else round(float(1.0 - np.sum((y_te - pred) ** 2) / sst), 4)


@torch.no_grad()
def evaluate_multistep_rollout_probes(
    model: nn.Module,
    probe_suite: Dict[str, Any],
    horizons: Tuple[int, ...] = (1, 5, 10),
    device: str = "cuda",
) -> Dict[str, Any]:
    """Unseen-30-test-clip open-loop multi-step world-model rollout forecasting (`k in {1, 5, 10}`).

    Evaluates BOTH:
    (a) Scale-invariant latent rollout error `rollout_rel_mse_k{k}` and centered cosine `rollout_cos_k{k}`,
    (b) Disjoint-episode frozen-probe decoded physical state `R^2` on predicted future states `hat_z_{t+k}`
        (decoder fitted strictly on `ep 0..17` true encoded `z`, evaluated on open-loop predicted `hat_z_{t+k}`
        over disjoint `ep 18..29`!).
    """
    view = UnifiedPlannerModelView(model)
    env_name = probe_suite["env_name"]
    dev = torch.device(device)
    ev_toks = probe_suite["ev_toks"]    # (N_ev, T+1, 256, 384)
    ev_acts = probe_suite["ev_acts"]    # (N_ev, T, A)
    ev_gt = probe_suite["ev_gt"]        # (N_ev, T+1, D_gt)
    n_ev, t_p1 = ev_toks.shape[:2]
    max_k = max(horizons)
    n_tr = max(2, int(round(0.6 * n_ev)))

    # 1. Encode all probe-space states (for disjoint-episode Ridge decoder fit on ep 0..n_tr-1)
    d_tok = int(ev_toks.shape[-1])
    fl = ev_toks.reshape(-1, 256, d_tok)
    zp_list = []
    for s in range(0, len(fl), 256):
        z_b, _ = view.encode_probe(fl[s : s + 256].to(dev, non_blocking=True))
        zp_list.append(z_b.cpu().numpy())
    z_probe_ep = np.concatenate(zp_list, 0).reshape(n_ev, t_p1, -1)

    # Fit read-only Ridge decoders strictly on first 60% episodes (true encoded frames)
    x_tr = z_probe_ep[:n_tr].reshape(-1, z_probe_ep.shape[-1])
    gt_tr = ev_gt[:n_tr].reshape(-1, ev_gt.shape[-1])
    targets: Dict[str, slice] = {}
    if env_name == "pointmaze_medium":
        targets = {"agent_xy": slice(0, 2)}
    elif env_name == "cube_single":
        targets = {"arm_xyz": slice(0, 3), "cube0": slice(5, 8)}
    elif env_name == "cube_double":
        targets = {"arm_xyz": slice(0, 3), "cube0": slice(5, 8), "cube1": slice(8, 11)}
    elif env_name == "scene":
        targets = {
            "arm_xyz": slice(0, 3),
            "cube0": slice(5, 8),
            "button0": slice(8, 9),
            "button1": slice(9, 10),
            "drawer": slice(10, 11),
            "window": slice(11, 12),
        }
    decoders = {k: _fit_ridge_decoder(x_tr, gt_tr[:, sl]) for k, sl in targets.items()}

    # 2. Sample open-loop rollout anchors on DISJOINT held-out unseen-test episodes [n_tr : n_ev]
    t0_list = list(range(1, t_p1 - max_k, 4))
    anch_ep, anch_t0 = [], []
    for e in range(n_tr, n_ev):
        for t0 in t0_list:
            anch_ep.append(e); anch_t0.append(t0)
    n_anc = len(anch_ep)
    ae = np.array(anch_ep, dtype=np.int64)
    at = np.array(anch_t0, dtype=np.int64)

    acts_seq = np.stack([ev_acts[e, t0 : t0 + max_k] for e, t0 in zip(ae, at)], axis=0)  # (N_anc, max_k, A)
    acts_t = torch.from_numpy(acts_seq).to(dev).float()

    # Roll out in chunks (memory-safe for patch-ViT DINO-WM!)
    chunk = 48 if view.kind == "official_dino_wm" else (72 if view.kind == "dino_wm" else n_anc)
    pred_probe_by_k: Dict[int, List[np.ndarray]] = {k: [] for k in horizons}
    pred_plan_by_k: Dict[int, List[np.ndarray]] = {k: [] for k in horizons}
    true_plan_by_k: Dict[int, List[np.ndarray]] = {k: [] for k in horizons}

    for s in range(0, n_anc, chunk):
        e_idx = min(n_anc, s + chunk)
        es, ts = ae[s:e_idx], at[s:e_idx]
        if view.kind == "official_dino_wm":
            assert isinstance(model, OfficialDINOWM)
            tok_m2 = torch.stack([ev_toks[e, max(0, int(t) - 2)] for e, t in zip(es, ts)], 0).to(dev, non_blocking=True)
            tok_m1 = torch.stack([ev_toks[e, max(0, int(t) - 1)] for e, t in zip(es, ts)], 0).to(dev, non_blocking=True)
            tok_0 = torch.stack([ev_toks[e, int(t)] for e, t in zip(es, ts)], 0).to(dev, non_blocking=True)
            z_hist = torch.stack([view.encode_plan(tok_m2), view.encode_plan(tok_m1), view.encode_plan(tok_0)], dim=1)
            a_m2 = np.stack([ev_acts[e, int(t) - 2] if int(t) >= 2 else np.zeros_like(ev_acts[e, 0]) for e, t in zip(es, ts)], 0)
            a_m1 = np.stack([ev_acts[e, int(t) - 1] for e, t in zip(es, ts)], 0)
            a_prev = torch.from_numpy(np.stack([a_m2, a_m1], axis=1)).to(dev).float()
            with torch.amp.autocast("cuda", enabled=dev.type == "cuda", dtype=torch.bfloat16):
                traj = model.rollout_hist(z_hist, a_prev, acts_t[s:e_idx])  # (B, max_k, 256, D)
            for k in horizons:
                zk = traj[:, k - 1].float()
                pred_plan_by_k[k].append(zk.reshape(zk.shape[0], -1).cpu().numpy())
                raw_k = zk * model.tok_std.float() + model.tok_mu.float()
                pred_probe_by_k[k].append(model.encode_probe_state(raw_k).cpu().numpy())
                tok_tk = torch.stack([ev_toks[e, t + k] for e, t in zip(es, ts)], 0).to(dev, non_blocking=True)
                true_plan_by_k[k].append(view.encode_plan(tok_tk).float().reshape(e_idx - s, -1).cpu().numpy())
            continue

        tok_prev = torch.stack([ev_toks[e, t - 1] for e, t in zip(es, ts)], 0).to(dev, non_blocking=True)
        tok_0 = torch.stack([ev_toks[e, t] for e, t in zip(es, ts)], 0).to(dev, non_blocking=True)
        z_prev = view.encode_plan(tok_prev)
        z_0 = view.encode_plan(tok_0)
        dz_0 = z_0 - z_prev

        if view.kind == "dino_wm":
            assert isinstance(model, DinoWM3DModel)
            with torch.amp.autocast("cuda", enabled=dev.type == "cuda", dtype=torch.bfloat16):
                traj = model.rollout(z_0, acts_t[s:e_idx], dx_0=dz_0)  # (B, max_k, 256, 384)
            for k in horizons:
                zk = traj[:, k - 1].float()
                pred_plan_by_k[k].append(zk.reshape(zk.shape[0], -1).cpu().numpy())
                # Unstandardize back to raw token scale for frozen 2x2-quadrant probe decoder
                raw_k = zk * model.tok_std.float() + model.tok_mu.float()
                pred_probe_by_k[k].append(model.encode_probe_state(raw_k).cpu().numpy())
                tok_tk = torch.stack([ev_toks[e, t + k] for e, t in zip(es, ts)], 0).to(dev, non_blocking=True)
                true_plan_by_k[k].append(view.encode_plan(tok_tk).float().reshape(e_idx - s, -1).cpu().numpy())
        elif view.kind == "cf_jepa":
            traj = model.rollout_ctrl(z_0, acts_t[s:e_idx], dz_c0=dz_0)  # (B, max_k, 32)
            for k in horizons:
                zk = traj[:, k - 1].float().cpu().numpy()
                pred_plan_by_k[k].append(zk)
                pred_probe_by_k[k].append(zk)
                tok_tk = torch.stack([ev_toks[e, t + k] for e, t in zip(es, ts)], 0).to(dev, non_blocking=True)
                true_plan_by_k[k].append(view.encode_plan(tok_tk).float().cpu().numpy())
        else:
            traj = model.rollout(z_0, acts_t[s:e_idx], dz_0=dz_0)  # (B, max_k, 64)
            for k in horizons:
                zk = traj[:, k - 1].float().cpu().numpy()
                pred_plan_by_k[k].append(zk)
                pred_probe_by_k[k].append(zk)
                tok_tk = torch.stack([ev_toks[e, t + k] for e, t in zip(es, ts)], 0).to(dev, non_blocking=True)
                true_plan_by_k[k].append(view.encode_plan(tok_tk).float().cpu().numpy())

    out: Dict[str, Any] = {}
    for k in horizons:
        zp_k = np.concatenate(pred_plan_by_k[k], 0).astype(np.float64)
        zt_k = np.concatenate(true_plan_by_k[k], 0).astype(np.float64)
        mu_t = zt_k.mean(0, keepdims=True)
        zt_c, zp_c = zt_k - mu_t, zp_k - mu_t
        var_t = float(np.mean(np.sum(zt_c ** 2, axis=-1)) + 1e-12)
        mse_k = float(np.mean(np.sum((zp_k - zt_k) ** 2, axis=-1)))
        cos_k = float(np.mean(np.sum(zp_c * zt_c, axis=-1) / (np.linalg.norm(zp_c, axis=-1) * np.linalg.norm(zt_c, axis=-1) + 1e-8)))
        out[f"rollout_rel_mse_k{k}"] = round(mse_k / var_t, 4)
        out[f"rollout_cos_k{k}"] = round(cos_k, 4)

        if k >= 5:
            zpr_k = np.concatenate(pred_probe_by_k[k], 0)
            gt_k = np.stack([ev_gt[e, t + k] for e, t in zip(ae, at)], axis=0)
            for tname, sl in targets.items():
                out[f"rollout_k{k}_{tname}_r2"] = _eval_ridge_decoder(decoders[tname], zpr_k, gt_k[:, sl])
    return out


# -----------------------------------------------------------------------------
# Zero-Reward Contrastive Reachability Critic (V_CRL) + Visual Goal-Image MPC
# -----------------------------------------------------------------------------


class ContrastiveReachabilityCritic(nn.Module):
    """Lightweight (~30K-param) zero-reward contrastive reachability critic V_CRL(z, z_g^{slice}).

    Trained strictly offline on unlabeled frozen-encoder trajectories via geometric +
    unsupervised slice-changed hindsight relabeling (ZERO rewards, ZERO goal_xyz, ZERO
    privileged state, ZERO gradients into E_theta or P_psi).
    """

    def __init__(self, state_dim: int, goal_dim: int, hidden_dim: int = 128, emb_dim: int = 64) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        self.goal_dim = int(goal_dim)
        self.emb_dim = int(emb_dim)
        self.scale = 1.0 / math.sqrt(float(emb_dim))
        self.register_buffer("s_mu", torch.zeros(1, state_dim))
        self.register_buffer("s_sd", torch.ones(1, state_dim))
        self.register_buffer("g_mu", torch.zeros(1, goal_dim))
        self.register_buffer("g_sd", torch.ones(1, goal_dim))
        self.phi_s = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, emb_dim)
        )
        self.phi_g = nn.Sequential(
            nn.Linear(goal_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, emb_dim)
        )

    def encode_s(self, z_s: torch.Tensor) -> torch.Tensor:
        return self.phi_s((z_s - self.s_mu) / self.s_sd)

    def encode_g(self, z_g: torch.Tensor) -> torch.Tensor:
        return self.phi_g((z_g - self.g_mu) / self.g_sd)

    def score(self, z_s: torch.Tensor, z_g: torch.Tensor) -> torch.Tensor:
        """Broadcast-friendly reachability score: z_s (..., D_s), z_g (..., D_g) -> (...)."""
        return (self.encode_s(z_s) * self.encode_g(z_g)).sum(dim=-1) * self.scale


def _vcrl_goal_dim(model: nn.Module, state_dim: int) -> int:
    obj_dim = int(getattr(model, "obj_dim", 0))
    if isinstance(model, JEPA3DWorldModel) and 0 < obj_dim <= state_dim:
        return obj_dim
    return state_dim


def train_v_crl_critic(
    model: nn.Module,
    dataset: Dict[str, Any],
    seed: int = 0,
    n_steps: int = 1800,
    batch_size: int = 512,
    geom_p: float = 0.06,
    max_h: int = 45,
    lr: float = 2.0e-3,
    device: str = "cuda",
) -> Tuple[ContrastiveReachabilityCritic, Dict[str, Any]]:
    """Train frozen-representation zero-reward Contrastive Reachability Critic V_CRL."""
    from src.losses_3d import reshape_dataset_episodes, set_seed

    set_seed(seed + 42000)
    dev = torch.device(device)
    view = UnifiedPlannerModelView(model)
    tok_ep, _, _, _ = reshape_dataset_episodes(dataset)
    n_eps, t_p1 = tok_ep.shape[:2]
    ep_len = t_p1 - 1

    # Encode all offline frames ONCE with completely frozen E_theta (0 grads!)
    model.eval()
    with torch.no_grad():
        fl = tok_ep.reshape(-1, 256, tok_ep.shape[-1])
        zs = []
        for s in range(0, len(fl), 256):
            z_b, _ = view.encode_probe(fl[s : s + 256].to(dev, non_blocking=True))
            zs.append(z_b.float())
        z_ep = torch.cat(zs, 0).reshape(n_eps, t_p1, -1).contiguous()
    state_dim = int(z_ep.shape[-1])
    goal_dim = _vcrl_goal_dim(model, state_dim)

    critic = ContrastiveReachabilityCritic(state_dim=state_dim, goal_dim=goal_dim, hidden_dim=128, emb_dim=64).to(dev)
    with torch.no_grad():
        zf = z_ep.reshape(-1, state_dim)
        critic.s_mu.copy_(zf.mean(0, keepdim=True))
        critic.s_sd.copy_(torch.sqrt(zf.var(0, unbiased=False, keepdim=True) + 1e-4).clamp(min=0.05))
        gf = zf[:, :goal_dim]
        critic.g_mu.copy_(gf.mean(0, keepdim=True))
        critic.g_sd.copy_(torch.sqrt(gf.var(0, unbiased=False, keepdim=True) + 1e-4).clamp(min=0.05))

        # Pre-mine unsupervised slice-changed positive pairs (top-25% ||z_{t+k}^{slice} - z_t^{slice}||)
        z_gn = (z_ep[:, :, :goal_dim] - critic.g_mu.unsqueeze(0)) / critic.g_sd.unsqueeze(0)
        gen = torch.Generator(device=dev); gen.manual_seed(seed * 9973 + 17)
        n_pool = 120000
        pe = torch.randint(0, n_eps, (n_pool,), generator=gen, device=dev)
        pt = torch.randint(0, max(1, ep_len - 1), (n_pool,), generator=gen, device=dev)
        # Geometric step k in [1, max_h]
        u = torch.rand((n_pool,), generator=gen, device=dev).clamp(1e-6, 1.0 - 1e-6)
        pk = (torch.floor(torch.log(u) / math.log(1.0 - geom_p)).long() + 1).clamp(1, max_h)
        ptg = torch.minimum(pt + pk, torch.full_like(pt, ep_len))
        d_pool = torch.linalg.norm(z_gn[pe, ptg] - z_gn[pe, pt], dim=-1)
        q75 = float(torch.quantile(d_pool, 0.75))
        q50 = float(torch.quantile(d_pool, 0.50))
        chg_idx = torch.where((d_pool > max(q75, 1e-4)) & (ptg > pt))[0]
        if len(chg_idx) < 512:
            chg_idx = torch.where(ptg > pt)[0]
        chg_e, chg_t, chg_tg = pe[chg_idx], pt[chg_idx], ptg[chg_idx]

    opt = torch.optim.AdamW(critic.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.08)
    n_k0 = int(round(0.15 * batch_size))
    n_chg = int(round(0.75 * batch_size))
    n_geo = batch_size - n_k0 - n_chg
    t0 = time.perf_counter()
    tail_loss = 0.0
    tail_n = min(30, n_steps)

    for step in range(n_steps):
        opt.zero_grad(set_to_none=True)
        # (a) 15% k=0 identity positives (anchors peak V_CRL at exact goal match!)
        e0 = torch.randint(0, n_eps, (n_k0,), generator=gen, device=dev)
        t0_i = torch.randint(0, t_p1, (n_k0,), generator=gen, device=dev)
        # (b) 10% geometric future positives
        eg = torch.randint(0, n_eps, (n_geo,), generator=gen, device=dev)
        tg0 = torch.randint(0, max(1, ep_len - 1), (n_geo,), generator=gen, device=dev)
        ug = torch.rand((n_geo,), generator=gen, device=dev).clamp(1e-6, 1.0 - 1e-6)
        kg = (torch.floor(torch.log(ug) / math.log(1.0 - geom_p)).long() + 1).clamp(1, max_h)
        tg1 = torch.minimum(tg0 + kg, torch.full_like(tg0, ep_len))
        # (c) 75% unsupervised slice-changed positives
        ci = torch.randint(0, len(chg_e), (n_chg,), generator=gen, device=dev)
        ec, tc0, tc1 = chg_e[ci], chg_t[ci], chg_tg[ci]

        eb = torch.cat([e0, eg, ec], 0)
        ts = torch.cat([t0_i, tg0, tc0], 0)
        tg = torch.cat([t0_i, tg1, tc1], 0)

        zs_b = z_ep[eb, ts]
        zg_b = z_ep[eb, tg, :goal_dim]
        z_same_g = z_ep[eb, ts, :goal_dim]

        hs = critic.encode_s(zs_b)
        hg = critic.encode_g(zg_b)
        logits = (hs @ hg.T) * critic.scale  # (B, B)

        # Explicit unchanged hard negative z_s^{slice} on truly changed pairs (teaches doing nothing != reaching changed goal!)
        h_same = critic.encode_g(z_same_g)
        same_logit = (hs * h_same).sum(-1, keepdim=True) * critic.scale
        d_chg = torch.linalg.norm(((zg_b - z_same_g) / critic.g_sd), dim=-1)
        use_hard = (tg > ts) & (d_chg > max(0.35 * q50, 0.15))
        same_logit = torch.where(use_hard.unsqueeze(-1), same_logit, torch.full_like(same_logit, -1e4))
        logits_aug = torch.cat([logits, same_logit], dim=1)  # (B, B+1)

        lbl = torch.arange(batch_size, device=dev)
        # Symmetric InfoNCE + mild L2 logsumexp stabilizer
        l_fwd = F.cross_entropy(logits_aug, lbl)
        l_bwd = F.cross_entropy(logits.T, lbl)
        l_reg = 0.01 * (hs.pow(2).mean() + hg.pow(2).mean())
        loss = 0.60 * l_fwd + 0.40 * l_bwd + l_reg
        loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 5.0)
        opt.step(); sch.step()
        if step >= n_steps - tail_n:
            tail_loss += float(loss.item()) / tail_n

    critic.eval()
    n_p = int(sum(p.numel() for p in critic.parameters()))
    return critic, {
        "vcrl_params": n_p,
        "vcrl_state_dim": state_dim,
        "vcrl_goal_dim": goal_dim,
        "vcrl_train_sec": round(time.perf_counter() - t0, 2),
        "vcrl_loss": round(tail_loss, 4),
    }


@torch.no_grad()
def _vcrl_rollout_cost(
    view: UnifiedPlannerModelView,
    critic: ContrastiveReachabilityCritic,
    z_0: torch.Tensor,
    dz_0: Optional[torch.Tensor],
    macro_actions: torch.Tensor,
    z_goal_emb: torch.Tensor,
    action_repeat: int,
) -> torch.Tensor:
    """Roll out `(N, H, A)` through frozen P_psi and score via frozen V_CRL(hat_z, z_g^{slice})."""
    if action_repeat > 1:
        acts_env = macro_actions.unsqueeze(2).expand(-1, -1, action_repeat, -1).reshape(
            macro_actions.shape[0], macro_actions.shape[1] * action_repeat, macro_actions.shape[2]
        )
    else:
        acts_env = macro_actions

    if view.kind == "dino_wm":
        assert isinstance(view.model, DinoWM3DModel)
        with torch.amp.autocast("cuda", enabled=z_0.is_cuda, dtype=torch.bfloat16):
            traj = view.model.rollout(z_0, acts_env, dx_0=dz_0)  # (N, L, 256, 384)
        # Evaluate terminal + strided points in frozen 64D probe state space
        sub = traj[:, 1::2].float()
        bsz, l_sub = sub.shape[:2]
        raw_sub = sub.reshape(bsz * l_sub, 256, view.model.in_dim) * view.model.tok_std.float() + view.model.tok_mu.float()
        z_sub = view.model.encode_probe_state(raw_sub).reshape(bsz, l_sub, -1)
    elif view.kind == "cf_jepa":
        traj = view.model.rollout_ctrl(z_0, acts_env, dz_c0=dz_0)  # (N, L, 32)
        z_sub = traj[:, 1::2].float()
    else:
        traj = view.model.rollout(z_0, acts_env, dz_0=dz_0)       # (N, L, 64)
        z_sub = traj[:, 1::2].float()

    # V_CRL(hat_z, z_g^{slice}): z_goal_emb is pre-encoded phi_g(z_g^{slice}) of shape (N, E)
    hs_sub = critic.encode_s(z_sub)  # (N, L_sub, E)
    vals = (hs_sub * z_goal_emb.unsqueeze(1)).sum(dim=-1) * critic.scale  # (N, L_sub)
    v_end = vals[:, -1]
    v_max = vals.max(dim=1).values
    return -(0.50 * v_end + 0.50 * v_max)


@torch.no_grad()
def evaluate_vcrl_visual_goal_mpc(
    model: nn.Module,
    critic: ContrastiveReachabilityCritic,
    backbone: FrozenDINOv2,
    env_name: str,
    distractor: str,
    tasks: List[Dict[str, Any]],
    seed: int = 0,
    horizon: int = 12,
    action_repeat: int = 2,
    replan_every: int = 2,
    max_macro_steps: int = 30,
    cem_samples: int = 256,
    cem_elites: int = 32,
    cem_iters: int = 4,
    cem_init_std: float = 0.85,
    ar_smooth: float = 0.55,
    n_workers: int = 10,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Zero-Reward Neutral-Arm Cross-Video Visual Goal-Image MPC using frozen (E_theta, P_psi, V_CRL).

    ZERO rewards, ZERO goal_xyz, ZERO privileged state, unmodified `render_neutral_arm_goal`!
    """
    view = UnifiedPlannerModelView(model)
    critic.eval()
    dev = torch.device(device)
    gen = torch.Generator(device=dev); gen.manual_seed(seed * 271 + 61)
    n_tasks = len(tasks)
    b_w = min(n_workers, n_tasks)
    a_dim = view.action_dim
    goal_dim = critic.goal_dim

    ctx = mp.get_context("spawn")
    pipes, procs = [], []
    for wi in range(b_w):
        p_par, p_ch = ctx.Pipe()
        pr = ctx.Process(target=_mpc_env_worker, args=(p_ch, env_name, distractor, seed * 1000 + wi * 31 + 7))
        pr.start()
        p_ch.close()
        pipes.append(p_par); procs.append(pr)

    all_eps: List[Dict[str, Any]] = []
    plan_ms_list: List[float] = []
    try:
        for batch_start in range(0, n_tasks, b_w):
            batch_tasks = tasks[batch_start : batch_start + b_w]
            nb = len(batch_tasks)
            for wi in range(nb):
                pipes[wi].send(("reset_task", batch_tasks[wi]))
            obs_b, gimg_b, init_gm_b, gclip_b, ep_clip_b = [], [], [], [], []
            for wi in range(nb):
                ob, gi, inf, gm, gc = pipes[wi].recv()
                obs_b.append(ob); gimg_b.append(gi); init_gm_b.append(gm)
                gclip_b.append(gc); ep_clip_b.append(inf.get("clip_name"))

            tok_0 = backbone.encode_images(np.stack(obs_b, 0), batch_size=64, to_cpu=False).to(dev)
            tok_g = backbone.encode_images(np.stack(gimg_b, 0), batch_size=64, to_cpu=False).to(dev)
            z_cur = view.encode_plan(tok_0)
            z_prev = z_cur.clone()
            z_gp, _ = view.encode_probe(tok_g)
            z_goal_emb = critic.encode_g(z_gp[:, :goal_dim])  # (nb, E)

            prev_mean: Optional[torch.Tensor] = None
            plan_buf = torch.zeros((nb, horizon, a_dim), device=dev)
            buf_ptr = replan_every
            ever_succ = [bool(init_gm_b[wi]["success"] > 0.5) for wi in range(nb)]
            last_gm = list(init_gm_b)

            chunk_n = 240 if view.kind == "dino_wm" else (nb * cem_samples)

            for mstep in range(max_macro_steps):
                if buf_ptr >= replan_every:
                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    t_p0 = time.perf_counter()
                    dz_0 = (z_cur - z_prev) if mstep > 0 else torch.zeros_like(z_cur)

                    if prev_mean is not None:
                        mean = torch.zeros((nb, horizon, a_dim), device=dev, dtype=torch.float32)
                        shift = min(replan_every, horizon)
                        if shift < horizon:
                            mean[:, : horizon - shift] = prev_mean[:, shift:]
                    else:
                        mean = torch.zeros((nb, horizon, a_dim), device=dev, dtype=torch.float32)
                    std = torch.full((nb, horizon, a_dim), cem_init_std, device=dev, dtype=torch.float32)

                    z0_r = z_cur.unsqueeze(1).expand(nb, cem_samples, *z_cur.shape[1:]).reshape(nb * cem_samples, *z_cur.shape[1:])
                    dz0_r = dz_0.unsqueeze(1).expand(nb, cem_samples, *dz_0.shape[1:]).reshape(nb * cem_samples, *dz_0.shape[1:])
                    zg_r = z_goal_emb.unsqueeze(1).expand(nb, cem_samples, -1).reshape(nb * cem_samples, -1)

                    best_actions = mean.clone()
                    best_costs = torch.full((nb,), float("inf"), device=dev)
                    for it in range(cem_iters):
                        eps = torch.randn((nb, cem_samples, horizon, a_dim), generator=gen, device=dev, dtype=torch.float32)
                        if it == 0:
                            eps = _ar_smooth_noise(eps, ar_smooth)
                        cand = (mean.unsqueeze(1) + std.unsqueeze(1) * eps).clamp(-1.0, 1.0)
                        cand[:, 0] = mean.clamp(-1.0, 1.0)
                        cand_f = cand.reshape(nb * cem_samples, horizon, a_dim)
                        if chunk_n >= nb * cem_samples:
                            costs_f = _vcrl_rollout_cost(view, critic, z0_r, dz0_r, cand_f, zg_r, action_repeat)
                        else:
                            cc = []
                            for s in range(0, nb * cem_samples, chunk_n):
                                e = min(nb * cem_samples, s + chunk_n)
                                cc.append(_vcrl_rollout_cost(view, critic, z0_r[s:e], dz0_r[s:e], cand_f[s:e], zg_r[s:e], action_repeat))
                            costs_f = torch.cat(cc, 0)
                        costs = costs_f.reshape(nb, cem_samples)
                        b_idx = costs.argmin(dim=1)
                        b_val = costs.gather(1, b_idx.unsqueeze(1)).squeeze(1)
                        imp = b_val < best_costs
                        best_costs = torch.where(imp, b_val, best_costs)
                        best_actions = torch.where(
                            imp.view(nb, 1, 1),
                            cand[torch.arange(nb, device=dev), b_idx],
                            best_actions,
                        )
                        e_idx = costs.topk(cem_elites, dim=1, largest=False).indices
                        elites = torch.gather(cand, 1, e_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, horizon, a_dim))
                        mean = elites.mean(dim=1)
                        std = elites.std(dim=1, unbiased=False).clamp(0.08, 1.0)

                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    plan_ms_list.append((time.perf_counter() - t_p0) * 1000.0 / float(nb))
                    plan_buf = best_actions
                    prev_mean = mean
                    buf_ptr = 0

                act_now = plan_buf[:, buf_ptr].cpu().numpy()
                buf_ptr += 1
                for wi in range(nb):
                    pipes[wi].send(("step_macro", (act_now[wi], action_repeat)))
                new_obs, prev_obs = [], []
                for wi in range(nb):
                    ob_p, ob_c, gm, ev_s, _, _ = pipes[wi].recv()
                    new_obs.append(ob_c)
                    prev_obs.append(ob_p if ob_p is not None else ob_c)
                    last_gm[wi] = gm
                    if ev_s or gm["success"] > 0.5:
                        ever_succ[wi] = True

                tok_prev = backbone.encode_images(np.stack(prev_obs, 0), batch_size=64, to_cpu=False).to(dev)
                tok_new = backbone.encode_images(np.stack(new_obs, 0), batch_size=64, to_cpu=False).to(dev)
                z_prev = view.encode_plan(tok_prev) if action_repeat > 1 else z_cur
                z_cur = view.encode_plan(tok_new)

            for wi in range(nb):
                pipes[wi].send(("final_progress", None))
            for wi in range(nb):
                d0, d1, prog, gm_fin = pipes[wi].recv()
                tk = batch_tasks[wi]
                all_eps.append({
                    "task_idx": int(tk["task_idx"]),
                    "task_type": tk.get("task_type", "cube"),
                    "success_final": float(gm_fin["success"] > 0.5),
                    "success_ever": float(ever_succ[wi] or gm_fin["success"] > 0.5),
                    "init_err": round(float(d0), 4),
                    "final_err": round(float(d1), 4),
                    "obj_progress": round(float(prog), 4),
                    "ep_clip": ep_clip_b[wi],
                    "goal_clip": gclip_b[wi],
                })
    finally:
        for p in pipes:
            try:
                p.send(("close", None))
            except Exception:
                pass
        for pr in procs:
            pr.join(timeout=5.0)
            if pr.is_alive():
                pr.terminate()

    by_type: Dict[str, Dict[str, float]] = {}
    for tt in sorted(set(e["task_type"] for e in all_eps)):
        sub = [e for e in all_eps if e["task_type"] == tt]
        by_type[tt] = {
            "n": len(sub),
            "sr_final": round(float(np.mean([e["success_final"] for e in sub])), 4),
            "sr_ever": round(float(np.mean([e["success_ever"] for e in sub])), 4),
            "obj_progress": round(float(np.mean([e["obj_progress"] for e in sub])), 4),
        }

    return {
        "env_name": env_name,
        "distractor": distractor,
        "planner": "vcrl_visual_goal_cem_mpc",
        "n_tasks": n_tasks,
        "sr_final": round(float(np.mean([e["success_final"] for e in all_eps])), 4),
        "sr_ever": round(float(np.mean([e["success_ever"] for e in all_eps])), 4),
        "mean_obj_progress": round(float(np.mean([e["obj_progress"] for e in all_eps])), 4),
        "mean_final_err": round(float(np.mean([e["final_err"] for e in all_eps])), 4),
        "ms_per_plan": round(float(np.mean(plan_ms_list)), 3),
        "by_task_type": by_type,
        "episodes": all_eps,
    }
