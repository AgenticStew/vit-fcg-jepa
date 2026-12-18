"""Frozen-Encoder Closed-Loop 3D Manipulation Control (`SAC + HER`, Exact JEPA-Bisim / DCS Protocol).

Strict Anti-Reward-Hacking Contract:
- World-model encoder `E_theta` is 100% FROZEN (`requires_grad=False`, `.eval()`, loaded directly
  from offline reward-free training checkpoints). ZERO gradients ever enter `E_theta`.
- Actor AND Critic receive ONLY `[z_t, goal_xyz]` (ZERO proprioception, ZERO privileged
  arm/cube coordinates ever fed to actor or critic!).
- Hindsight Experience Replay (HER, Andrychowicz et al. NeurIPS 2017) is used strictly inside
  the online training replay buffer (`train` split ONLY) to relabel achieved future cube goals
  and compute training rewards — 100% disabled at zero-shot unseen `test` evaluation.
- Downstream SAC policy is trained strictly on `distractor='none'` (Clean Gate) or `distractor='train'`
  (48 train DAVIS clips ONLY), then evaluated ZERO-SHOT on the strictly held-out 30 `test` DAVIS
  clips using unmodified OGBench physical success (`||cube_pos - goal_xyz|| <= 0.04 m`) with
  bit-for-bit deterministic restored `init_qpos` / `init_qvel`.
"""

from __future__ import annotations

import copy
import multiprocessing as mp
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ogbench.manipspace.oracles.markov.button_markov import ButtonMarkovOracle
from ogbench.manipspace.oracles.markov.cube_markov import CubeMarkovOracle
from ogbench.manipspace.oracles.markov.drawer_markov import DrawerMarkovOracle
from ogbench.manipspace.oracles.markov.window_markov import WindowMarkovOracle

from src.backbone import FrozenDINOv2
from src.baselines_3d import CFJEPA3DWorldModel, DinoWM3DModel, OfficialDINOWM
from src.envs_3d import ManipSpace3DWrapper, make_env
from src.eval_mpc_3d import _inject_oracle_target, _restore_manip_init_state, _set_manip_goal_spec
from src.losses_3d import set_seed
from src.models_3d import JEPA3DWorldModel, NullSinkPatchAdapter, VelocityDualBranchPredictor


@dataclass(frozen=True)
class FrozenSACConfig:
    action_repeat: int = 2
    max_macro_steps: int = 35       # 70 env steps per episode
    total_macro_steps: int = 16000  # ~2 min per run with 8 parallel EGL workers
    warmup_macro_steps: int = 800
    utd_ratio: int = 2              # 2 gradient updates per env macro-step
    her_frac: float = 0.50          # 50% future-achieved hindsight relabeling during RL training
    batch_size: int = 256
    hidden_dim: int = 256
    lr_actor: float = 3.0e-4
    lr_critic: float = 3.0e-4
    lr_alpha: float = 3.0e-4
    gamma: float = 0.96
    tau: float = 0.005
    n_workers: int = 8


def load_frozen_model_from_ckpt(ckpt_path: str, device: str = "cuda") -> Tuple[nn.Module, str]:
    """Reconstruct and load a strictly frozen test-time world model from Step A checkpoint."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    method = str(ck["method"])
    env_name = str(ck["env_name"])
    act_dim = 2 if env_name == "pointmaze_medium" else 5
    if method == "dino_wm":
        model: nn.Module = DinoWM3DModel(384, act_dim)
    elif method == "cf_jepa":
        model = CFJEPA3DWorldModel(action_dim=act_dim, hidden_dim=128, n_queries=16)
    else:
        model = JEPA3DWorldModel(
            NullSinkPatchAdapter(384, 64, 128, 16, spatial_demean=True, use_null_sink=True, use_bn_projector=True),
            VelocityDualBranchPredictor(64, act_dim, hidden_dim=256),
        )
    sd = {k: (v.float() if v.is_floating_point() else v) for k, v in ck["state_dict"].items()}
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, method


class _SquashedGaussianActor(nn.Module):
    def __init__(self, in_dim: int, act_dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        return self.mu(h), self.log_std(h).clamp(-5.0, 2.0)

    def sample(self, x: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        mu, log_std = self(x)
        if deterministic:
            return torch.tanh(mu), torch.zeros((x.shape[0], 1), device=x.device)
        std = log_std.exp()
        u = mu + std * torch.randn_like(mu)
        a = torch.tanh(u)
        logp = (-0.5 * (((u - mu) / (std + 1e-6)).pow(2) + 2.0 * log_std + np.log(2.0 * np.pi))).sum(-1, keepdim=True)
        logp = logp - torch.log((1.0 - a.pow(2)).clamp(min=1e-6)).sum(-1, keepdim=True)
        return a, logp


class _TwinCritic(nn.Module):
    def __init__(self, in_dim: int, act_dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(in_dim + act_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(in_dim + act_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        xa = torch.cat([x, a], dim=-1)
        return self.q1(xa), self.q2(xa)


def _sample_random_cube_goal(gt0: Dict[str, np.ndarray], rng: np.random.Generator) -> np.ndarray:
    p0 = gt0["cube_0_pos"].astype(np.float64)
    for _ in range(50):
        ang = float(rng.uniform(0.0, 2.0 * np.pi))
        dist = float(rng.uniform(0.08, 0.16))
        g = p0.copy()
        g[0] = float(np.clip(p0[0] + dist * np.cos(ang), 0.34, 0.52))
        g[1] = float(np.clip(p0[1] + dist * np.sin(ang), -0.17, 0.17))
        g[2] = 0.02
        if np.linalg.norm(g[:2] - p0[:2]) >= 0.075:
            return g
    return np.array([0.43, 0.0, 0.02], dtype=np.float64)


def _compute_her_reward_gpu(
    eef_nxt: torch.Tensor,
    cube_cur: torch.Tensor,
    cube_nxt: torch.Tensor,
    goal_xyz: torch.Tensor,
) -> torch.Tensor:
    """Vectorized GPU shaping reward for both original & HER-relabeled goals (strictly training-only!)."""
    d_ec = torch.linalg.norm(eef_nxt - cube_nxt, dim=-1)
    d_cg0 = torch.linalg.norm(cube_cur - goal_xyz, dim=-1)
    d_cg1 = torch.linalg.norm(cube_nxt - goal_xyz, dim=-1)
    succ = (d_cg1 <= 0.04).float()
    contact = (d_ec < 0.055).float()
    return (-1.5 * d_ec - 4.0 * d_cg1 + 15.0 * (d_cg0 - d_cg1) + 0.30 * contact + 3.0 * succ).unsqueeze(-1)


def _rl_env_worker(pipe, env_name: str, distractor: str, base_seed: int, gt_only: bool = False) -> None:
    os.environ["GALLIUM_DRIVER"] = "d3d12"
    os.environ["MESA_D3D12_DEFAULT_ADAPTER_NAME"] = "NVIDIA"
    os.environ["MUJOCO_GL"] = "egl"
    env = make_env(env_name, distractor=distractor, mode="task", terminate_at_goal=False, seed=base_seed)
    assert isinstance(env, ManipSpace3DWrapper)
    rng = np.random.default_rng(base_seed * 10007 + 13)
    goal_xyz = np.array([0.43, 0.0, 0.02], dtype=np.float64)
    step_in_ep = 0
    max_steps = 35
    try:
        while True:
            cmd, payload = pipe.recv()
            if cmd == "close":
                break
            elif cmd == "reset_random":
                max_steps = int(payload)
                t_seed = int(rng.integers(0, 2**31 - 1))
                obs, _ = env.reset(seed=t_seed)
                gt0 = env.get_gt_state()
                goal_xyz = _sample_random_cube_goal(gt0, rng)
                _set_manip_goal_spec(env, {"cube_xyzs": goal_xyz[None, :]})
                step_in_ep = 0
                out_obs = env.get_gt_state_vector() if gt_only else obs
                pipe.send((out_obs, goal_xyz.astype(np.float32), gt0["cube_0_pos"].astype(np.float32)))
            elif cmd == "reset_task":
                tk, max_steps = payload
                env.reset(seed=int(tk["task_seed"]), options=tk.get("reset_options"))
                obs, gspec = _restore_manip_init_state(env, tk)
                goal_xyz = gspec["cube_xyzs"][0].copy()
                gt0 = env.get_gt_state()
                d0 = float(np.linalg.norm(gt0["cube_0_pos"] - goal_xyz))
                assert d0 > 0.04, f"Task {tk.get('task_idx')} init_err={d0} <= 0.04!"
                step_in_ep = 0
                out_obs = env.get_gt_state_vector() if gt_only else obs
                pipe.send((out_obs, goal_xyz.astype(np.float32), d0))
            elif cmd == "step_macro":
                act, rep, auto_reset = payload
                act_c = np.clip(np.asarray(act, dtype=np.float32), -1.0, 1.0)
                ever_s = False
                for sub_i in range(rep):
                    if gt_only or sub_i < rep - 1:
                        env._sync_scene_options()
                        env._env.step(act_c)
                        env._step_count += 1
                    else:
                        obs, _, _, _, _ = env.step(act_c)
                    gt = env.get_gt_state()
                    if float(np.linalg.norm(gt["cube_0_pos"] - goal_xyz)) <= 0.04:
                        ever_s = True
                gt = env.get_gt_state()
                eef_n = gt["eef_pos"].astype(np.float32)
                cube_n = gt["cube_0_pos"].astype(np.float32)
                cur_dcg = float(np.linalg.norm(cube_n - goal_xyz))
                fin_s = 1.0 if cur_dcg <= 0.04 else 0.0
                step_in_ep += 1
                trunc = step_in_ep >= max_steps
                next_obs = env.get_gt_state_vector() if gt_only else obs
                reset_obs = None
                reset_goal = None
                reset_cube = None
                if trunc and auto_reset:
                    t_seed = int(rng.integers(0, 2**31 - 1))
                    r_obs, _ = env.reset(seed=t_seed)
                    gt0 = env.get_gt_state()
                    goal_xyz = _sample_random_cube_goal(gt0, rng)
                    _set_manip_goal_spec(env, {"cube_xyzs": goal_xyz[None, :]})
                    step_in_ep = 0
                    reset_obs = env.get_gt_state_vector() if gt_only else r_obs
                    reset_goal = goal_xyz.astype(np.float32)
                    reset_cube = gt0["cube_0_pos"].astype(np.float32)
                pipe.send((next_obs, eef_n, cube_n, float(trunc), ever_s, fin_s, cur_dcg, reset_obs, reset_goal, reset_cube))
    finally:
        env.close()
        pipe.close()


class _HERReplayBuffer:
    """Episode-aware GPU replay buffer supporting exact future-achieved HER goal relabeling."""

    def __init__(self, max_eps: int, ep_len: int, z_dim: int, act_dim: int, device: torch.device) -> None:
        self.max_eps = int(max_eps)
        self.ep_len = int(ep_len)
        self.device = device
        self.z_cur = torch.empty((max_eps, ep_len, z_dim), dtype=torch.float32, device=device)
        self.z_nxt = torch.empty((max_eps, ep_len, z_dim), dtype=torch.float32, device=device)
        self.act = torch.empty((max_eps, ep_len, act_dim), dtype=torch.float32, device=device)
        self.goal = torch.empty((max_eps, ep_len, 3), dtype=torch.float32, device=device)
        # Training-reward-only physics vectors (NEVER passed to actor or critic!)
        self.eef_nxt = torch.empty((max_eps, ep_len, 3), dtype=torch.float32, device=device)
        self.cube_cur = torch.empty((max_eps, ep_len, 3), dtype=torch.float32, device=device)
        self.cube_nxt = torch.empty((max_eps, ep_len, 3), dtype=torch.float32, device=device)
        self.n_eps = 0
        self.ep_ptr = 0

    def add_episode(
        self,
        zc: torch.Tensor,
        zn: torch.Tensor,
        a: torch.Tensor,
        g: torch.Tensor,
        eef_n: torch.Tensor,
        cc: torch.Tensor,
        cn: torch.Tensor,
    ) -> None:
        i = self.ep_ptr
        self.z_cur[i] = zc
        self.z_nxt[i] = zn
        self.act[i] = a
        self.goal[i] = g
        self.eef_nxt[i] = eef_n
        self.cube_cur[i] = cc
        self.cube_nxt[i] = cn
        self.ep_ptr = (self.ep_ptr + 1) % self.max_eps
        self.n_eps = min(self.max_eps, self.n_eps + 1)

    @property
    def total_transitions(self) -> int:
        return self.n_eps * self.ep_len

    def sample(self, batch_size: int, her_frac: float, gen: torch.Generator) -> Tuple[torch.Tensor, ...]:
        ei = torch.randint(0, self.n_eps, (batch_size,), generator=gen, device=self.device)
        ti = torch.randint(0, self.ep_len, (batch_size,), generator=gen, device=self.device)
        zc = self.z_cur[ei, ti]
        zn = self.z_nxt[ei, ti]
        a = self.act[ei, ti]
        g = self.goal[ei, ti].clone()
        eef_n = self.eef_nxt[ei, ti]
        cc = self.cube_cur[ei, ti]
        cn = self.cube_nxt[ei, ti]

        # Relabel `her_frac` of batch with future achieved cube_pos in the SAME episode!
        n_her = int(round(batch_size * her_frac))
        if n_her > 0:
            rem = (self.ep_len - 1) - ti[:n_her]
            off = (torch.rand((n_her,), generator=gen, device=self.device) * (rem.float() + 1.0)).long()
            tf = (ti[:n_her] + off).clamp(max=self.ep_len - 1)
            g[:n_her] = self.cube_nxt[ei[:n_her], tf]

        rew = _compute_her_reward_gpu(eef_n, cc, cn, g)
        done = torch.zeros((batch_size, 1), device=self.device)
        return zc, a, rew, zn, g, done


@torch.no_grad()
def _encode_frozen_batch(
    model: Optional[nn.Module],
    backbone: Optional[FrozenDINOv2],
    obs_list: List[np.ndarray],
    device: torch.device,
) -> torch.Tensor:
    if model is None:
        return torch.from_numpy(np.stack(obs_list, axis=0)).to(device).float()
    assert backbone is not None
    toks = backbone.encode_images(np.stack(obs_list, axis=0), batch_size=len(obs_list), to_cpu=False)
    if isinstance(model, DinoWM3DModel):
        return model.encode_probe_state(toks).float()
    with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=torch.bfloat16):
        z, _, _ = model.encode_tokens(toks)
    z = z.float()
    return z[:, : model.ctrl_dim] if isinstance(model, CFJEPA3DWorldModel) else z


@torch.no_grad()
def _fit_latent_norm_from_dataset(
    model: Optional[nn.Module],
    dataset: Dict[str, Any],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if model is None:
        gt = dataset["read_only_gt_states"].float().to(device)
        return gt.mean(0, keepdim=True), gt.std(0, keepdim=True).clamp(min=0.01)
    toks = dataset["tokens"]
    sub = torch.linspace(0, len(toks) - 1, min(4096, len(toks)), dtype=torch.long)
    zs = []
    for s in range(0, len(sub), 256):
        tb = toks[sub[s : s + 256]].to(device, non_blocking=True)
        if isinstance(model, (DinoWM3DModel, OfficialDINOWM)):
            zs.append(model.encode_probe_state(tb).float())
        else:
            with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=torch.bfloat16):
                z, _, _ = model.encode_tokens(tb)
            z = z.float()
            zs.append(z[:, : model.ctrl_dim] if isinstance(model, CFJEPA3DWorldModel) else z)
    za = torch.cat(zs, 0)
    return za.mean(0, keepdim=True), torch.sqrt(za.var(0, unbiased=False, keepdim=True) + 1e-4).clamp(min=0.05)


def train_and_eval_frozen_sac(
    model: Optional[nn.Module],
    backbone: Optional[FrozenDINOv2],
    dataset: Dict[str, Any],
    env_name: str,
    train_distractor: str,
    eval_distractor: str,
    eval_tasks: List[Dict[str, Any]],
    seed: int = 0,
    cfg: Optional[FrozenSACConfig] = None,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Train identical SAC+HER policy strictly on FROZEN `E_theta` under `train_distractor`, evaluate ZERO-SHOT on `eval_distractor`."""
    cfg = FrozenSACConfig() if cfg is None else cfg
    set_seed(seed * 1337 + 7)
    dev = torch.device(device)
    gt_only = model is None
    if model is not None:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

    z_mu, z_std = _fit_latent_norm_from_dataset(model, dataset, dev)
    z_dim = int(z_mu.shape[-1])
    goal_mu = torch.tensor([[0.43, 0.0, 0.02]], device=dev, dtype=torch.float32)
    goal_sd = torch.tensor([[0.08, 0.12, 0.05]], device=dev, dtype=torch.float32)
    obs_dim = z_dim + 3  # Strictly [z_t_norm, goal_xyz_norm] — ZERO privileged state!
    act_dim = 5

    actor = _SquashedGaussianActor(obs_dim, act_dim, cfg.hidden_dim).to(dev)
    critic = _TwinCritic(obs_dim, act_dim, cfg.hidden_dim).to(dev)
    critic_t = copy.deepcopy(critic).eval()
    for p in critic_t.parameters():
        p.requires_grad_(False)
    log_alpha = torch.tensor(np.log(0.10), device=dev, requires_grad=True)
    target_ent = -float(act_dim) * 0.8

    opt_a = torch.optim.Adam(actor.parameters(), lr=cfg.lr_actor)
    opt_c = torch.optim.Adam(critic.parameters(), lr=cfg.lr_critic)
    opt_al = torch.optim.Adam([log_alpha], lr=cfg.lr_alpha)
    max_eps = max(600, (cfg.total_macro_steps // cfg.max_macro_steps) + 50)
    buf = _HERReplayBuffer(max_eps, cfg.max_macro_steps, z_dim, act_dim, dev)
    gen = torch.Generator(device=dev); gen.manual_seed(seed * 99991 + 5)

    def _feat(z: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        return torch.cat([(z - z_mu) / z_std, (g - goal_mu) / goal_sd], dim=-1)

    ctx = mp.get_context("spawn")
    pipes, procs = [], []
    for wi in range(cfg.n_workers):
        p_par, p_ch = ctx.Pipe()
        pr = ctx.Process(target=_rl_env_worker, args=(p_ch, env_name, train_distractor, seed * 100 + wi, gt_only))
        pr.start(); p_ch.close()
        pipes.append(p_par); procs.append(pr)

    t_tr0 = time.perf_counter()
    train_ep_succs: List[float] = []
    # Per-worker episode accumulators for exact episode-level HER storage
    ep_zc = [torch.empty((cfg.max_macro_steps, z_dim), device=dev) for _ in range(cfg.n_workers)]
    ep_zn = [torch.empty((cfg.max_macro_steps, z_dim), device=dev) for _ in range(cfg.n_workers)]
    ep_a = [torch.empty((cfg.max_macro_steps, act_dim), device=dev) for _ in range(cfg.n_workers)]
    ep_g = [torch.empty((cfg.max_macro_steps, 3), device=dev) for _ in range(cfg.n_workers)]
    ep_en = [torch.empty((cfg.max_macro_steps, 3), device=dev) for _ in range(cfg.n_workers)]
    ep_cc = [torch.empty((cfg.max_macro_steps, 3), device=dev) for _ in range(cfg.n_workers)]
    ep_cn = [torch.empty((cfg.max_macro_steps, 3), device=dev) for _ in range(cfg.n_workers)]
    ep_t = [0] * cfg.n_workers

    try:
        for p in pipes:
            p.send(("reset_random", cfg.max_macro_steps))
        obs_l, goal_l, cube_l = [], [], []
        for p in pipes:
            ob, gl, cb = p.recv()
            obs_l.append(ob); goal_l.append(gl); cube_l.append(cb)

        z_cur = _encode_frozen_batch(model, backbone, obs_l, dev)
        g_cur = torch.from_numpy(np.stack(goal_l, 0)).to(dev).float()
        c_cur = torch.from_numpy(np.stack(cube_l, 0)).to(dev).float()
        ep_ever = [False] * cfg.n_workers

        n_iters = cfg.total_macro_steps // cfg.n_workers
        for it in range(n_iters):
            global_steps = it * cfg.n_workers
            if global_steps < cfg.warmup_macro_steps:
                act_t = torch.empty((cfg.n_workers, act_dim), device=dev).uniform_(-1.0, 1.0, generator=gen)
            else:
                with torch.no_grad():
                    act_t, _ = actor.sample(_feat(z_cur, g_cur), deterministic=False)
            act_np = act_t.cpu().numpy()

            for wi, p in enumerate(pipes):
                p.send(("step_macro", (act_np[wi], cfg.action_repeat, True)))

            nxt_obs_l, eef_n_l, cube_n_l, trunc_l = [], [], [], []
            rst_idx, rst_obs, rst_g, rst_c = [], [], [], []
            for wi, p in enumerate(pipes):
                no, en, cn, tr, es, _, _, ro, rg, rc = p.recv()
                nxt_obs_l.append(no); eef_n_l.append(en); cube_n_l.append(cn); trunc_l.append(tr)
                if es:
                    ep_ever[wi] = True
                if tr > 0.5:
                    train_ep_succs.append(float(ep_ever[wi]))
                    ep_ever[wi] = False
                    rst_idx.append(wi); rst_obs.append(ro); rst_g.append(rg); rst_c.append(rc)

            z_nxt = _encode_frozen_batch(model, backbone, nxt_obs_l, dev)
            en_t = torch.from_numpy(np.stack(eef_n_l, 0)).to(dev).float()
            cn_t = torch.from_numpy(np.stack(cube_n_l, 0)).to(dev).float()

            for wi in range(cfg.n_workers):
                ti = ep_t[wi]
                ep_zc[wi][ti] = z_cur[wi]
                ep_zn[wi][ti] = z_nxt[wi]
                ep_a[wi][ti] = act_t[wi]
                ep_g[wi][ti] = g_cur[wi]
                ep_en[wi][ti] = en_t[wi]
                ep_cc[wi][ti] = c_cur[wi]
                ep_cn[wi][ti] = cn_t[wi]
                ep_t[wi] += 1
                if ep_t[wi] >= cfg.max_macro_steps:
                    buf.add_episode(ep_zc[wi], ep_zn[wi], ep_a[wi], ep_g[wi], ep_en[wi], ep_cc[wi], ep_cn[wi])
                    ep_t[wi] = 0

            z_cur, c_cur = z_nxt, cn_t
            if rst_idx:
                z_rst = _encode_frozen_batch(model, backbone, rst_obs, dev)
                g_rst = torch.from_numpy(np.stack(rst_g, 0)).to(dev).float()
                c_rst = torch.from_numpy(np.stack(rst_c, 0)).to(dev).float()
                for loc_i, wi in enumerate(rst_idx):
                    z_cur[wi] = z_rst[loc_i]
                    g_cur[wi] = g_rst[loc_i]
                    c_cur[wi] = c_rst[loc_i]

            if buf.total_transitions >= cfg.warmup_macro_steps:
                n_grad = cfg.n_workers * cfg.utd_ratio
                for _ in range(n_grad):
                    bzc, ba, br, bzn, bg, bd = buf.sample(cfg.batch_size, cfg.her_frac, gen)
                    bo, bno = _feat(bzc, bg), _feat(bzn, bg)
                    alpha = log_alpha.exp().detach()
                    with torch.no_grad():
                        na, nlogp = actor.sample(bno, deterministic=False)
                        tq1, tq2 = critic_t(bno, na)
                        tgt = br + (1.0 - bd) * cfg.gamma * (torch.minimum(tq1, tq2) - alpha * nlogp)
                    q1, q2 = critic(bo, ba)
                    lc = F.mse_loss(q1, tgt) + F.mse_loss(q2, tgt)
                    opt_c.zero_grad(set_to_none=True); lc.backward(); opt_c.step()

                    pa, plogp = actor.sample(bo, deterministic=False)
                    pq1, pq2 = critic(bo, pa)
                    la = (alpha * plogp - torch.minimum(pq1, pq2)).mean()
                    opt_a.zero_grad(set_to_none=True); la.backward(); opt_a.step()

                    lal = -(log_alpha * (plogp.detach() + target_ent)).mean()
                    opt_al.zero_grad(set_to_none=True); lal.backward(); opt_al.step()

                    with torch.no_grad():
                        for pt, p_cur in zip(critic_t.parameters(), critic.parameters()):
                            pt.data.mul_(1.0 - cfg.tau).add_(p_cur.data, alpha=cfg.tau)
    finally:
        for p in pipes:
            try: p.send(("close", None))
            except Exception: pass
            p.close()
        for pr in procs:
            pr.join(timeout=10)
    train_sec = round(time.perf_counter() - t_tr0, 2)

    # 2. ZERO-SHOT Evaluation on Strictly Held-Out `eval_distractor` (30 Unseen TEST DAVIS Clips!)
    actor.eval()
    n_tasks = len(eval_tasks)
    w_ev = min(5, n_tasks)
    pipes_e, procs_e = [], []
    for wi in range(w_ev):
        p_par, p_ch = ctx.Pipe()
        pr = ctx.Process(target=_rl_env_worker, args=(p_ch, env_name, eval_distractor, seed * 777 + wi, gt_only))
        pr.start(); p_ch.close()
        pipes_e.append(p_par); procs_e.append(pr)

    ep_records: List[Dict[str, Any]] = []
    t_ev0 = time.perf_counter()
    try:
        for b0 in range(0, n_tasks, w_ev):
            bt = eval_tasks[b0 : b0 + w_ev]
            bc = len(bt)
            for i in range(bc):
                pipes_e[i].send(("reset_task", (bt[i], cfg.max_macro_steps)))
            obs_l, goal_l, d0_l = [], [], []
            for i in range(bc):
                ob, gl, d0 = pipes_e[i].recv()
                obs_l.append(ob); goal_l.append(gl); d0_l.append(d0)
            z_cur = _encode_frozen_batch(model, backbone, obs_l, dev)
            g_cur = torch.from_numpy(np.stack(goal_l, 0)).to(dev).float()
            ever_l = [False] * bc
            fin_l = [0.0] * bc
            d1_l = list(d0_l)

            for _ in range(cfg.max_macro_steps):
                with torch.no_grad():
                    act_np = actor.sample(_feat(z_cur, g_cur), deterministic=True)[0].cpu().numpy()
                for i in range(bc):
                    pipes_e[i].send(("step_macro", (act_np[i], cfg.action_repeat, False)))
                nxt_l = []
                for i in range(bc):
                    no, _, _, _, es, fs, cur_d, _, _, _ = pipes_e[i].recv()
                    nxt_l.append(no)
                    if es: ever_l[i] = True
                    fin_l[i] = float(fs)
                    d1_l[i] = float(cur_d)
                z_cur = _encode_frozen_batch(model, backbone, nxt_l, dev)

            for i in range(bc):
                prog = float(np.clip((d0_l[i] - d1_l[i]) / max(d0_l[i], 1e-6), -1.0, 1.0))
                ep_records.append({
                    "task_idx": bt[i]["task_idx"],
                    "ever_success": float(ever_l[i] or fin_l[i] > 0.5),
                    "final_success": float(fin_l[i]),
                    "init_err": round(float(d0_l[i]), 4),
                    "final_err": round(float(d1_l[i]), 4),
                    "obj_progress": round(prog, 4),
                })
    finally:
        for p in pipes_e:
            try: p.send(("close", None))
            except Exception: pass
            p.close()
        for pr in procs_e:
            pr.join(timeout=10)

    return {
        "train_distractor": train_distractor,
        "eval_distractor": eval_distractor,
        "train_sec": train_sec,
        "eval_sec": round(time.perf_counter() - t_ev0, 2),
        "train_tail50_ever_sr": round(float(np.mean(train_ep_succs[-50:])), 4) if train_ep_succs else 0.0,
        "ever_success_rate": round(float(np.mean([r["ever_success"] for r in ep_records])), 4),
        "final_success_rate": round(float(np.mean([r["final_success"] for r in ep_records])), 4),
        "mean_final_err": round(float(np.mean([r["final_err"] for r in ep_records])), 4),
        "mean_obj_progress": round(float(np.mean([r["obj_progress"] for r in ep_records])), 4),
        "episodes": ep_records,
    }


# -----------------------------------------------------------------------------
# Frozen-Encoder Downstream Visuomotor BC Control Probe (R3M / VC-1 / V-JEPA 2 Protocol)
# -----------------------------------------------------------------------------
# Anti-Reward-Hacking & Scientific Integrity Contract:
# - World-model encoder `E_theta` is 100% FROZEN (`requires_grad=False`, `.eval()`, loaded
#   directly from offline reward-free training checkpoints). ZERO gradients ever enter `E_theta`.
# - Downstream visuomotor control probe `pi_psi([z_t, dz_t, goal_cond]) -> a_t` receives ONLY
#   frozen visual latent `(z_t, dz_t)` plus explicit target task coordinate `goal_cond`
#   (`goal_xyz` for `cube_single`, `[active_onehot, goal_xyz]` for `cube_double`) — ZERO
#   proprioception, ZERO privileged current arm/cube state, ZERO test DAVIS clips in demos,
#   and ZERO task overlap between BC demonstrations and deterministic held-out evaluation tasks!
# -----------------------------------------------------------------------------


def _bc_demo_worker(args: Tuple[str, str, List[int]]) -> List[Dict[str, np.ndarray]]:
    """Collect goal-directed CubeMarkovOracle demos strictly on `none` or `train` DAVIS (ZERO test clips!)."""
    env_name, distractor, ep_seeds = args
    assert distractor in ("none", "train"), f"ANTI-LEAKAGE: demo distractor must be none/train, got {distractor}"
    os.environ["GALLIUM_DRIVER"] = "d3d12"
    os.environ["MESA_D3D12_DEFAULT_ADAPTER_NAME"] = "NVIDIA"
    os.environ["MUJOCO_GL"] = "egl"
    env = make_env(env_name, distractor=distractor, mode="task", terminate_at_goal=False, seed=ep_seeds[0])
    assert isinstance(env, ManipSpace3DWrapper)
    orc = CubeMarkovOracle(env=env._env, min_norm=0.4)
    out: List[Dict[str, np.ndarray]] = []
    try:
        for ei, eseed in enumerate(ep_seeds):
            rng = np.random.default_rng(eseed)
            for attempt in range(15):
                obs, _ = env.reset(seed=int(eseed + attempt * 31))
                gt0 = env.get_gt_state()
                n_c = env._u._num_cubes
                act_c = (ei + attempt) % n_c
                cube_xyzs = np.stack([gt0[f"cube_{i}_pos"].astype(np.float64) for i in range(n_c)], axis=0)
                p0 = cube_xyzs[act_c].copy()
                ang = float(rng.uniform(0.0, 2.0 * np.pi))
                dist_m = float(rng.uniform(0.08, 0.16))
                p_tar = p0.copy()
                p_tar[0] = float(np.clip(p0[0] + dist_m * np.cos(ang), 0.34, 0.52))
                p_tar[1] = float(np.clip(p0[1] + dist_m * np.sin(ang), -0.17, 0.17))
                p_tar[2] = 0.02
                if np.linalg.norm(p_tar[:2] - p0[:2]) < 0.075:
                    continue
                if n_c == 2 and np.linalg.norm(p_tar[:2] - cube_xyzs[1 - act_c][:2]) < 0.075:
                    continue
                cube_xyzs[act_c] = p_tar
                gspec = {"cube_xyzs": cube_xyzs, "active_cube_idx": act_c}
                _set_manip_goal_spec(env, gspec)
                if env.get_goal_metrics()["success"] > 0.5:
                    continue

                oinfo = _inject_oracle_target(env, env._u.compute_ob_info(), gspec, "cube")
                orc.reset(obs, oinfo)
                imgs, acts, gts = [obs], [], [env.get_gt_state_vector()]
                solved = False
                for _ in range(60):
                    act = np.clip(orc.select_action(obs, oinfo) + rng.normal(0.0, 0.04, 5), -1.0, 1.0).astype(np.float32)
                    acts.append(act)
                    obs, _, _, _, _ = env.step(act)
                    oinfo = _inject_oracle_target(env, env._u.compute_ob_info(), gspec, "cube")
                    imgs.append(obs); gts.append(env.get_gt_state_vector())
                    if env.get_goal_metrics()["success"] > 0.5:
                        solved = True
                        for hi in range(10):
                            a_hold = np.array([0.0, 0.0, 0.15 if hi < 5 else 0.0, 0.0, -1.0], dtype=np.float32)
                            acts.append(a_hold)
                            obs, _, _, _, _ = env.step(a_hold)
                            imgs.append(obs); gts.append(env.get_gt_state_vector())
                        break
                if solved:
                    g_cond = p_tar.astype(np.float32) if n_c == 1 else np.concatenate([np.eye(2, dtype=np.float32)[act_c], p_tar.astype(np.float32)], 0)
                    out.append({
                        "imgs": np.stack(imgs[:-1], 0),
                        "prev_imgs": np.stack([imgs[0]] + imgs[:-2], 0),
                        "acts": np.stack(acts, 0),
                        "gts": np.stack(gts[:-1], 0),
                        "prev_gts": np.stack([gts[0]] + gts[:-2], 0),
                        "goal_cond": np.repeat(g_cond[None, :], len(acts), axis=0),
                    })
                    break
    finally:
        env.close()
    return out


def collect_bc_demos(env_name: str, distractor: str, n_demos: int, backbone: FrozenDINOv2, seed: int = 1234) -> Dict[str, Any]:
    """Collect `n_demos` verified demonstrations strictly on `none`/`train` DAVIS and encode ONCE via FrozenDINOv2."""
    assert distractor in ("none", "train"), f"ANTI-LEAKAGE: demo distractor must be none/train, got {distractor}"
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    all_seeds = [int(rng.integers(0, 2**30)) for _ in range(n_demos)]
    n_w = 8
    chunks = [all_seeds[i::n_w] for i in range(n_w)]
    ctx = mp.get_context("spawn")
    with ctx.Pool(n_w) as pool:
        ep_lists = pool.map(_bc_demo_worker, [(env_name, distractor, c) for c in chunks])
    eps = [ep for sub in ep_lists for ep in sub]
    imgs = np.concatenate([e["imgs"] for e in eps], 0)
    prev_imgs = np.concatenate([e["prev_imgs"] for e in eps], 0)
    acts = np.concatenate([e["acts"] for e in eps], 0)
    gts = np.concatenate([e["gts"] for e in eps], 0)
    prev_gts = np.concatenate([e["prev_gts"] for e in eps], 0)
    gcond = np.concatenate([e["goal_cond"] for e in eps], 0)

    toks = backbone.encode_images(imgs, batch_size=128, to_cpu=True)
    prev_toks = backbone.encode_images(prev_imgs, batch_size=128, to_cpu=True)
    print(f"  Collected {len(eps)}/{n_demos} demos ({len(acts)} transitions) for ({env_name}, {distractor}) in {time.perf_counter()-t0:.1f}s", flush=True)
    return {
        "toks": toks,
        "prev_toks": prev_toks,
        "acts": torch.from_numpy(acts).float(),
        "gts": torch.from_numpy(gts).float(),
        "prev_gts": torch.from_numpy(prev_gts).float(),
        "goal_cond": torch.from_numpy(gcond).float(),
    }


@torch.no_grad()
def _encode_tokens_frozen_bc(model: nn.Module, toks: torch.Tensor, device: torch.device) -> torch.Tensor:
    zs = []
    for s in range(0, len(toks), 256):
        tb = toks[s : s + 256].to(device, non_blocking=True)
        if isinstance(model, (DinoWM3DModel, OfficialDINOWM)):
            zs.append(model.encode_probe_state(tb).float())
        else:
            with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=torch.bfloat16):
                z, _, _ = model.encode_tokens(tb)
            z = z.float()
            zs.append(z[:, : model.ctrl_dim] if isinstance(model, CFJEPA3DWorldModel) else z)
    return torch.cat(zs, 0)


def _bc_eval_worker(pipe, env_name: str, distractor: str, base_seed: int, gt_only: bool = False) -> None:
    os.environ["GALLIUM_DRIVER"] = "d3d12"
    os.environ["MESA_D3D12_DEFAULT_ADAPTER_NAME"] = "NVIDIA"
    os.environ["MUJOCO_GL"] = "egl"
    env = make_env(env_name, distractor=distractor, mode="task", terminate_at_goal=False, seed=base_seed)
    assert isinstance(env, ManipSpace3DWrapper)
    try:
        while True:
            cmd, payload = pipe.recv()
            if cmd == "close":
                break
            elif cmd == "reset_task":
                tk = payload
                env.reset(seed=int(tk["task_seed"]), options=tk.get("reset_options"))
                obs, gspec = _restore_manip_init_state(env, tk)
                n_c = env._u._num_cubes
                act_c = int(gspec.get("active_cube_idx", 0))
                p_tar = gspec["cube_xyzs"][act_c].astype(np.float32)
                g_cond = p_tar if n_c == 1 else np.concatenate([np.eye(2, dtype=np.float32)[act_c], p_tar], 0)
                gt0 = env.get_gt_state()
                d0 = float(np.linalg.norm(gt0[f"cube_{act_c}_pos"] - p_tar))
                assert d0 > 0.04, f"Task {tk['task_idx']} already solved at t=0 (d0={d0})"
                out_obs = env.get_gt_state_vector() if gt_only else obs
                pipe.send((out_obs, g_cond, d0, act_c, p_tar))
            elif cmd == "step":
                act = np.clip(np.asarray(payload, dtype=np.float32), -1.0, 1.0)
                obs, _, _, _, _ = env.step(act)
                gm = env.get_goal_metrics()
                gt = env.get_gt_state()
                out_obs = env.get_gt_state_vector() if gt_only else obs
                pipe.send((out_obs, gm, gt))
    finally:
        env.close()
        pipe.close()


def train_and_eval_frozen_bc(
    model: Optional[nn.Module],
    backbone: Optional[FrozenDINOv2],
    demos: Dict[str, Any],
    env_name: str,
    eval_distractor: str,
    eval_tasks: List[Dict[str, Any]],
    seed: int = 0,
    n_steps: int = 2400,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Train identical frozen-encoder visuomotor BC probe `pi([z_t, dz_t, goal_cond]) -> a_t` & evaluate zero-shot.

    Zero gradients ever enter `model` (100% frozen). `goal_cond` provides ONLY the target coordinate
    (downstream visuomotor control probe); current arm/cube state comes strictly from frozen `z_t`.
    """
    set_seed(seed * 4099 + 17)
    dev = torch.device(device)
    gt_only = model is None
    t0 = time.perf_counter()

    if gt_only:
        z_cur = demos["gts"].to(dev).float()
        z_prv = demos["prev_gts"].to(dev).float()
    else:
        assert model is not None
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        z_cur = _encode_tokens_frozen_bc(model, demos["toks"], dev)
        z_prv = _encode_tokens_frozen_bc(model, demos["prev_toks"], dev)

    acts = demos["acts"].to(dev).float()
    gcond = demos["goal_cond"].to(dev).float()

    z_mu = z_cur.mean(0, keepdim=True)
    z_sd = torch.sqrt(z_cur.var(0, unbiased=False, keepdim=True) + 1e-4).clamp(min=0.05)
    g_mu = gcond.mean(0, keepdim=True)
    g_sd = torch.sqrt(gcond.var(0, unbiased=False, keepdim=True) + 1e-4).clamp(min=0.05)

    def _feat(zc: torch.Tensor, zp: torch.Tensor, gc_t: torch.Tensor) -> torch.Tensor:
        return torch.cat([(zc - z_mu) / z_sd, ((zc - zp) / z_sd).clamp(-5.0, 5.0), (gc_t - g_mu) / g_sd], dim=-1)

    x_all = _feat(z_cur, z_prv, gcond)
    in_dim = x_all.shape[-1]
    policy = nn.Sequential(
        nn.Linear(in_dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.10),
        nn.Linear(256, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.10),
        nn.Linear(256, 5),
    ).to(dev)

    opt = torch.optim.AdamW(policy.parameters(), lr=1.0e-3, weight_decay=5e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=1e-4)
    gen = torch.Generator(device=dev); gen.manual_seed(seed * 8191 + 3)
    n_tr = len(x_all)
    loss_tail = 0.0
    for st in range(n_steps):
        idx = torch.randint(0, n_tr, (256,), generator=gen, device=dev)
        xb = x_all[idx] + 0.05 * torch.randn((256, in_dim), generator=gen, device=dev)
        pred = torch.tanh(policy(xb))
        loss = (pred - acts[idx]).pow(2).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
        if st >= n_steps - 40:
            loss_tail += float(loss) / 40.0
    policy.eval()
    train_sec = round(time.perf_counter() - t0, 2)

    n_tasks = len(eval_tasks)
    w_ev = min(5, n_tasks)
    ctx = mp.get_context("spawn")
    pipes, procs = [], []
    for wi in range(w_ev):
        p_par, p_ch = ctx.Pipe()
        pr = ctx.Process(target=_bc_eval_worker, args=(p_ch, env_name, eval_distractor, seed * 333 + wi, gt_only))
        pr.start(); p_ch.close()
        pipes.append(p_par); procs.append(pr)

    t_ev0 = time.perf_counter()
    ep_records: List[Dict[str, Any]] = []
    try:
        for b0 in range(0, n_tasks, w_ev):
            bt = eval_tasks[b0 : b0 + w_ev]
            bc = len(bt)
            for i in range(bc):
                pipes[i].send(("reset_task", bt[i]))
            obs_l, gcond_l, d0_l, act_c_l, ptar_l = [], [], [], [], []
            for i in range(bc):
                ob, gc_i, d0, ac, pt = pipes[i].recv()
                obs_l.append(ob); gcond_l.append(gc_i); d0_l.append(d0); act_c_l.append(ac); ptar_l.append(pt)

            def _enc(ol: List[np.ndarray]) -> torch.Tensor:
                if gt_only:
                    return torch.from_numpy(np.stack(ol, 0)).to(dev).float()
                assert backbone is not None and model is not None
                tk_b = backbone.encode_images(np.stack(ol, 0), batch_size=len(ol), to_cpu=False)
                return _encode_tokens_frozen_bc(model, tk_b, dev)

            zc = _enc(obs_l)
            zp = zc.clone()
            gc_t = torch.from_numpy(np.stack(gcond_l, 0)).to(dev).float()
            ever_s = [False] * bc
            ever_act_c = [False] * bc
            fin_gm = [None] * bc
            fin_gt = [None] * bc

            for _ in range(70):
                with torch.no_grad():
                    a_np = torch.tanh(policy(_feat(zc, zp, gc_t))).cpu().numpy()
                for i in range(bc):
                    pipes[i].send(("step", a_np[i]))
                nxt_l = []
                for i in range(bc):
                    ob_n, gm_n, gt_n = pipes[i].recv()
                    nxt_l.append(ob_n)
                    fin_gm[i], fin_gt[i] = gm_n, gt_n
                    if gm_n["success"] > 0.5:
                        ever_s[i] = True
                    if float(np.linalg.norm(gt_n[f"cube_{act_c_l[i]}_pos"] - ptar_l[i])) <= 0.04:
                        ever_act_c[i] = True
                zp = zc
                zc = _enc(nxt_l)

            for i in range(bc):
                ac = act_c_l[i]
                d1 = float(np.linalg.norm(fin_gt[i][f"cube_{ac}_pos"] - ptar_l[i]))
                prog = float(np.clip((d0_l[i] - d1) / max(d0_l[i], 1e-6), -1.0, 1.0))
                rec: Dict[str, Any] = {
                    "task_idx": bt[i]["task_idx"],
                    "ever_success": float(ever_s[i] or fin_gm[i]["success"] > 0.5),
                    "final_success": float(fin_gm[i]["success"]),
                    "init_err": round(float(d0_l[i]), 4),
                    "final_err": round(float(d1), 4),
                    "obj_progress": round(prog, 4),
                }
                if env_name == "cube_double":
                    rec["active_cube_ever_success"] = float(ever_act_c[i])
                    rec["other_cube_dist"] = round(float(fin_gm[i][f"cube_{1 - ac}_dist"]), 4)
                ep_records.append(rec)
    finally:
        for p in pipes:
            try: p.send(("close", None))
            except Exception: pass
            p.close()
        for pr in procs:
            pr.join(timeout=10)

    out: Dict[str, Any] = {
        "protocol": "frozen_encoder_downstream_visuomotor_bc_probe",
        "encoder_frozen": True,
        "goal_cond_type": "goal_xyz" if env_name == "cube_single" else "active_onehot_plus_goal_xyz",
        "eval_distractor": eval_distractor,
        "train_sec": train_sec,
        "eval_sec": round(time.perf_counter() - t_ev0, 2),
        "bc_final_mse": round(loss_tail, 5),
        "ever_success_rate": round(float(np.mean([r["ever_success"] for r in ep_records])), 4),
        "final_success_rate": round(float(np.mean([r["final_success"] for r in ep_records])), 4),
        "mean_final_err": round(float(np.mean([r["final_err"] for r in ep_records])), 4),
        "mean_obj_progress": round(float(np.mean([r["obj_progress"] for r in ep_records])), 4),
        "episodes": ep_records,
    }
    if env_name == "cube_double":
        out["active_cube_ever_sr"] = round(float(np.mean([r["active_cube_ever_success"] for r in ep_records])), 4)
        out["mean_other_cube_dist"] = round(float(np.mean([r["other_cube_dist"] for r in ep_records])), 4)
    return out


# -----------------------------------------------------------------------------
# Upgraded Action-Chunked History BC Head (4-Frame History + Chunk=4 + 3x512 ResLN)
# -----------------------------------------------------------------------------
# Identical Anti-Reward-Hacking Contract:
# - E_theta 100% frozen (0 grads), ZERO proprioception, ZERO privileged current state,
#   ZERO test DAVIS clips in demos, ZERO task overlap with eval.
# -----------------------------------------------------------------------------


def _build_goal_cond_vector(env_name: str, gspec: Dict[str, Any], task_type: str = "cube") -> np.ndarray:
    """Pure target-spec goal conditioning vector (ZERO current arm/object state!)."""
    if env_name == "cube_single":
        return gspec["cube_xyzs"][0].astype(np.float32)
    if env_name == "cube_double":
        act_c = int(gspec.get("active_cube_idx", 0))
        return np.concatenate([np.eye(2, dtype=np.float32)[act_c], gspec["cube_xyzs"][act_c].astype(np.float32)], 0)
    # Scene (4 task types: cube, drawer, window, button) -> 11D pure target vector
    t_idx = {"cube": 0, "drawer": 1, "window": 2, "button": 3}[task_type]
    oh = np.eye(4, dtype=np.float32)[t_idx]
    c_tar = gspec["cube_xyzs"][0].astype(np.float32) if task_type == "cube" else np.zeros(3, dtype=np.float32)
    d_tar = np.array([float(gspec["drawer_pos"]) if task_type == "drawer" else 0.0], dtype=np.float32)
    w_tar = np.array([float(gspec["window_pos"]) if task_type == "window" else 0.0], dtype=np.float32)
    b_tar = np.zeros(2, dtype=np.float32)
    if task_type == "button":
        bi = int(gspec.get("active_button_idx", 0))
        b_tar[bi] = 1.0 if int(gspec["button_states"][bi]) == 1 else -1.0
    return np.concatenate([oh, c_tar, d_tar, w_tar, b_tar], 0)


def _bc_chunk_demo_worker(args: Tuple[str, str, List[int], bool]) -> List[Dict[str, np.ndarray]]:
    """Collect verified oracle demos for chunked history BC strictly on `none`/`train` DAVIS."""
    env_name, distractor, ep_seeds, gt_only = args
    assert distractor in ("none", "train"), f"ANTI-LEAKAGE: demo distractor must be none/train, got {distractor}"
    os.environ["GALLIUM_DRIVER"] = "d3d12"
    os.environ["MESA_D3D12_DEFAULT_ADAPTER_NAME"] = "NVIDIA"
    os.environ["MUJOCO_GL"] = "egl"
    env = make_env(env_name, distractor=distractor, mode="task", terminate_at_goal=False, seed=ep_seeds[0])
    assert isinstance(env, ManipSpace3DWrapper)
    env.reset(seed=int(ep_seeds[0]))  # Ensure wrapper fields (including `_goal_data` for scene) are initialized!
    orc_cube = CubeMarkovOracle(env=env._env, min_norm=0.4)
    orc_drw = DrawerMarkovOracle(env=env._env, min_norm=0.4) if env_name == "scene" else None
    orc_win = WindowMarkovOracle(env=env._env, min_norm=0.4) if env_name == "scene" else None
    orc_btn = ButtonMarkovOracle(env=env._env, min_norm=0.4) if env_name == "scene" else None
    scene_types = ["cube", "drawer", "window", "button"]
    out: List[Dict[str, np.ndarray]] = []
    try:
        for ei, eseed in enumerate(ep_seeds):
            rng = np.random.default_rng(eseed)
            ttype = scene_types[ei % 4] if env_name == "scene" else "cube"
            for attempt in range(25):
                reset_opts = None
                if env_name == "scene":
                    tid = 1 if ttype in ("drawer", "window") else int((ei + attempt) % 3) + 1
                    reset_opts = {"task_id": tid}
                if gt_only:
                    env._env.reset(seed=int(eseed + attempt * 31), options=reset_opts)
                    env._step_count = 0
                    obs = None
                else:
                    obs, _ = env.reset(seed=int(eseed + attempt * 31), options=reset_opts)
                gt0 = env.get_gt_state()
                n_c = env._u._num_cubes
                gspec: Dict[str, Any] = {
                    "cube_xyzs": np.stack([gt0[f"cube_{i}_pos"].astype(np.float64) for i in range(n_c)], axis=0)
                }
                if env_name == "scene":
                    gspec["button_states"] = gt0["button_states"].astype(int).copy()
                    gspec["drawer_pos"] = float(gt0["drawer_pos"][0])
                    gspec["window_pos"] = float(gt0["window_pos"][0])

                if ttype == "cube":
                    act_c = (ei + attempt) % n_c
                    p0 = gspec["cube_xyzs"][act_c].copy()
                    ang = float(rng.uniform(0.0, 2.0 * np.pi))
                    dist_m = float(rng.uniform(0.08, 0.16))
                    p_tar = p0.copy()
                    p_tar[0] = float(np.clip(p0[0] + dist_m * np.cos(ang), 0.34, 0.52))
                    p_tar[1] = float(np.clip(p0[1] + dist_m * np.sin(ang), -0.17, 0.17))
                    p_tar[2] = 0.02
                    if np.linalg.norm(p_tar[:2] - p0[:2]) < 0.075:
                        continue
                    if n_c == 2 and np.linalg.norm(p_tar[:2] - gspec["cube_xyzs"][1 - act_c][:2]) < 0.075:
                        continue
                    gspec["cube_xyzs"][act_c] = p_tar
                    gspec["active_cube_idx"] = act_c
                    orc = orc_cube
                elif ttype == "drawer":
                    cur = float(gt0["drawer_pos"][0])
                    gspec["drawer_pos"] = -0.16 if cur > -0.08 else 0.0
                    if int(gt0["button_states"][0]) == 0:
                        continue
                    orc = orc_drw
                elif ttype == "window":
                    cur = float(gt0["window_pos"][0])
                    gspec["window_pos"] = 0.20 if cur < 0.10 else 0.0
                    if int(gt0["button_states"][1]) == 0:
                        continue
                    orc = orc_win
                else:
                    bi = ((ei // 4) + attempt) % 2
                    gspec["active_button_idx"] = bi
                    gspec["button_states"][bi] = 1 - int(gt0["button_states"][bi])
                    orc = orc_btn

                _set_manip_goal_spec(env, gspec)
                if env.get_goal_metrics()["success"] > 0.5:
                    continue
                oinfo = _inject_oracle_target(env, env._u.compute_ob_info(), gspec, ttype)
                assert orc is not None
                orc.reset(obs, oinfo)
                imgs = [] if gt_only else [obs]
                gts = [env.get_gt_state_vector()]
                acts: List[np.ndarray] = []
                solved = False
                for _ in range(60):
                    act = np.clip(orc.select_action(obs, oinfo) + rng.normal(0.0, 0.025, 5), -1.0, 1.0).astype(np.float32)
                    acts.append(act)
                    if gt_only:
                        env._sync_scene_options()
                        env._env.step(act)
                        env._step_count += 1
                    else:
                        obs, _, _, _, _ = env.step(act)
                        imgs.append(obs)
                    oinfo = _inject_oracle_target(env, env._u.compute_ob_info(), gspec, ttype)
                    gts.append(env.get_gt_state_vector())
                    if env.get_goal_metrics()["success"] > 0.5:
                        solved = True
                        for hi in range(10):
                            a_hold = np.array([0.0, 0.0, 0.15 if hi < 5 else 0.0, 0.0, -1.0], dtype=np.float32)
                            acts.append(a_hold)
                            if gt_only:
                                env._sync_scene_options()
                                env._env.step(a_hold)
                                env._step_count += 1
                            else:
                                obs, _, _, _, _ = env.step(a_hold)
                                imgs.append(obs)
                            gts.append(env.get_gt_state_vector())
                        break
                if solved:
                    gc_vec = _build_goal_cond_vector(env_name, gspec, ttype)
                    rec: Dict[str, np.ndarray] = {
                        "acts": np.stack(acts, 0),
                        "gts": np.stack(gts[:-1], 0),
                        "goal_cond": np.repeat(gc_vec[None, :], len(acts), axis=0),
                    }
                    if not gt_only:
                        rec["imgs"] = np.stack(imgs[:-1], 0)
                    out.append(rec)
                    break
    finally:
        env.close()
    return out


def collect_bc_demos_chunked(
    env_name: str,
    distractor: str,
    n_demos: int,
    backbone: Optional[FrozenDINOv2],
    seed: int = 1234,
    gt_only: bool = False,
) -> Dict[str, Any]:
    """Collect `n_demos` verified episode-structured demos (compact flat storage + ep boundaries)."""
    assert distractor in ("none", "train"), f"ANTI-LEAKAGE: demo distractor must be none/train, got {distractor}"
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    all_seeds = [int(rng.integers(0, 2**30)) for _ in range(n_demos)]
    n_w = 8
    chunks = [all_seeds[i::n_w] for i in range(n_w)]
    ctx = mp.get_context("spawn")
    with ctx.Pool(n_w) as pool:
        ep_lists = pool.map(_bc_chunk_demo_worker, [(env_name, distractor, c, gt_only) for c in chunks])
    eps = [ep for sub in ep_lists for ep in sub]
    ep_lens = np.array([len(e["acts"]) for e in eps], dtype=np.int64)
    ep_starts = np.concatenate([[0], np.cumsum(ep_lens)[:-1]]).astype(np.int64)
    acts = np.concatenate([e["acts"] for e in eps], 0)
    gts = np.concatenate([e["gts"] for e in eps], 0)
    gcond = np.concatenate([e["goal_cond"] for e in eps], 0)

    toks = None
    if not gt_only:
        assert backbone is not None
        imgs = np.concatenate([e["imgs"] for e in eps], 0)
        toks = backbone.encode_images(imgs, batch_size=128, to_cpu=True)
        del imgs
    print(
        f"  Collected {len(eps)}/{n_demos} chunk-BC demos ({len(acts)} transitions, gt_only={gt_only}) "
        f"for ({env_name}, {distractor}) in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return {
        "toks": toks,
        "acts": torch.from_numpy(acts).float(),
        "gts": torch.from_numpy(gts).float(),
        "goal_cond": torch.from_numpy(gcond).float(),
        "ep_starts": torch.from_numpy(ep_starts).long(),
        "ep_lengths": torch.from_numpy(ep_lens).long(),
    }


class _ResLNChunkBCNet(nn.Module):
    """3-layer 512D Residual LayerNorm MLP predicting an open-loop action chunk (chunk_len x act_dim)."""

    def __init__(self, in_dim: int, act_dim: int = 5, chunk_len: int = 4, hidden: int = 512) -> None:
        super().__init__()
        self.act_dim = int(act_dim)
        self.chunk_len = int(chunk_len)
        self.stem = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.blk1 = nn.Sequential(nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.Dropout(0.05))
        self.blk2 = nn.Sequential(nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.Dropout(0.05))
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, chunk_len * act_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = h + self.blk1(h)
        h = h + self.blk2(h)
        return torch.tanh(self.head(h)).reshape(x.shape[0], self.chunk_len, self.act_dim)


def _bc_chunk_eval_worker(pipe, env_name: str, distractor: str, base_seed: int, gt_only: bool = False) -> None:
    os.environ["GALLIUM_DRIVER"] = "d3d12"
    os.environ["MESA_D3D12_DEFAULT_ADAPTER_NAME"] = "NVIDIA"
    os.environ["MUJOCO_GL"] = "egl"
    env = make_env(env_name, distractor=distractor, mode="task", terminate_at_goal=False, seed=base_seed)
    assert isinstance(env, ManipSpace3DWrapper)
    try:
        while True:
            cmd, payload = pipe.recv()
            if cmd == "close":
                break
            elif cmd == "reset_task":
                tk = payload
                ttype = str(tk.get("task_type", "cube"))
                env.reset(seed=int(tk["task_seed"]), options=tk.get("reset_options"))
                obs, gspec = _restore_manip_init_state(env, tk)
                g_cond = _build_goal_cond_vector(env_name, gspec, ttype)
                gm0 = env.get_goal_metrics()
                assert gm0["success"] < 0.5, f"Task {tk['task_idx']} already solved at t=0!"
                gt0 = env.get_gt_state()
                if ttype == "cube":
                    act_c = int(gspec.get("active_cube_idx", 0))
                    d0 = float(np.linalg.norm(gt0[f"cube_{act_c}_pos"] - gspec["cube_xyzs"][act_c]))
                elif ttype == "drawer":
                    d0 = abs(float(gt0["drawer_pos"][0]) - float(gspec["drawer_pos"]))
                elif ttype == "window":
                    d0 = abs(float(gt0["window_pos"][0]) - float(gspec["window_pos"]))
                else:
                    bi = int(gspec.get("active_button_idx", 0))
                    d0 = abs(float(gt0["button_states"][bi]) - float(gspec["button_states"][bi]))
                out_obs = env.get_gt_state_vector() if gt_only else obs
                pipe.send((out_obs, g_cond, d0, gspec, ttype))
            elif cmd == "step":
                act = np.clip(np.asarray(payload, dtype=np.float32), -1.0, 1.0)
                if gt_only:
                    env._sync_scene_options()
                    env._env.step(act)
                    env._step_count += 1
                    out_obs = env.get_gt_state_vector()
                else:
                    out_obs, _, _, _, _ = env.step(act)
                gm = env.get_goal_metrics()
                gt = env.get_gt_state()
                pipe.send((out_obs, gm, gt))
    finally:
        env.close()
        pipe.close()


def train_and_eval_frozen_bc_chunked(
    model: Optional[nn.Module],
    backbone: Optional[FrozenDINOv2],
    demos: Dict[str, Any],
    env_name: str,
    eval_distractor: str,
    eval_tasks: List[Dict[str, Any]],
    seed: int = 0,
    hist_len: int = 4,
    chunk_len: int = 4,
    hidden_dim: int = 512,
    n_steps: int = 4000,
    batch_size: int = 256,
    device: str = "cuda",
    save_policy_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Train & evaluate upgraded Action-Chunked History BC (`4`-frame hist + `chunk=4` + `3x512` ResLN)."""
    set_seed(seed * 4099 + 29)
    dev = torch.device(device)
    gt_only = model is None
    t0 = time.perf_counter()

    if gt_only:
        z_all = demos["gts"].to(dev).float()
    else:
        assert model is not None
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        z_all = _encode_tokens_frozen_bc(model, demos["toks"], dev)

    acts = demos["acts"].to(dev).float()
    gcond = demos["goal_cond"].to(dev).float()
    ep_starts = demos["ep_starts"].to(dev)
    ep_lens = demos["ep_lengths"].to(dev)
    n_eps = int(ep_starts.shape[0])
    z_dim = int(z_all.shape[-1])
    g_dim = int(gcond.shape[-1])

    z_mu = z_all.mean(0, keepdim=True)
    z_sd = torch.sqrt(z_all.var(0, unbiased=False, keepdim=True) + 1e-4).clamp(min=0.05)
    g_mu = gcond.mean(0, keepdim=True)
    g_sd = torch.sqrt(gcond.var(0, unbiased=False, keepdim=True) + 1e-4).clamp(min=0.05)
    zn_all = (z_all - z_mu) / z_sd
    gn_all = (gcond - g_mu) / g_sd

    # Precompute per-frame (ep_start, ep_end_incl) lookup on GPU for exact zero-cross-ep history & chunk indexing
    n_tr = int(z_all.shape[0])
    frame_s = torch.repeat_interleave(ep_starts, ep_lens)
    frame_e = torch.repeat_interleave(ep_starts + ep_lens - 1, ep_lens)
    h_off = torch.arange(-(hist_len - 1), 1, device=dev).view(1, hist_len)   # [-3, -2, -1, 0]
    c_off = torch.arange(0, chunk_len, device=dev).view(1, chunk_len)        # [0, 1, 2, 3]

    in_dim = hist_len * z_dim + g_dim
    policy = _ResLNChunkBCNet(in_dim=in_dim, act_dim=5, chunk_len=chunk_len, hidden=hidden_dim).to(dev)
    opt = torch.optim.AdamW(policy.parameters(), lr=1.0e-3, weight_decay=3e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=5e-5)
    gen = torch.Generator(device=dev); gen.manual_seed(seed * 8191 + 19)

    loss_tail = 0.0
    for st in range(n_steps):
        idx = torch.randint(0, n_tr, (batch_size,), generator=gen, device=dev)
        fs, fe = frame_s[idx].unsqueeze(1), frame_e[idx].unsqueeze(1)
        h_idx = torch.clamp(idx.unsqueeze(1) + h_off, min=fs, max=fe)
        c_idx = torch.clamp(idx.unsqueeze(1) + c_off, min=fs, max=fe)
        zh = zn_all[h_idx].reshape(batch_size, hist_len * z_dim)
        xb = torch.cat([zh, gn_all[idx]], dim=-1)
        xb = xb + 0.025 * torch.randn((batch_size, in_dim), generator=gen, device=dev)
        pred_c = policy(xb)
        loss = (pred_c - acts[c_idx]).pow(2).mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 5.0)
        opt.step(); sch.step()
        if st >= n_steps - 40:
            loss_tail += float(loss) / 40.0
    policy.eval()
    train_sec = round(time.perf_counter() - t0, 2)
    if save_policy_path is not None:
        from pathlib import Path as _P
        sp = _P(save_policy_path)
        sp.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "env_name": env_name,
                "in_dim": int(in_dim),
                "z_dim": int(z_dim),
                "g_dim": int(g_dim),
                "hist_len": int(hist_len),
                "chunk_len": int(chunk_len),
                "hidden_dim": int(hidden_dim),
                "z_mu": z_mu.detach().cpu(),
                "z_sd": z_sd.detach().cpu(),
                "g_mu": g_mu.detach().cpu(),
                "g_sd": g_sd.detach().cpu(),
                "state_dict": {k: v.detach().cpu() for k, v in policy.state_dict().items()},
            },
            str(sp),
        )

    n_tasks = len(eval_tasks)
    w_ev = min(8 if gt_only else 5, n_tasks)
    ctx = mp.get_context("spawn")
    pipes, procs = [], []
    for wi in range(w_ev):
        p_par, p_ch = ctx.Pipe()
        pr = ctx.Process(target=_bc_chunk_eval_worker, args=(p_ch, env_name, eval_distractor, seed * 333 + wi, gt_only))
        pr.start(); p_ch.close()
        pipes.append(p_par); procs.append(pr)

    t_ev0 = time.perf_counter()
    ep_records: List[Dict[str, Any]] = []
    n_chunks_ep = 18  # 18 * 4 = 72 env steps
    try:
        for b0 in range(0, n_tasks, w_ev):
            bt = eval_tasks[b0 : b0 + w_ev]
            bc = len(bt)
            for i in range(bc):
                pipes[i].send(("reset_task", bt[i]))
            obs_l, gcond_l, d0_l, gspec_l, ttype_l = [], [], [], [], []
            for i in range(bc):
                ob, gc_i, d0, gs_i, tt_i = pipes[i].recv()
                obs_l.append(ob); gcond_l.append(gc_i); d0_l.append(d0); gspec_l.append(gs_i); ttype_l.append(tt_i)

            def _enc(ol: List[np.ndarray]) -> torch.Tensor:
                if gt_only:
                    return torch.from_numpy(np.stack(ol, 0)).to(dev).float()
                assert backbone is not None and model is not None
                tk_b = backbone.encode_images(np.stack(ol, 0), batch_size=len(ol), to_cpu=False)
                return _encode_tokens_frozen_bc(model, tk_b, dev)

            z0 = (_enc(obs_l) - z_mu) / z_sd
            z_hist = z0.unsqueeze(1).repeat(1, hist_len, 1)  # (bc, hist_len, z_dim)
            gc_n = (torch.from_numpy(np.stack(gcond_l, 0)).to(dev).float() - g_mu) / g_sd
            ever_s = [False] * bc
            ever_act_c = [False] * bc
            fin_gm: List[Any] = [None] * bc
            fin_gt: List[Any] = [None] * bc

            for _ in range(n_chunks_ep):
                with torch.no_grad():
                    x_in = torch.cat([z_hist.reshape(bc, hist_len * z_dim), gc_n], dim=-1)
                    a_chunk = policy(x_in).cpu().numpy()  # (bc, chunk_len, 5)
                for cs in range(chunk_len):
                    for i in range(bc):
                        pipes[i].send(("step", a_chunk[i, cs]))
                    nxt_l = []
                    for i in range(bc):
                        ob_n, gm_n, gt_n = pipes[i].recv()
                        nxt_l.append(ob_n)
                        fin_gm[i], fin_gt[i] = gm_n, gt_n
                        if gm_n["success"] > 0.5:
                            ever_s[i] = True
                        if env_name == "cube_double":
                            ac = int(gspec_l[i].get("active_cube_idx", 0))
                            if float(np.linalg.norm(gt_n[f"cube_{ac}_pos"] - gspec_l[i]["cube_xyzs"][ac])) <= 0.04:
                                ever_act_c[i] = True
                    zn_nxt = (_enc(nxt_l) - z_mu) / z_sd
                    z_hist = torch.cat([z_hist[:, 1:], zn_nxt.unsqueeze(1)], dim=1)

            for i in range(bc):
                tt = ttype_l[i]
                gs_i = gspec_l[i]
                if tt == "cube":
                    ac = int(gs_i.get("active_cube_idx", 0))
                    d1 = float(np.linalg.norm(fin_gt[i][f"cube_{ac}_pos"] - gs_i["cube_xyzs"][ac]))
                elif tt == "drawer":
                    d1 = abs(float(fin_gt[i]["drawer_pos"][0]) - float(gs_i["drawer_pos"]))
                elif tt == "window":
                    d1 = abs(float(fin_gt[i]["window_pos"][0]) - float(gs_i["window_pos"]))
                else:
                    bi = int(gs_i.get("active_button_idx", 0))
                    d1 = abs(float(fin_gt[i]["button_states"][bi]) - float(gs_i["button_states"][bi]))
                prog = float(np.clip((d0_l[i] - d1) / max(d0_l[i], 1e-6), -1.0, 1.0))
                rec: Dict[str, Any] = {
                    "task_idx": bt[i]["task_idx"],
                    "task_type": tt,
                    "ever_success": float(ever_s[i] or fin_gm[i]["success"] > 0.5),
                    "final_success": float(fin_gm[i]["success"]),
                    "init_err": round(float(d0_l[i]), 4),
                    "final_err": round(float(d1), 4),
                    "obj_progress": round(prog, 4),
                }
                if env_name == "cube_double":
                    ac = int(gs_i.get("active_cube_idx", 0))
                    rec["active_cube_ever_success"] = float(ever_act_c[i])
                    rec["other_cube_dist"] = round(float(fin_gm[i][f"cube_{1 - ac}_dist"]), 4)
                ep_records.append(rec)
    finally:
        for p in pipes:
            try: p.send(("close", None))
            except Exception: pass
            p.close()
        for pr in procs:
            pr.join(timeout=10)

    out: Dict[str, Any] = {
        "protocol": "frozen_encoder_action_chunked_history_bc_probe",
        "encoder_frozen": True,
        "hist_len": int(hist_len),
        "chunk_len": int(chunk_len),
        "hidden_dim": int(hidden_dim),
        "n_demo_eps": int(n_eps),
        "n_demo_transitions": int(n_tr),
        "eval_distractor": eval_distractor,
        "train_sec": train_sec,
        "eval_sec": round(time.perf_counter() - t_ev0, 2),
        "bc_final_mse": round(loss_tail, 5),
        "ever_success_rate": round(float(np.mean([r["ever_success"] for r in ep_records])), 4),
        "final_success_rate": round(float(np.mean([r["final_success"] for r in ep_records])), 4),
        "mean_final_err": round(float(np.mean([r["final_err"] for r in ep_records])), 4),
        "mean_obj_progress": round(float(np.mean([r["obj_progress"] for r in ep_records])), 4),
        "episodes": ep_records,
    }
    if env_name == "cube_double":
        out["active_cube_ever_sr"] = round(float(np.mean([r["active_cube_ever_success"] for r in ep_records])), 4)
        out["mean_other_cube_dist"] = round(float(np.mean([r["other_cube_dist"] for r in ep_records])), 4)
    if env_name == "scene":
        for tt in ("cube", "drawer", "window", "button"):
            sub = [r for r in ep_records if r["task_type"] == tt]
            if sub:
                out[f"ever_sr_{tt}"] = round(float(np.mean([r["ever_success"] for r in sub])), 4)
    return out
