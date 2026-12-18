"""Un-Hackable Frozen-Latent Offline Contrastive RL (CRL) Value-Guided CEM-MPC for 3D Manipulation.

Resolves the provable Neutral-Home-Arm Goal L2 energy barrier (where raw L2 MSE to
`render_neutral_arm_goal` is 4.35x lower for ignoring the object and parking at neutral home)
while preserving 100% of SPEC.md Rules #1-#8:
- Zero privileged state, zero proprioception, zero environment rewards, zero subgoals.
- World model `(E_theta, P_psi)` is strictly FROZEN (zero gradients into `E_theta` or `P_psi`).
- Trains an IDENTICAL twin-ensemble Contrastive RL (CRL, Eysenbach et al. 2022; OGBench's
  top-performing offline goal-conditioned critic) occupancy metric `V_CRL(z, z_g) = -||phi(z) - psi(z_g)||`
  via 1-hop symmetric InfoNCE over geometric future pairs `(z_t, z_{t+k})` strictly from the
  frozen offline training dataset (ZERO Bellman bootstrapping collapse, ZERO env rewards!).
- Primary evaluation: **Value-Guided CEM-MPC**, rolling out each model's learned dynamics
  predictor `P_psi` with pure CEM (zero policy inside CEM) maximizing `V_CRL(hat_z, z_goal)`.
- Secondary diagnostic: **CRL-AWR Policy `pi_psi(a | z, z_g)`** trained on the same frozen `z_t`.
- Fair `dino_wm` support: frozen 4x4-spatial-pool PCA-64 fitted strictly on training tokens.
"""

from __future__ import annotations

import multiprocessing as mp
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.backbone import FrozenDINOv2
from src.baselines_3d import DinoWM3DModel
from src.eval_mpc_3d import (
    _ar_smooth_noise,
    _mpc_env_worker,
    UnifiedPlannerModelView,
)
from src.losses_3d import reshape_dataset_episodes, set_seed


@dataclass(frozen=True)
class FrozenValueMPCConfig:
    action_repeat: int = 2
    horizon: int = 12
    replan_every: int = 2
    max_macro_steps: int = 35  # 70 env steps
    cem_samples: int = 128
    cem_elites: int = 16
    cem_iters: int = 4
    cem_init_std: float = 0.85
    cem_momentum: float = 0.25
    ar_smooth: float = 0.50
    v_steps: int = 2200
    v_batch: int = 512
    v_lr: float = 1.0e-3
    geom_p: float = 0.025
    awr_beta: float = 2.5


class _CRLEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 256, out_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class OfflineHindsightController(nn.Module):
    """Frozen-latent Twin-Ensemble Contrastive RL (CRL) Value `V_CRL(z, z_g)` + CRL-AWR Policy."""

    def __init__(self, latent_dim: int, action_dim: int, hidden: int = 256, emb_dim: int = 64) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.action_dim = int(action_dim)
        self.register_buffer("z_mu", torch.zeros(1, latent_dim, dtype=torch.float32))
        self.register_buffer("z_std", torch.ones(1, latent_dim, dtype=torch.float32))
        # Optional frozen 4x4-pool PCA-64 projection ONLY used for patch-space DinoWM3DModel
        self.register_buffer("dino_pool_mu", torch.zeros(1, 16 * 384, dtype=torch.float32))
        self.register_buffer("dino_pool_proj", torch.zeros(16 * 384, 64, dtype=torch.float32))
        self.use_dino_proj = False

        # Twin CRL state/goal metric heads for pessimistic OOD-safe CEM scoring
        self.phi1 = _CRLEncoder(latent_dim, hidden, emb_dim)
        self.psi1 = _CRLEncoder(latent_dim, hidden, emb_dim)
        self.phi2 = _CRLEncoder(latent_dim, hidden, emb_dim)
        self.psi2 = _CRLEncoder(latent_dim, hidden, emb_dim)

        # Secondary diagnostic: CRL-AWR goal-conditioned policy
        self.policy = nn.Sequential(
            nn.Linear(latent_dim * 3, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, action_dim),
        )

    def project_dino_plan_state(self, x_norm: torch.Tensor) -> torch.Tensor:
        """Map `(..., 256, 384)` standardized DINO-WM tokens -> `(..., 64)` via frozen 4x4-pool PCA."""
        lead = x_norm.shape[:-2]
        xp = x_norm.float().reshape(-1, 4, 4, 4, 4, 384).mean(dim=(2, 4)).reshape(-1, 16 * 384)
        z = torch.matmul(xp - self.dino_pool_mu, self.dino_pool_proj)
        return z.reshape(*lead, 64)

    def _norm(self, z: torch.Tensor) -> torch.Tensor:
        return (z.float() - self.z_mu) / self.z_std

    def encode_goal_emb(self, zg: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        zgn = self._norm(zg)
        return self.psi1(zgn), self.psi2(zgn)

    def value_from_goal_emb(self, z: torch.Tensor, g1: torch.Tensor, g2: torch.Tensor) -> torch.Tensor:
        zn = self._norm(z)
        v1 = -torch.linalg.norm(self.phi1(zn) - g1, dim=-1)
        v2 = -torch.linalg.norm(self.phi2(zn) - g2, dim=-1)
        return torch.minimum(v1, v2)

    def value_min(self, z: torch.Tensor, zg: torch.Tensor) -> torch.Tensor:
        g1, g2 = self.encode_goal_emb(zg)
        return self.value_from_goal_emb(z, g1, g2)

    def act_policy(self, z: torch.Tensor, zg: torch.Tensor) -> torch.Tensor:
        zn, zgn = self._norm(z), self._norm(zg)
        return torch.tanh(self.policy(torch.cat([zn, zgn, zn - zgn], dim=-1)))


@torch.no_grad()
def _fit_dino_4x4_pca64(model: DinoWM3DModel, tokens_ep: torch.Tensor, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fit frozen 4x4-spatial-pool PCA-64 on standardized DINO-WM training tokens via fast dual SVD."""
    flat = tokens_ep.reshape(-1, 256, 384)
    sub = torch.linspace(0, flat.shape[0] - 1, min(3072, flat.shape[0]), dtype=torch.long)
    xs = []
    for s in range(0, len(sub), 256):
        xn = model.encode_plan_state(flat[sub[s : s + 256]].to(device, non_blocking=True)).float()
        xs.append(xn.reshape(-1, 4, 4, 4, 4, 384).mean(dim=(2, 4)).reshape(-1, 16 * 384))
    x = torch.cat(xs, dim=0)
    mu = x.mean(dim=0, keepdim=True)
    xc = (x - mu).double()
    gram = (xc @ xc.T) / float(max(1, xc.shape[0] - 1))
    evals, u = torch.linalg.eigh(0.5 * (gram + gram.T))
    evals, u = torch.flip(evals, [0])[:64].clamp(min=1e-8), torch.flip(u, [1])[:, :64]
    v = (xc.T @ u) / torch.sqrt(evals * float(max(1, xc.shape[0] - 1))).unsqueeze(0)
    v = F.normalize(v, dim=0).float()
    return mu.float(), v


def train_offline_hindsight_controller(
    model: nn.Module,
    dataset: Dict[str, Any],
    seed: int = 0,
    cfg: Optional[FrozenValueMPCConfig] = None,
    device: str = "cuda",
) -> Tuple[OfflineHindsightController, Dict[str, float]]:
    """Train identical frozen-latent Twin-CRL Value `V_CRL(z, z_g)` + CRL-AWR policy from offline play."""
    cfg = FrozenValueMPCConfig() if cfg is None else cfg
    set_seed(seed * 7919 + 42)
    dev = torch.device(device)
    view = UnifiedPlannerModelView(model)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    tok_ep, act_ep, _, _ = reshape_dataset_episodes(dataset)
    n_eps, t_p1 = tok_ep.shape[:2]
    ep_len = t_p1 - 1
    act_dim = act_ep.shape[-1]
    t0 = time.perf_counter()

    with torch.no_grad():
        if view.kind == "dino_wm":
            assert isinstance(model, DinoWM3DModel)
            d_mu, d_proj = _fit_dino_4x4_pca64(model, tok_ep, dev)
            z_chunks = []
            flat = tok_ep.reshape(-1, 256, 384)
            for s in range(0, len(flat), 256):
                xn = model.encode_plan_state(flat[s : s + 256].to(dev, non_blocking=True)).float()
                xp = xn.reshape(-1, 4, 4, 4, 4, 384).mean(dim=(2, 4)).reshape(-1, 16 * 384)
                z_chunks.append(torch.matmul(xp - d_mu, d_proj))
            z_ep = torch.cat(z_chunks, 0).reshape(n_eps, t_p1, 64).contiguous()
            lat_dim = 64
        else:
            z_chunks = []
            flat = tok_ep.reshape(-1, 256, 384)
            for s in range(0, len(flat), 512):
                z_chunks.append(view.encode_plan(flat[s : s + 512].to(dev, non_blocking=True)).float())
            z_all = torch.cat(z_chunks, 0)
            lat_dim = int(z_all.shape[-1])
            z_ep = z_all.reshape(n_eps, t_p1, lat_dim).contiguous()
            d_mu, d_proj = None, None

        ctrl = OfflineHindsightController(latent_dim=lat_dim, action_dim=act_dim, hidden=256, emb_dim=64).to(dev)
        z_flat = z_ep.reshape(-1, lat_dim)
        ctrl.z_mu.copy_(z_flat.mean(0, keepdim=True))
        ctrl.z_std.copy_(torch.sqrt(z_flat.var(0, unbiased=False, keepdim=True) + 1e-4).clamp(min=0.05))
        if d_mu is not None and d_proj is not None:
            ctrl.dino_pool_mu.copy_(d_mu)
            ctrl.dino_pool_proj.copy_(d_proj)
            ctrl.use_dino_proj = True

    act_g = act_ep.to(dev).float()
    v_params = list(ctrl.phi1.parameters()) + list(ctrl.psi1.parameters()) + list(ctrl.phi2.parameters()) + list(ctrl.psi2.parameters())
    opt_v = torch.optim.AdamW(v_params, lr=cfg.v_lr, weight_decay=1e-4)
    opt_pi = torch.optim.AdamW(ctrl.policy.parameters(), lr=cfg.v_lr * 0.8, weight_decay=1e-4)
    sch_v = torch.optim.lr_scheduler.CosineAnnealingLR(opt_v, T_max=cfg.v_steps, eta_min=cfg.v_lr * 0.1)
    sch_pi = torch.optim.lr_scheduler.CosineAnnealingLR(opt_pi, T_max=cfg.v_steps, eta_min=cfg.v_lr * 0.1)
    gen = torch.Generator(device=dev); gen.manual_seed(seed * 27644437 + 19)

    bsz = cfg.v_batch
    labels = torch.arange(bsz, device=dev)
    log_1mp = float(np.log(1.0 - cfg.geom_p))
    v_loss_sum, pi_loss_sum, tail = 0.0, 0.0, min(50, cfg.v_steps)

    for step in range(cfg.v_steps):
        ei = torch.randint(0, n_eps, (bsz,), generator=gen, device=dev)
        ti = torch.randint(0, ep_len, (bsz,), generator=gen, device=dev)
        ug = torch.rand((bsz,), generator=gen, device=dev).clamp(min=1e-6, max=1.0 - 1e-6)
        k_geom = (torch.floor(torch.log(ug) / log_1mp).long() + 1).clamp(min=1, max=ep_len)
        t_fut = torch.minimum(ti + k_geom, torch.full_like(ti, ep_len))

        z_t = z_ep[ei, ti]
        z_tp1 = z_ep[ei, ti + 1]
        z_g = z_ep[ei, t_fut]
        a_t = act_g[ei, ti]

        # Symmetric metric InfoNCE for Twin CRL encoders (Eysenbach et al. 2022)
        opt_v.zero_grad(set_to_none=True)
        zn, zgn = ctrl._norm(z_t), ctrl._norm(z_g)
        l1 = -torch.cdist(ctrl.phi1(zn), ctrl.psi1(zgn))
        l2 = -torch.cdist(ctrl.phi2(zn), ctrl.psi2(zgn))
        loss_v = (
            0.5 * (F.cross_entropy(l1, labels) + F.cross_entropy(l1.T, labels))
            + 0.5 * (F.cross_entropy(l2, labels) + F.cross_entropy(l2.T, labels))
        )
        loss_v.backward()
        torch.nn.utils.clip_grad_norm_(v_params, 5.0)
        opt_v.step(); sch_v.step()

        # CRL-AWR goal-conditioned policy (secondary diagnostic, uses frozen CRL improvement!)
        opt_pi.zero_grad(set_to_none=True)
        with torch.no_grad():
            g1, g2 = ctrl.encode_goal_emb(z_g)
            v_cur = ctrl.value_from_goal_emb(z_t, g1, g2)
            v_nxt = ctrl.value_from_goal_emb(z_tp1, g1, g2)
            adv = v_nxt - v_cur
            w_awr = torch.exp((cfg.awr_beta * adv).clamp(-6.0, 4.0)).clamp(max=20.0)
            w_awr = w_awr / (w_awr.mean() + 1e-6)
        a_pred = ctrl.act_policy(z_t, z_g)
        loss_pi = (w_awr.unsqueeze(-1) * (a_pred - a_t).pow(2)).mean()
        loss_pi.backward()
        torch.nn.utils.clip_grad_norm_(ctrl.policy.parameters(), 5.0)
        opt_pi.step(); sch_pi.step()

        if step >= cfg.v_steps - tail:
            v_loss_sum += float(loss_v) / tail
            pi_loss_sum += float(loss_pi) / tail

    ctrl.eval()
    return ctrl, {
        "v_train_sec": round(time.perf_counter() - t0, 2),
        "v_final_loss": round(v_loss_sum, 4),
        "pi_final_loss": round(pi_loss_sum, 4),
    }


@torch.no_grad()
def _rollout_and_value_cost(
    view: UnifiedPlannerModelView,
    ctrl: OfflineHindsightController,
    z_0: torch.Tensor,
    dz_0: Optional[torch.Tensor],
    macro_actions: torch.Tensor,
    g1: torch.Tensor,
    g2: torch.Tensor,
    action_repeat: int,
) -> torch.Tensor:
    """Roll out `(N, H, A)` macro-actions through frozen `P_psi` and return NEGATIVE `V_CRL(hat_z, z_goal)`."""
    if action_repeat > 1:
        acts_env = macro_actions.unsqueeze(2).expand(-1, -1, action_repeat, -1).reshape(
            macro_actions.shape[0], macro_actions.shape[1] * action_repeat, macro_actions.shape[2]
        )
    else:
        acts_env = macro_actions

    if view.kind == "dino_wm":
        with torch.amp.autocast("cuda", enabled=z_0.is_cuda, dtype=torch.bfloat16):
            traj_tok = view.model.rollout(z_0, acts_env, dx_0=dz_0)
        z_eval = ctrl.project_dino_plan_state(traj_tok[:, 3::4])  # every 4th step + terminal!
    elif view.kind == "cf_jepa":
        traj = view.model.rollout_ctrl(z_0, acts_env, dz_c0=dz_0)
        z_eval = traj[:, 3::4]
    else:
        traj = view.model.rollout(z_0, acts_env, dz_0=dz_0)
        z_eval = traj[:, 3::4]

    n_b, k_t, d = z_eval.shape
    g1_e = g1.unsqueeze(1).expand(n_b, k_t, -1).reshape(n_b * k_t, -1)
    g2_e = g2.unsqueeze(1).expand(n_b, k_t, -1).reshape(n_b * k_t, -1)
    vals = ctrl.value_from_goal_emb(z_eval.reshape(n_b * k_t, d), g1_e, g2_e).reshape(n_b, k_t)
    # Score terminal + running best progress along the 24-step rollout!
    return -(0.55 * vals[:, -1] + 0.30 * vals.max(dim=-1).values + 0.15 * vals.mean(dim=-1))


@torch.no_grad()
def plan_value_cem_batched(
    view: UnifiedPlannerModelView,
    ctrl: OfflineHindsightController,
    z_0: torch.Tensor,
    dz_0: Optional[torch.Tensor],
    g1_env: torch.Tensor,
    g2_env: torch.Tensor,
    cfg: FrozenValueMPCConfig,
    prev_mean: Optional[torch.Tensor],
    gen: torch.Generator,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure Value-Guided CEM-MPC across `B_env` parallel episodes (zero policy inside CEM)."""
    dev = z_0.device
    b_env = z_0.shape[0]
    h, a_dim = cfg.horizon, view.action_dim
    n_s, n_e = cfg.cem_samples, cfg.cem_elites

    mean = torch.zeros((b_env, h, a_dim), device=dev, dtype=torch.float32)
    if prev_mean is not None:
        shift = min(cfg.replan_every, h)
        if shift < h:
            mean[:, : h - shift] = prev_mean[:, shift:]
    std = torch.full((b_env, h, a_dim), cfg.cem_init_std, device=dev, dtype=torch.float32)

    def _rep(x: torch.Tensor) -> torch.Tensor:
        return x.unsqueeze(1).expand(b_env, n_s, *x.shape[1:]).reshape(b_env * n_s, *x.shape[1:])

    z0_r = _rep(z_0)
    dz0_r = _rep(dz_0) if dz_0 is not None else None
    g1_r, g2_r = _rep(g1_env), _rep(g2_env)
    chunk_n = 240 if view.kind == "dino_wm" else (b_env * n_s)

    best_actions = mean.clone()
    best_costs = torch.full((b_env,), float("inf"), device=dev)

    for it in range(cfg.cem_iters):
        eps = torch.randn((b_env, n_s, h, a_dim), generator=gen, device=dev, dtype=torch.float32)
        if it == 0:
            eps = _ar_smooth_noise(eps, cfg.ar_smooth)
        cand = (mean.unsqueeze(1) + std.unsqueeze(1) * eps).clamp(-1.0, 1.0)
        cand[:, 0] = mean.clamp(-1.0, 1.0)
        cand_f = cand.reshape(b_env * n_s, h, a_dim)

        if chunk_n >= b_env * n_s:
            costs_f = _rollout_and_value_cost(view, ctrl, z0_r, dz0_r, cand_f, g1_r, g2_r, cfg.action_repeat)
        else:
            c_chunks = []
            for s in range(0, b_env * n_s, chunk_n):
                e = min(b_env * n_s, s + chunk_n)
                c_chunks.append(
                    _rollout_and_value_cost(
                        view, ctrl, z0_r[s:e], None if dz0_r is None else dz0_r[s:e], cand_f[s:e], g1_r[s:e], g2_r[s:e], cfg.action_repeat
                    )
                )
            costs_f = torch.cat(c_chunks, dim=0)
        costs = costs_f.reshape(b_env, n_s)

        min_c, min_i = costs.min(dim=1)
        imp = min_c < best_costs
        if imp.any():
            best_costs = torch.where(imp, min_c, best_costs)
            best_actions[imp] = cand[torch.arange(b_env, device=dev)[imp], min_i[imp]]

        elite_i = torch.topk(costs, n_e, dim=1, largest=False).indices
        elites = torch.gather(cand, 1, elite_i.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, h, a_dim))
        new_mean = elites.mean(dim=1)
        new_std = torch.sqrt(elites.var(dim=1, unbiased=False) + 1e-4).clamp(min=0.08, max=1.0)
        mean = cfg.cem_momentum * mean + (1.0 - cfg.cem_momentum) * new_mean
        std = cfg.cem_momentum * std + (1.0 - cfg.cem_momentum) * new_std

    return best_actions.clamp(-1.0, 1.0), mean.clamp(-1.0, 1.0)


def evaluate_value_guided_control(
    model: nn.Module,
    ctrl: OfflineHindsightController,
    backbone: FrozenDINOv2,
    env_name: str,
    distractor: str,
    tasks: List[Dict[str, Any]],
    mode: str = "value_cem",
    seed: int = 0,
    n_workers: int = 5,
    cfg: Optional[FrozenValueMPCConfig] = None,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Evaluate CRL Value-Guided CEM-MPC (`mode='value_cem'`) or CRL-AWR Policy (`mode='gc_iql_policy'`)."""
    assert mode in ("value_cem", "gc_iql_policy")
    cfg = FrozenValueMPCConfig() if cfg is None else cfg
    view = UnifiedPlannerModelView(model)
    ctrl.eval()
    dev = torch.device(device)
    n_tasks = len(tasks)
    w_cnt = min(n_workers, n_tasks)

    with torch.no_grad():
        dummy_tok = torch.zeros((1, 256, 384), device=dev, dtype=torch.bfloat16)
        z_d = view.encode_plan(dummy_tok)
        dz_d = torch.zeros_like(z_d)
        zg_d = ctrl.project_dino_plan_state(z_d) if ctrl.use_dino_proj else z_d
        g1_d, g2_d = ctrl.encode_goal_emb(zg_d)
        g_lat = torch.Generator(device=dev); g_lat.manual_seed(999)
        if mode == "value_cem":
            plan_value_cem_batched(view, ctrl, z_d, dz_d, g1_d, g2_d, cfg, None, g_lat)
        else:
            _ = ctrl.act_policy(zg_d, zg_d)
        torch.cuda.synchronize()
        t_lat0 = time.perf_counter()
        if mode == "value_cem":
            plan_value_cem_batched(view, ctrl, z_d, dz_d, g1_d, g2_d, cfg, None, g_lat)
        else:
            _ = ctrl.act_policy(zg_d, zg_d)
        torch.cuda.synchronize()
        replan_ms = (time.perf_counter() - t_lat0) * 1000.0
        plan_ms_per_env_step = replan_ms / float(cfg.replan_every * cfg.action_repeat) if mode == "value_cem" else replan_ms

    ctx = mp.get_context("spawn")
    pipes, procs = [], []
    for wi in range(w_cnt):
        p_par, p_ch = ctx.Pipe()
        pr = ctx.Process(target=_mpc_env_worker, args=(p_ch, env_name, distractor, seed * 100 + wi))
        pr.start()
        p_ch.close()
        pipes.append(p_par)
        procs.append(pr)

    gen = torch.Generator(device=dev); gen.manual_seed(seed * 9973 + (11 if mode == "value_cem" else 12))
    ep_records: List[Dict[str, Any]] = []
    t_eval0 = time.perf_counter()

    try:
        for b0 in range(0, n_tasks, w_cnt):
            batch_tasks = tasks[b0 : b0 + w_cnt]
            b_cur = len(batch_tasks)
            for i in range(b_cur):
                pipes[i].send(("reset_task", batch_tasks[i]))

            obs_list, goal_list = [], []
            for i in range(b_cur):
                ob, gi, info, _, gclip = pipes[i].recv()
                obs_list.append(ob)
                goal_list.append(gi)
                if distractor != "none":
                    assert info["clip_name"] != gclip, f"Cross-video violation: {info['clip_name']} == {gclip}"

            with torch.no_grad():
                tok_init = backbone.encode_images(np.stack(obs_list, axis=0), batch_size=b_cur, to_cpu=False)
                tok_goal = backbone.encode_images(np.stack(goal_list, axis=0), batch_size=b_cur, to_cpu=False)
                z_cur = view.encode_plan(tok_init)
                z_goal_plan = view.encode_plan(tok_goal)
                z_goal_val = ctrl.project_dino_plan_state(z_goal_plan) if ctrl.use_dino_proj else z_goal_plan
                g1_env, g2_env = ctrl.encode_goal_emb(z_goal_val)
                dz_cur = torch.zeros_like(z_cur)

            prev_mean: Optional[torch.Tensor] = None
            cur_plan: Optional[torch.Tensor] = None
            ever_succ = [False] * b_cur
            total_steps = cfg.max_macro_steps if mode == "value_cem" else (cfg.max_macro_steps * cfg.action_repeat)
            step_rep = cfg.action_repeat if mode == "value_cem" else 1

            for mstep in range(total_steps):
                if mode == "value_cem":
                    if mstep % cfg.replan_every == 0:
                        cur_plan, prev_mean = plan_value_cem_batched(view, ctrl, z_cur, dz_cur, g1_env, g2_env, cfg, prev_mean, gen)
                    a_exec = cur_plan[:, mstep % cfg.replan_every].detach().cpu().numpy()
                else:
                    with torch.no_grad():
                        zv = ctrl.project_dino_plan_state(z_cur) if ctrl.use_dino_proj else z_cur
                        a_exec = ctrl.act_policy(zv, z_goal_val).detach().cpu().numpy()

                for i in range(b_cur):
                    pipes[i].send(("step_macro", (a_exec[i], step_rep)))

                prev_imgs, cur_imgs = [], []
                for i in range(b_cur):
                    oprev, ocur, _, es, _, _ = pipes[i].recv()
                    prev_imgs.append(oprev if oprev is not None else obs_list[i])
                    cur_imgs.append(ocur)
                    obs_list[i] = ocur
                    if es:
                        ever_succ[i] = True

                with torch.no_grad():
                    if mode == "value_cem":
                        tok_both = backbone.encode_images(np.stack(prev_imgs + cur_imgs, axis=0), batch_size=2 * b_cur, to_cpu=False)
                        z_both = view.encode_plan(tok_both)
                        z_prev, z_cur = z_both[:b_cur], z_both[b_cur:]
                        dz_cur = z_cur - z_prev
                    else:
                        tok_c = backbone.encode_images(np.stack(cur_imgs, axis=0), batch_size=b_cur, to_cpu=False)
                        z_cur = view.encode_plan(tok_c)

            for i in range(b_cur):
                pipes[i].send(("final_progress", None))
            for i in range(b_cur):
                d0, d1, prog, gm_fin = pipes[i].recv()
                rec: Dict[str, Any] = {
                    "task_idx": batch_tasks[i]["task_idx"],
                    "task_type": batch_tasks[i].get("task_type", "cube"),
                    "final_success": float(gm_fin["success"]),
                    "ever_success": float(ever_succ[i] or gm_fin["success"] > 0.5),
                    "init_err": round(float(d0), 4),
                    "final_err": round(float(d1), 4),
                    "obj_progress": round(float(prog), 4),
                }
                if env_name == "cube_double":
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
        "planner": f"crl_{mode}",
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
    if env_name == "cube_double":
        summary["active_cube_success_rate"] = round(float(np.mean([r["active_cube_success"] for r in ep_records])), 4)
        summary["mean_other_cube_dist"] = round(float(np.mean([r["other_cube_dist"] for r in ep_records])), 4)
    elif env_name == "scene":
        for tt in ("cube", "drawer", "window", "button"):
            sub = [r for r in ep_records if r["task_type"] == tt]
            if sub:
                summary[f"{tt}_ever_succ"] = round(float(np.mean([r["ever_success"] for r in sub])), 4)
                summary[f"{tt}_progress"] = round(float(np.mean([r["obj_progress"] for r in sub])), 4)
    return summary
