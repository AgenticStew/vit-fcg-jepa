"""Batch 2A — T1: Official ~19.85M DINO-WM Native `frameskip=5` Anti-Handicapping Control.

Faithful to `gaoyuezhou/dino_wm` (`arXiv:2411.04983`):
- Exact same `OfficialDINOWM` (`depth=6, heads=16, dim_head=64, mlp_dim=2048, num_hist=3,
  act_emb_dim=10`, zero proprioception, `~19.85M` trainable params).
- Native macro-step temporal abstraction: `frameskip = 5`, macro-action `a_macro in R^{5*A}`
  concatenating the 5 consecutive env actions per macro-step.
- Trained on `6`-macro-frame clips (`30` env steps) with generous converged budget
  (`n_steps = 2000`, `batch_size = 32` -> `384,000` macro-grids / `1.92M` env frames).
- Planned with `H = 6` macro-steps (`= 30` env steps), `replan_every = 1` macro-step
  (`max_macro_steps = 22` = `110` env steps), rolling `num_hist = 3` macro-frame history
  `[z_{t-10}, z_{t-5}, z_t]` for BOTH CEM and grad-clipped GD!
- Evaluates `N = 3` seeds (`0, 1, 2`) on BOTH `pointmaze_medium_clean` (verifying strong Clean SR
  with zero handicapping!) AND `pointmaze_medium_davis` (exact Phase-5 SHA-256 & `init_err` parity!).

Saves cleanly to `/home/agentic_works/video-studio/projects/vit-fcg-jepa/results/phase9_t1_official_dinowm_fs5.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import multiprocessing as mp
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

warnings.filterwarnings("ignore", message=".*precision lowered by casting to float32.*")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from scipy.stats import ttest_ind, ttest_rel
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _ckpt

from src.backbone import FrozenDINOv2
from src.baselines_3d import OfficialDINOWM
from src.data_collect import load_offline_dataset
from src.eval_mpc_3d import (
    _mpc_env_worker,
    build_verified_task_suite,
    collect_unseen_probe_suite,
    evaluate_model_probes,
    _fit_ridge_decoder,
    _eval_ridge_decoder,
)
from src.losses_3d import reshape_dataset_episodes, set_seed

DATASET_DIR = Path("/tmp/vit_fcg_cache/datasets")
PHASE5_PATH = PROJECT_ROOT / "results" / "phase5_final_5seed.json"
PHASE6_V31_PATH = PROJECT_ROOT / "results" / "phase6_vit_fcg_v31_5seed.json"
PHASE6_V3_PATH = PROJECT_ROOT / "results" / "phase6_vit_fcg_v3_5seed.json"
OUT_PATH = PROJECT_ROOT / "results" / "phase9_t1_official_dinowm_fs5.json"

FRAMESKIP = 5
NUM_HIST = 3
SEEDS = [0, 1, 2]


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


def train_official_dino_wm_fs5(
    dataset: Dict[str, Any],
    seed: int = 0,
    frameskip: int = FRAMESKIP,
    n_steps: int = 2000,
    batch_size: int = 32,
    lr: float = 2.5e-4,
    device: str = "cuda",
) -> Tuple[OfficialDINOWM, Dict[str, Any]]:
    """Train native `frameskip=5` Official ~19.85M DINO-WM (`num_hist=3`, `6`-macro-frame clips = 30 env steps)."""
    set_seed(seed)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    tok_ep, act_ep, _, _ = reshape_dataset_episodes(dataset)
    tok_g, act_g = tok_ep.to(dev), act_ep.to(dev).float()
    n_eps, ep_len, act_dim = act_g.shape
    d_in = int(tok_ep.shape[-1])
    macro_act_dim = frameskip * act_dim
    w_macro = NUM_HIST + 3  # 6 macro-frames: [0,1,2] hist -> 3-macro-step rollout [3,4,5] (covering 25 env steps)
    span_env = (w_macro - 1) * frameskip
    max_t0 = ep_len - span_env + 1
    assert max_t0 >= 10, f"Episode length {ep_len} too short for frameskip={frameskip}, w_macro={w_macro}"

    # Fit input stats on macro-actions (stride-1 overlapping windows of length `frameskip`)
    act_macro_all = act_ep.unfold(dimension=1, size=frameskip, step=1).permute(0, 1, 3, 2).reshape(n_eps, -1, macro_act_dim)
    model = OfficialDINOWM(
        in_dim=d_in, action_dim=macro_act_dim, act_emb_dim=10, num_hist=NUM_HIST,
        depth=6, heads=16, dim_head=64, mlp_dim=2048,
    ).to(dev)
    model.fit_input_stats(tok_ep, act_macro_all)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    warmup = min(120, max(10, n_steps // 20))

    def _lr_lam(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(warmup)
        p = float(st - warmup) / float(max(1, n_steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * p))

    sch = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lam)
    gen = torch.Generator(device=dev); gen.manual_seed(seed * 7919 + 53)

    off_o = (torch.arange(w_macro, device=dev) * frameskip).unsqueeze(0)          # (1, 6): [0, 5, 10, 15, 20, 25]
    off_a = torch.arange((w_macro - 1) * frameskip, device=dev).unsqueeze(0)      # (1, 25)

    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    tail, l_sum, l_tf_sum, l_ar_sum = min(30, n_steps), 0.0, 0.0, 0.0
    model.train()

    for step in range(n_steps):
        opt.zero_grad(set_to_none=True)
        ei = torch.randint(0, n_eps, (batch_size, 1), generator=gen, device=dev)
        t0i = torch.randint(0, max_t0, (batch_size, 1), generator=gen, device=dev)
        tok_w = tok_g[ei, t0i + off_o]  # (B, 6, 256, 384)
        a_w = act_g[ei, t0i + off_a].reshape(batch_size, w_macro - 1, macro_act_dim)  # (B, 5, 10)

        with torch.amp.autocast("cuda", enabled=dev.type == "cuda", dtype=torch.bfloat16):
            xn = model.encode_plan_state(tok_w.reshape(batch_size * w_macro, 256, d_in)).reshape(batch_size, w_macro, 256, d_in)
            # 1) Official causal sequence prediction on [0, 1, 2] -> [1, 2, 3]
            pred_seq = model.forward_sequence(xn[:, :NUM_HIST], a_w[:, :NUM_HIST])
            l_tf = F.mse_loss(pred_seq.float(), xn[:, 1 : NUM_HIST + 1].float())
            # 2) 3-macro-step autoregressive rollout from macro-frame 2 -> [3, 4, 5] (+25% cold-start padding)
            cold = (torch.rand((batch_size, 1, 1, 1), generator=gen, device=dev) < 0.25)
            x_h0 = torch.where(cold, xn[:, 2:3].expand(batch_size, NUM_HIST, 256, d_in), xn[:, :NUM_HIST])
            a_p0 = torch.where(cold.squeeze(-1), torch.zeros_like(a_w[:, : NUM_HIST - 1]), a_w[:, : NUM_HIST - 1])
            x_b, a_p = x_h0, a_p0
            l_ar = torch.zeros((), device=dev, dtype=torch.float32)
            for k in range(3):
                a_k = a_w[:, 2 + k : 3 + k]
                x_n = model.forward_last(x_b, torch.cat([a_p, a_k], dim=1))
                l_ar = l_ar + F.mse_loss(x_n.float(), xn[:, 3 + k].float()) / 3.0
                x_b = torch.cat([x_b[:, 1:], x_n.unsqueeze(1)], dim=1)
                a_p = torch.cat([a_p[:, 1:], a_k], dim=1)
            loss = 0.35 * l_tf + 0.65 * l_ar

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step(); sch.step()
        if step >= n_steps - tail:
            l_sum += float(loss.item()) / tail
            l_tf_sum += float(l_tf.item()) / tail
            l_ar_sum += float(l_ar.item()) / tail

    model.eval()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    tr_sec = round(time.perf_counter() - t0, 3)
    macro_grids = int(n_steps * batch_size * w_macro)
    return model, {
        "method": "official_dino_wm_fs5",
        "frameskip": int(frameskip),
        "num_hist": int(NUM_HIST),
        "n_steps": int(n_steps),
        "batch_size": int(batch_size),
        "train_sec": tr_sec,
        "train_time_sec": tr_sec,
        "total_macro_grids": macro_grids,
        "total_env_frames_spanned": int(macro_grids * frameskip),
        "total_encoder_frames": macro_grids,
        "final_loss": round(l_sum, 5),
        "final_l_tf": round(l_tf_sum, 5),
        "final_l_ar": round(l_ar_sum, 5),
        "auxiliaries_deleted": True,
        **model.param_summary(),
    }


@torch.no_grad()
def evaluate_fs5_rollout_probes(
    model: OfficialDINOWM,
    probe_suite: Dict[str, Any],
    frameskip: int = FRAMESKIP,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Evaluate open-loop macro-step rollouts at k_macro in {1, 2} (= k_env in {5, 10}) on probe_suite."""
    dev = torch.device(device)
    model.eval()
    ev_toks = probe_suite["ev_toks"]  # (N_ev, T+1, 256, 384)
    ev_acts = probe_suite["ev_acts"]  # (N_ev, T, A)
    ev_gt = probe_suite["ev_gt"]      # (N_ev, T+1, G)
    n_ev, t_p1 = ev_toks.shape[:2]
    act_dim = ev_acts.shape[-1]
    n_tr = n_ev // 2

    # Train-half Ridge decoder on frozen 64D probe state (exact same protocol as eval_mpc_3d!)
    tr_flat = ev_toks[:n_tr].reshape(-1, 256, model.in_dim)
    z_tr = np.concatenate(
        [model.encode_probe_state(tr_flat[s : s + 256].to(dev)).cpu().numpy() for s in range(0, len(tr_flat), 256)], 0
    )
    dec_xy = _fit_ridge_decoder(z_tr, ev_gt[:n_tr, :, 0:2].reshape(-1, 2))

    # Anchors on disjoint held-out episodes [n_tr : n_ev] with t >= 2*frameskip and t + 2*frameskip < t_p1
    max_env = 2 * frameskip
    t0_list = list(range(2 * frameskip, t_p1 - max_env, 4))
    ae, at = [], []
    for e in range(n_tr, n_ev):
        for t0 in t0_list:
            ae.append(e); at.append(t0)
    ae_a = np.array(ae, dtype=np.int64)
    at_a = np.array(at, dtype=np.int64)
    n_anc = len(ae_a)

    pred_plan = {1: [], 2: []}
    true_plan = {1: [], 2: []}
    pred_probe = {1: [], 2: []}

    chunk = 48
    for s in range(0, n_anc, chunk):
        e_i = min(n_anc, s + chunk)
        es, ts = ae_a[s:e_i], at_a[s:e_i]
        tok_m2 = torch.stack([ev_toks[e, t - 2 * frameskip] for e, t in zip(es, ts)], 0).to(dev)
        tok_m1 = torch.stack([ev_toks[e, t - frameskip] for e, t in zip(es, ts)], 0).to(dev)
        tok_0 = torch.stack([ev_toks[e, t] for e, t in zip(es, ts)], 0).to(dev)
        z_hist = torch.stack([
            model.encode_plan_state(tok_m2),
            model.encode_plan_state(tok_m1),
            model.encode_plan_state(tok_0),
        ], dim=1)
        a_m2 = np.stack([ev_acts[e, t - 2 * frameskip : t - frameskip].reshape(-1) for e, t in zip(es, ts)], 0)
        a_m1 = np.stack([ev_acts[e, t - frameskip : t].reshape(-1) for e, t in zip(es, ts)], 0)
        a_prev = torch.from_numpy(np.stack([a_m2, a_m1], axis=1)).to(dev).float()
        a_fut = np.stack([
            np.stack([
                ev_acts[e, t : t + frameskip].reshape(-1),
                ev_acts[e, t + frameskip : t + 2 * frameskip].reshape(-1),
            ], axis=0)
            for e, t in zip(es, ts)
        ], axis=0)
        a_fut_t = torch.from_numpy(a_fut).to(dev).float()

        with torch.amp.autocast("cuda", enabled=dev.type == "cuda", dtype=torch.bfloat16):
            traj = model.rollout_hist(z_hist, a_prev, a_fut_t)  # (B, 2, 256, 384)
        for km in (1, 2):
            zk = traj[:, km - 1].float()
            pred_plan[km].append(zk.reshape(zk.shape[0], -1).cpu().numpy())
            raw_k = zk * model.tok_std.float() + model.tok_mu.float()
            pred_probe[km].append(model.encode_probe_state(raw_k).cpu().numpy())
            tok_tk = torch.stack([ev_toks[e, t + km * frameskip] for e, t in zip(es, ts)], 0).to(dev)
            true_plan[km].append(model.encode_plan_state(tok_tk).float().reshape(e_i - s, -1).cpu().numpy())

    out: Dict[str, Any] = {}
    for km in (1, 2):
        k_env = km * frameskip
        zp = np.concatenate(pred_plan[km], 0).astype(np.float64)
        zt = np.concatenate(true_plan[km], 0).astype(np.float64)
        mu_t = zt.mean(0, keepdims=True)
        zt_c, zp_c = zt - mu_t, zp - mu_t
        var_t = float(np.mean(np.sum(zt_c ** 2, axis=-1)) + 1e-12)
        mse_k = float(np.mean(np.sum((zp - zt) ** 2, axis=-1)))
        cos_k = float(np.mean(np.sum(zp_c * zt_c, axis=-1) / (np.linalg.norm(zp_c, axis=-1) * np.linalg.norm(zt_c, axis=-1) + 1e-8)))
        out[f"rollout_rel_mse_k{k_env}"] = round(mse_k / var_t, 4)
        out[f"rollout_cos_k{k_env}"] = round(cos_k, 4)
        zpr = np.concatenate(pred_probe[km], 0)
        gt_k = np.stack([ev_gt[e, t + k_env, 0:2] for e, t in zip(ae_a, at_a)], 0)
        out[f"rollout_k{k_env}_agent_xy_r2"] = _eval_ridge_decoder(dec_xy, zpr, gt_k)
    return out


def _fs5_rollout_cost(
    model: OfficialDINOWM,
    z_hist: torch.Tensor,     # (N, 3, 256, 384)
    a_prev: torch.Tensor,     # (N, 2, 10)
    a_macros: torch.Tensor,   # (N, H, 10)
    z_goal: torch.Tensor,     # (N, 256, 384)
    use_ckpt: bool = False,
) -> torch.Tensor:
    """Roll out H macro-steps through OfficialDINOWM and score patch-L2 cost against z_goal."""
    n_tot, h_len = a_macros.shape[0], a_macros.shape[1]
    dev = z_hist.device
    chunk = 64 if use_ckpt else 256
    costs = []
    for s in range(0, n_tot, chunk):
        e_i = min(n_tot, s + chunk)
        xb, ap, am, zg = z_hist[s:e_i], a_prev[s:e_i], a_macros[s:e_i], z_goal[s:e_i]
        with torch.amp.autocast("cuda", enabled=dev.type == "cuda", dtype=torch.bfloat16):
            outs = []
            for k in range(h_len):
                ak = am[:, k : k + 1]
                a_in = torch.cat([ap, ak], dim=1)
                if use_ckpt:
                    xn = _ckpt(model.forward_last, xb, a_in, use_reentrant=False)
                else:
                    xn = model.forward_last(xb, a_in)
                outs.append(xn)
                xb = torch.cat([xb[:, 1:], xn.unsqueeze(1)], dim=1)
                ap = torch.cat([ap[:, 1:], ak], dim=1)
            traj = torch.stack(outs, dim=1)  # (B, H, 256, 384)
        diff = (traj.float() - zg.float().unsqueeze(1)).pow(2).mean(dim=(2, 3))  # (B, H)
        costs.append(0.70 * diff[:, -1] + 0.30 * diff.min(dim=1).values)
    return torch.cat(costs, dim=0)


@torch.no_grad()
def _plan_cem_fs5(
    model: OfficialDINOWM,
    z_hist: torch.Tensor,      # (B, 3, 256, 384)
    a_prev: torch.Tensor,      # (B, 2, 10)
    z_goal: torch.Tensor,      # (B, 256, 384)
    horizon: int,
    n_samples: int,
    n_elites: int,
    n_iters: int,
    gen: torch.Generator,
    prev_mean: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """AR-smoothed CEM planning over H macro-steps (H x 5 x 2 -> H x 10) matching gaoyuezhou/dino_wm."""
    bsz = z_hist.shape[0]
    dev = z_hist.device
    act_dim = model.action_dim // FRAMESKIP  # 2
    if prev_mean is not None:
        mean = torch.cat([prev_mean[:, 1:], torch.zeros((bsz, 1, FRAMESKIP, act_dim), device=dev)], dim=1)
    else:
        mean = torch.zeros((bsz, horizon, FRAMESKIP, act_dim), device=dev)
    std = torch.full((bsz, horizon, FRAMESKIP, act_dim), 0.90, device=dev)

    zh_exp = z_hist.unsqueeze(1).expand(bsz, n_samples, NUM_HIST, 256, model.in_dim).reshape(bsz * n_samples, NUM_HIST, 256, model.in_dim)
    ap_exp = a_prev.unsqueeze(1).expand(bsz, n_samples, NUM_HIST - 1, model.action_dim).reshape(bsz * n_samples, NUM_HIST - 1, model.action_dim)
    zg_exp = z_goal.unsqueeze(1).expand(bsz, n_samples, 256, model.in_dim).reshape(bsz * n_samples, 256, model.in_dim)

    best_seq = mean.clone()
    best_cost = torch.full((bsz,), 1e18, device=dev)
    total_env_h = horizon * FRAMESKIP

    for it in range(n_iters):
        # Smooth temporally correlated noise across all H*5 env steps (prevents random-walk cancellation inside 5-step macro!)
        eps_raw = torch.randn((bsz, n_samples, total_env_h, act_dim), generator=gen, device=dev)
        eps = torch.empty_like(eps_raw)
        eps[:, :, 0] = eps_raw[:, :, 0]
        rho = 0.72
        s_rho = math.sqrt(1.0 - rho * rho)
        for t in range(1, total_env_h):
            eps[:, :, t] = rho * eps[:, :, t - 1] + s_rho * eps_raw[:, :, t]
        eps = eps.reshape(bsz, n_samples, horizon, FRAMESKIP, act_dim)
        cand = (mean.unsqueeze(1) + std.unsqueeze(1) * eps).clamp(-1.0, 1.0)
        if it == 0:
            cand[:, 0] = mean.clamp(-1.0, 1.0)
        cand_flat = cand.reshape(bsz * n_samples, horizon, model.action_dim)
        costs = _fs5_rollout_cost(model, zh_exp, ap_exp, cand_flat, zg_exp, use_ckpt=False).reshape(bsz, n_samples)

        el_idx = torch.topk(costs, n_elites, dim=1, largest=False).indices
        min_c = costs.gather(1, el_idx[:, :1]).squeeze(1)
        top_seq = cand[torch.arange(bsz, device=dev), el_idx[:, 0]]
        imp = min_c < best_cost
        best_cost = torch.where(imp, min_c, best_cost)
        best_seq = torch.where(imp.view(bsz, 1, 1, 1), top_seq, best_seq)

        elites = cand.gather(1, el_idx.view(bsz, n_elites, 1, 1, 1).expand(bsz, n_elites, horizon, FRAMESKIP, act_dim))
        mean = 0.20 * mean + 0.80 * elites.mean(dim=1)
        std = (0.20 * std + 0.80 * elites.std(dim=1, unbiased=False)).clamp(min=0.08, max=1.0)

    return best_seq[:, 0], mean


def _plan_gd_fs5(
    model: OfficialDINOWM,
    z_hist: torch.Tensor,
    a_prev: torch.Tensor,
    z_goal: torch.Tensor,
    horizon: int,
    n_restarts: int,
    gd_steps: int,
    gd_lr: float,
    gen: torch.Generator,
    prev_mean: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Grad-clipped Adam GD planning over H macro-steps (exact gaoyuezhou/dino_wm GD protocol)."""
    bsz = z_hist.shape[0]
    dev = z_hist.device
    act_dim = model.action_dim // FRAMESKIP

    # Smooth AR initialization across restarts
    total_env_h = horizon * FRAMESKIP
    raw = torch.randn((bsz, n_restarts, total_env_h, act_dim), generator=gen, device=dev) * 0.70
    u_init = torch.empty_like(raw)
    u_init[:, :, 0] = raw[:, :, 0]
    for t in range(1, total_env_h):
        u_init[:, :, t] = 0.72 * u_init[:, :, t - 1] + math.sqrt(1.0 - 0.72 ** 2) * raw[:, :, t]
    u_init = u_init.reshape(bsz, n_restarts, horizon, FRAMESKIP, act_dim)
    if prev_mean is not None:
        ws = torch.cat([prev_mean[:, 1:], torch.zeros((bsz, 1, FRAMESKIP, act_dim), device=dev)], dim=1).clamp(-0.92, 0.92)
        u_init[:, 0] = torch.atanh(ws)
    u = u_init.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([u], lr=gd_lr)

    zh_exp = z_hist.detach().unsqueeze(1).expand(bsz, n_restarts, NUM_HIST, 256, model.in_dim).reshape(bsz * n_restarts, NUM_HIST, 256, model.in_dim)
    ap_exp = a_prev.detach().unsqueeze(1).expand(bsz, n_restarts, NUM_HIST - 1, model.action_dim).reshape(bsz * n_restarts, NUM_HIST - 1, model.action_dim)
    zg_exp = z_goal.detach().unsqueeze(1).expand(bsz, n_restarts, 256, model.in_dim).reshape(bsz * n_restarts, 256, model.in_dim)

    req_flags = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)
    try:
        for _ in range(gd_steps):
            opt.zero_grad(set_to_none=True)
            acts = torch.tanh(u).reshape(bsz * n_restarts, horizon, model.action_dim)
            cost = _fs5_rollout_cost(model, zh_exp, ap_exp, acts, zg_exp, use_ckpt=True).sum()
            cost.backward()
            torch.nn.utils.clip_grad_norm_([u], 1.0)
            opt.step()
        with torch.no_grad():
            acts_f = torch.tanh(u)
            costs = _fs5_rollout_cost(model, zh_exp, ap_exp, acts_f.reshape(bsz * n_restarts, horizon, model.action_dim), zg_exp, use_ckpt=False).reshape(bsz, n_restarts)
            best_r = costs.argmin(dim=1)
            best_seq = acts_f[torch.arange(bsz, device=dev), best_r]
    finally:
        for p, fl in zip(model.parameters(), req_flags):
            p.requires_grad_(fl)
    return best_seq[:, 0], best_seq.detach()


@torch.no_grad()
def evaluate_official_dinowm_fs5_mpc(
    model: OfficialDINOWM,
    backbone: FrozenDINOv2,
    distractor: str,
    tasks: List[Dict[str, Any]],
    planner: str = "cem",
    seed: int = 0,
    horizon: int = 6,
    max_macro_steps: int = 22,
    cem_samples: int = 256,
    cem_elites: int = 32,
    cem_iters: int = 6,
    gd_restarts: int = 12,
    gd_steps: int = 24,
    gd_lr: float = 0.16,
    n_workers: int = 5,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Closed-loop visual MPC for native frameskip=5 OfficialDINOWM (H=6 macro=30 env steps, replan=1 macro=5 env steps)."""
    assert planner in ("cem", "gd")
    dev = torch.device(device)
    model.eval()
    n_tasks = len(tasks)
    w_ev = min(n_workers, n_tasks)
    ctx = mp.get_context("spawn")
    pipes, procs = [], []
    for wi in range(w_ev):
        p_par, p_ch = ctx.Pipe()
        pr = ctx.Process(target=_mpc_env_worker, args=(p_ch, "pointmaze_medium", distractor, seed * 997 + wi))
        pr.start(); p_ch.close()
        pipes.append(p_par); procs.append(pr)

    gen = torch.Generator(device=dev); gen.manual_seed(seed * 12347 + (1 if planner == "cem" else 2))
    ep_records: List[Dict[str, Any]] = []
    plan_ms_total, n_replans = 0.0, 0
    t_all = time.perf_counter()

    try:
        for b0 in range(0, n_tasks, w_ev):
            bt = tasks[b0 : b0 + w_ev]
            bc = len(bt)
            for i in range(bc):
                pipes[i].send(("reset_task", bt[i]))
            obs_l, gimg_l, d0_l = [], [], []
            for i in range(bc):
                ob, gi, _inf, gm0, _gc = pipes[i].recv()
                obs_l.append(ob); gimg_l.append(gi); d0_l.append(float(gm0["goal_dist"]))

            tok_c = backbone.encode_images(np.stack(obs_l, 0), batch_size=bc, to_cpu=False)
            tok_g = backbone.encode_images(np.stack(gimg_l, 0), batch_size=bc, to_cpu=False)
            z_c = model.encode_plan_state(tok_c)
            z_g = model.encode_plan_state(tok_g)
            # Rolling num_hist=3 macro-frame history initialized at [z_0, z_0, z_0], a_prev = 0
            z_hist = z_c.unsqueeze(1).repeat(1, NUM_HIST, 1, 1)
            a_prev = torch.zeros((bc, NUM_HIST - 1, model.action_dim), device=dev, dtype=torch.float32)
            prev_mean = None

            ever_s = [False] * bc
            min_d = list(d0_l)
            stalls = [0] * bc
            total_steps_ep = [0] * bc
            last_d = list(d0_l)
            last_s = [0.0] * bc

            for m_step in range(max_macro_steps):
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                tp0 = time.perf_counter()
                if planner == "cem":
                    a_exec, prev_mean = _plan_cem_fs5(
                        model, z_hist, a_prev, z_g, horizon, cem_samples, cem_elites, cem_iters, gen, prev_mean
                    )
                else:
                    with torch.enable_grad():
                        a_exec, prev_mean = _plan_gd_fs5(
                            model, z_hist, a_prev, z_g, horizon, gd_restarts, gd_steps, gd_lr, gen, prev_mean
                        )
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                plan_ms_total += (time.perf_counter() - tp0) * 1000.0
                n_replans += 1

                a_np = a_exec.detach().cpu().numpy()  # (bc, 5, 2)
                # Execute all 5 individual actions cleanly inside MuJoCo!
                nxt_obs = [None] * bc
                for sub_k in range(FRAMESKIP):
                    for i in range(bc):
                        pipes[i].send(("step_macro", (a_np[i, sub_k], 1)))
                    for i in range(bc):
                        _op, ob_n, gm_n, ev_s, md_n, st_n = pipes[i].recv()
                        nxt_obs[i] = ob_n
                        if ev_s or gm_n["success"] > 0.5:
                            ever_s[i] = True
                        min_d[i] = min(min_d[i], float(md_n))
                        last_d[i] = float(gm_n["goal_dist"])
                        last_s[i] = float(gm_n["success"])
                        stalls[i] += int(st_n)
                        total_steps_ep[i] += 1

                tok_n = backbone.encode_images(np.stack(nxt_obs, 0), batch_size=bc, to_cpu=False)
                z_n = model.encode_plan_state(tok_n)
                z_hist = torch.cat([z_hist[:, 1:], z_n.unsqueeze(1)], dim=1)
                a_macro_exec = a_exec.detach().reshape(bc, 1, model.action_dim)
                a_prev = torch.cat([a_prev[:, 1:], a_macro_exec], dim=1)

            for i in range(bc):
                pipes[i].send(("final_progress", None))
            for i in range(bc):
                d0_f, d1_f, prog, gm_f = pipes[i].recv()
                ep_records.append({
                    "task_idx": bt[i]["task_idx"],
                    "ever_success": float(ever_s[i] or gm_f["success"] > 0.5),
                    "final_success": float(gm_f["success"]),
                    "success_tol_2": float(d1_f <= 2.0),
                    "ever_tol_2": float(min_d[i] <= 2.0),
                    "init_err": round(float(d0_f), 4),
                    "final_err": round(float(d1_f), 4),
                    "min_err": round(float(min_d[i]), 4),
                    "obj_progress": round(float(prog), 4),
                    "wall_stall_rate": round(float(stalls[i]) / float(max(1, total_steps_ep[i])), 4),
                })
    finally:
        for p in pipes:
            try: p.send(("close", None))
            except Exception: pass
            p.close()
        for pr in procs:
            pr.join(timeout=10)

    replan_ms = plan_ms_total / max(1, n_replans)
    ms_per_macro = replan_ms / float(w_ev)
    ms_per_env = ms_per_macro / float(FRAMESKIP)
    return {
        "planner": planner,
        "frameskip": int(FRAMESKIP),
        "horizon_macro": int(horizon),
        "horizon_env": int(horizon * FRAMESKIP),
        "replan_every_macro": 1,
        "max_macro_steps": int(max_macro_steps),
        "n_tasks": int(n_tasks),
        "eval_sec": round(time.perf_counter() - t_all, 2),
        "replan_ms_batch": round(replan_ms, 2),
        "plan_ms_per_macro_step": round(ms_per_macro, 3),
        "plan_ms_per_env_step": round(ms_per_env, 3),
        "ever_success_rate": round(float(np.mean([r["ever_success"] for r in ep_records])), 4),
        "final_success_rate": round(float(np.mean([r["final_success"] for r in ep_records])), 4),
        "success_tol_2_rate": round(float(np.mean([r["success_tol_2"] for r in ep_records])), 4),
        "ever_tol_2_rate": round(float(np.mean([r["ever_tol_2"] for r in ep_records])), 4),
        "mean_final_err": round(float(np.mean([r["final_err"] for r in ep_records])), 4),
        "mean_obj_progress": round(float(np.mean([r["obj_progress"] for r in ep_records])), 4),
        "mean_wall_stall_rate": round(float(np.mean([r["wall_stall_rate"] for r in ep_records])), 4),
        "episodes": ep_records,
    }


def _extract_metrics(rec: Dict[str, Any]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    ts = rec.get("train_stats") or {}
    for k in ("train_time_sec", "final_loss", "final_l_tf", "final_l_ar"):
        if k in ts and ts[k] is not None:
            out[k] = float(ts[k])
    for pfx in ("cem", "gd"):
        blk = rec.get(pfx) or {}
        for k in (
            "ever_success_rate", "final_success_rate", "success_tol_2_rate", "ever_tol_2_rate",
            "mean_obj_progress", "mean_final_err", "mean_wall_stall_rate",
            "plan_ms_per_macro_step", "plan_ms_per_env_step",
        ):
            if k in blk and blk[k] is not None:
                out[f"{pfx}_{k}"] = float(blk[k])
    for blk_k in ("probes", "rollout"):
        for k, v in (rec.get(blk_k) or {}).items():
            if isinstance(v, (int, float)) and not np.isnan(v):
                out[k] = float(v)
    return out


def _summarize_runs(runs: Dict[str, Any], seeds: List[int]) -> Dict[str, Any]:
    ml: Dict[str, List[float]] = {}
    for s in seeds:
        if str(s) not in runs:
            continue
        for k, v in _extract_metrics(runs[str(s)]).items():
            ml.setdefault(k, []).append(v)
    sm: Dict[str, Any] = {"n_seeds": len([s for s in seeds if str(s) in runs])}
    if runs:
        ts0 = next(iter(runs.values())).get("train_stats", {})
        for k in ("total_trainable_params", "total_macro_grids", "total_env_frames_spanned", "frameskip"):
            if k in ts0:
                sm[k] = int(ts0[k])
    for k, vs in sorted(ml.items()):
        arr = np.asarray(vs, dtype=np.float64)
        sm[k] = {
            "mean": round(float(arr.mean()), 4),
            "std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4),
            "values": [round(float(x), 4) for x in arr],
        }
    return sm


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean-gate-only", action="store_true", help="Run only seed 0 on pointmaze_medium_clean to verify zero handicapping")
    parser.add_argument("--n-steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    p5 = _load_json(PHASE5_PATH)
    p5_pm = p5["envs"]["pointmaze_medium_davis"]
    p5_sha = p5_pm["parity_verified"]["probe_suite_sha256"]
    p5_ch = p5_pm["parity_verified"]["unseen_test_clip_chance"]

    data = _load_json(OUT_PATH)
    data["stage"] = "phase9_t1_official_dinowm_fs5"
    data.setdefault("created_utc", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    data["frameskip"] = FRAMESKIP
    data["num_hist"] = NUM_HIST
    data["seeds"] = list(SEEDS)

    backbone = FrozenDINOv2(device="cuda", local_files_only=True)

    # --- 1. Clean PointMaze (`seeds 0..2`, or `seed 0` if --clean-gate-only) ---
    clean_seeds = [0] if args.clean_gate_only else list(SEEDS)
    c_slot = data.setdefault("pointmaze_medium_clean", {"runs": {}, "summary": {}})
    pend_c = [s for s in clean_seeds if args.force or str(s) not in c_slot["runs"]]
    if pend_c:
        print(f"\n{'='*88}\nT1 Official ~19.85M DINO-WM (frameskip=5) CLEAN GATE: seeds={pend_c}\n{'='*88}", flush=True)
        dsc = load_offline_dataset(str(DATASET_DIR / "pointmaze_medium_clean.pt"), backbone=backbone, device="cuda", verbose=True)
        psc = collect_unseen_probe_suite("pointmaze_medium", distractor="none", backbone=backbone, seed=900)
        c_slot["probe_suite_sha256"] = psc["probe_suite_sha256"]
        for s in pend_c:
            t0 = time.perf_counter()
            tasks_c = build_verified_task_suite("pointmaze_medium", distractor="none", seed=s, n_tasks=20)
            m, st = train_official_dino_wm_fs5(dsc, seed=s, frameskip=FRAMESKIP, n_steps=args.n_steps, batch_size=args.batch_size, device="cuda")
            print(f"    trained fs=5 s={s} in {st['train_time_sec']:.1f}s (loss={st['final_loss']:.4f}, tf={st['final_l_tf']:.4f}, ar={st['final_l_ar']:.4f})", flush=True)
            pr = evaluate_model_probes(m, psc, device="cuda")
            ro = evaluate_fs5_rollout_probes(m, psc, frameskip=FRAMESKIP, device="cuda")
            cem = evaluate_official_dinowm_fs5_mpc(m, backbone, "none", tasks_c, planner="cem", seed=s, device="cuda")
            gd = evaluate_official_dinowm_fs5_mpc(m, backbone, "none", tasks_c, planner="gd", seed=s, device="cuda")
            c_slot["runs"][str(s)] = {
                "seed": s, "wall_sec": round(time.perf_counter() - t0, 2),
                "train_stats": st, "probes": pr, "rollout": ro, "cem": cem, "gd": gd,
            }
            c_slot["summary"] = _summarize_runs(c_slot["runs"], SEEDS)
            _save_json(OUT_PATH, data)
            print(
                f"  [T1 CLEAN fs=5 s={s}] params={st['total_trainable_params']} tr={st['train_time_sec']:.1f}s "
                f"loss={st['final_loss']:.4f} (tf={st['final_l_tf']:.4f}, ar={st['final_l_ar']:.4f}) | "
                f"CEM ever={cem['ever_success_rate']:.2f} fin={cem['final_success_rate']:.2f} tol2={cem['success_tol_2_rate']:.2f} "
                f"prog={cem['mean_obj_progress']:+.3f} ({cem['plan_ms_per_env_step']:.1f}ms/env, {cem['plan_ms_per_macro_step']:.1f}ms/mac) | "
                f"GD ever={gd['ever_success_rate']:.2f} fin={gd['final_success_rate']:.2f} prog={gd['mean_obj_progress']:+.3f} ({gd['plan_ms_per_env_step']:.1f}ms/env) | "
                f"xy={pr['unseen_agent_xy_r2']:.4f} k5_xy={ro['rollout_k5_agent_xy_r2']:.4f} k10_xy={ro['rollout_k10_agent_xy_r2']:.4f}",
                flush=True,
            )
            del m; gc.collect(); torch.cuda.empty_cache()
        del dsc, psc; gc.collect(); torch.cuda.empty_cache()

    if args.clean_gate_only:
        print(f"\nClean Gate Only finished -> {OUT_PATH}", flush=True)
        return

    # --- 2. DAVIS PointMaze (`seeds 0..2`, exact Phase-5 SHA-256 & init_err parity!) ---
    d_slot = data.setdefault("pointmaze_medium_davis", {"runs": {}, "summary": {}})
    pend_d = [s for s in SEEDS if args.force or str(s) not in d_slot["runs"]]
    if pend_d:
        print(f"\n{'='*88}\nT1 Official ~19.85M DINO-WM (frameskip=5) DAVIS: seeds={pend_d}\n{'='*88}", flush=True)
        dsd = load_offline_dataset(str(DATASET_DIR / "pointmaze_medium_davis.pt"), backbone=backbone, device="cuda", verbose=True)
        assert dsd.get("distractor") == "train"
        psd = collect_unseen_probe_suite("pointmaze_medium", distractor="test", backbone=backbone, seed=900)
        assert psd["probe_suite_sha256"] == p5_sha, f"SHA mismatch! got={psd['probe_suite_sha256']} exp={p5_sha}"
        d_slot["probe_suite_sha256"] = p5_sha
        tasks_by_s = {s: build_verified_task_suite("pointmaze_medium", distractor="test", seed=s, n_tasks=20) for s in SEEDS}

        for s in pend_d:
            t0 = time.perf_counter()
            m, st = train_official_dino_wm_fs5(dsd, seed=s, frameskip=FRAMESKIP, n_steps=args.n_steps, batch_size=args.batch_size, device="cuda")
            pr = evaluate_model_probes(m, psd, device="cuda")
            assert pr["probe_suite_sha256"] == p5_sha and pr["unseen_test_clip_chance"] == p5_ch and pr["null_max_phys_drift_m"] == 0.0
            ro = evaluate_fs5_rollout_probes(m, psd, frameskip=FRAMESKIP, device="cuda")
            cem = evaluate_official_dinowm_fs5_mpc(m, backbone, "test", tasks_by_s[s], planner="cem", seed=s, device="cuda")
            gd = evaluate_official_dinowm_fs5_mpc(m, backbone, "test", tasks_by_s[s], planner="gd", seed=s, device="cuda")
            p5_inits = tuple(e["init_err"] for e in p5_pm["runs"]["vit_fcg_jepa_v2"][str(s)]["cem"]["episodes"])
            t1_inits = tuple(e["init_err"] for e in cem["episodes"])
            assert t1_inits == p5_inits, f"T1 DAVIS init_err mismatch vs Phase 5 on s={s}!"
            d_slot["runs"][str(s)] = {
                "seed": s, "wall_sec": round(time.perf_counter() - t0, 2),
                "train_stats": st, "probes": pr, "rollout": ro, "cem": cem, "gd": gd,
            }
            d_slot["summary"] = _summarize_runs(d_slot["runs"], SEEDS)
            _save_json(OUT_PATH, data)
            print(
                f"  [T1 DAVIS fs=5 s={s}] tr={st['train_time_sec']:.1f}s | "
                f"CEM ever={cem['ever_success_rate']:.2f} fin={cem['final_success_rate']:.2f} prog={cem['mean_obj_progress']:+.3f} ({cem['plan_ms_per_env_step']:.1f}ms/env) | "
                f"GD ever={gd['ever_success_rate']:.2f} fin={gd['final_success_rate']:.2f} prog={gd['mean_obj_progress']:+.3f} ({gd['plan_ms_per_env_step']:.1f}ms/env) | "
                f"xy={pr['unseen_agent_xy_r2']:.3f} xvid={pr['unseen_xvid_inv']:.3f} null={pr['unseen_null_drift']:.3f} k5_xy={ro['rollout_k5_agent_xy_r2']:.3f}",
                flush=True,
            )
            del m; gc.collect(); torch.cuda.empty_cache()
        del dsd, psd; gc.collect(); torch.cuda.empty_cache()

    if all(str(s) in d_slot["runs"] for s in SEEDS):
        d_slot["parity_verified"] = {
            "probe_suite_sha256": p5_sha, "matches_phase5_sha256": True,
            "unseen_test_clip_chance": p5_ch, "null_max_phys_drift_m": 0.0,
            "init_err_matches_phase5": True, "auxiliaries_deleted": True, "n_seeds": len(SEEDS),
        }
        # Compare vs v3.1 (or v3 fallback) on matching seeds 0..2
        ref_path = PHASE6_V31_PATH if PHASE6_V31_PATH.exists() else PHASE6_V3_PATH
        if ref_path.exists():
            ref = _load_json(ref_path)
            ref_runs = ref.get("envs", {}).get("pointmaze_medium_davis", {}).get("runs", {})
            if all(str(s) in ref_runs for s in SEEDS):
                pvs = {}
                for k in ("cem_ever_success_rate", "cem_final_success_rate", "cem_mean_obj_progress", "gd_ever_success_rate", "unseen_agent_xy_r2", "unseen_xvid_inv", "unseen_null_drift", "rollout_k5_agent_xy_r2", "rollout_k10_agent_xy_r2"):
                    t1_v = [_extract_metrics(d_slot["runs"][str(s)]).get(k) for s in SEEDS]
                    rf_v = [_extract_metrics(ref_runs[str(s)]).get(k) for s in SEEDS]
                    if all(x is not None for x in t1_v + rf_v):
                        pvs[k] = _stat_pair(rf_v, t1_v)
                d_slot["pvalues_v31_vs_t1_fs5"] = pvs
                d_slot["v31_reference_json"] = str(ref_path)
        _save_json(OUT_PATH, data)
        print(f"\nT1 Official DINO-WM frameskip=5 COMPLETE -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
