"""Shared 3D JEPA regularization losses, episode reshaping, and horizon utilities.

Shared cleanly across ViT-FCG-JEPA and all Cycle-0 baselines (DINO-WM, SIGReg,
AC-MTM, SlowSVReg, JEPA-Bisim, CF-JEPA) to enforce strict parity and zero duplication.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.stats import chi as scipy_chi
import torch
import torch.nn.functional as F


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def reshape_dataset_episodes(
    dataset: Dict[str, Any],
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Reshape flat offline dataset into (N_eps, T+1, 256, 384) tokens and (N_eps, T, A) actions."""
    tokens, actions = dataset["tokens"], dataset["actions"].float()
    ep_ids, step_ids = dataset["episode_ids"].long(), dataset["step_ids"].long()
    unique_eps, counts = torch.unique_consecutive(ep_ids, return_counts=True)
    n_eps, t_p1 = int(unique_eps.shape[0]), int(counts[0].item())
    assert torch.all(counts == t_p1) and tokens.shape[0] == n_eps * t_p1
    assert torch.equal(step_ids.cpu(), torch.arange(t_p1, dtype=torch.long).repeat(n_eps))
    tok_ep = tokens.reshape(n_eps, t_p1, tokens.shape[1], tokens.shape[2])
    act_ep = actions.reshape(n_eps, t_p1, actions.shape[-1])[:, : t_p1 - 1, :].contiguous()
    gt_ep = (
        dataset["read_only_gt_states"].float().reshape(n_eps, t_p1, -1)
        if dataset.get("read_only_gt_states") is not None
        else None
    )
    clip_ep = dataset["clip_ids"].reshape(n_eps, t_p1) if dataset.get("clip_ids") is not None else None
    return tok_ep, act_ep, gt_ep, clip_ep


_CHI_CACHE: Dict[Tuple[int, int, str], torch.Tensor] = {}


def _chi_quantiles(n: int, d: int, device: torch.device) -> torch.Tensor:
    key = (n, d, str(device))
    if key not in _CHI_CACHE:
        probs = (np.arange(n, dtype=np.float64) + 0.5) / float(n)
        _CHI_CACHE[key] = torch.from_numpy(scipy_chi.ppf(probs, df=d).astype(np.float32)).to(device)
    return _CHI_CACHE[key]


def polarreg_loss(z: torch.Tensor) -> torch.Tensor:
    n, d = z.shape
    norms = torch.linalg.norm(z, dim=-1)
    loss_r = F.mse_loss(torch.sort(norms).values, _chi_quantiles(n, d, z.device)) / float(d)
    zh = z / (norms.unsqueeze(-1) + 1e-6)
    cov_u = ((float(d) / float(n)) * (zh.T @ zh) - torch.eye(d, device=z.device, dtype=z.dtype)).pow(2).mean()
    zs = zh[:256]
    sq = torch.cdist(zs, zs).pow(2)
    unif = torch.log(torch.exp(-2.0 * sq[~torch.eye(zs.shape[0], dtype=torch.bool, device=z.device)]).mean() + 1e-8)
    return loss_r + zh.mean(0).pow(2).sum() + cov_u + 0.25 * (unif + 2.0)


def svreg_loss(z: torch.Tensor, gamma: float = 0.50, num_proj: int = 128) -> torch.Tensor:
    zc = z - z.mean(0, keepdim=True)
    u = F.normalize(torch.randn(z.shape[-1], num_proj, device=z.device, dtype=z.dtype), dim=0)
    pstd = torch.sqrt((zc @ u).var(0, unbiased=False) + 1e-6)
    dstd = torch.sqrt(zc.var(0, unbiased=False) + 1e-6)
    return 6.0 * F.relu(gamma - pstd).pow(2).mean() + (dstd - gamma).pow(2).mean() + 0.05 * z.mean(0).pow(2).mean()


def one_sided_cap_reg_loss(z_all: torch.Tensor, step: int, n_steps: int, gamma: float = 1.00) -> torch.Tensor:
    w_end = min(190, max(20, int(0.22 * n_steps)))
    w_start = max(10, w_end // 2)
    if step < w_start:
        return 0.80 * polarreg_loss(z_all)
    zc = z_all - z_all.mean(0, keepdim=True)
    l_var = F.relu(gamma - torch.sqrt(zc.var(0, unbiased=False) + 1e-6)).pow(2).mean()
    u = F.normalize(torch.randn(z_all.shape[-1], 256, device=z_all.device, dtype=z_all.dtype), dim=0)
    l_sl = F.relu(0.95 * gamma - torch.sqrt((zc @ u).var(0, unbiased=False) + 1e-6)).pow(2).mean()
    cap = 1.55 * (l_var + 2.5 * l_sl)
    if step < w_end:
        b = float(step - w_start) / float(max(1, w_end - w_start))
        return (1.0 - b) * (0.80 * polarreg_loss(z_all)) + b * cap
    return cap


def calibrated_stasis_overshoot(z0: torch.Tensor, zp: torch.Tensor, zt: torch.Tensor) -> torch.Tensor:
    return F.relu(torch.linalg.norm(zp - z0.detach(), dim=-1) - torch.linalg.norm(zt.detach() - z0.detach(), dim=-1)).pow(2).mean()


def noncausal_parseval_orthogonality(feat: torch.Tensor, y_nc: torch.Tensor) -> torch.Tensor:
    k_nc = y_nc.shape[1]
    if k_nc == 0 or feat.shape[0] < 8:
        return torch.zeros((), device=feat.device, dtype=feat.dtype)
    fc, yc = feat - feat.mean(0, keepdim=True), (y_nc - y_nc.mean(0, keepdim=True)).detach()
    fn = fc / torch.sqrt(fc.var(0, unbiased=False) + 1e-4).unsqueeze(0)
    yn = yc / torch.sqrt(yc.var(0, unbiased=False) + 1e-4).unsqueeze(0)
    return ((fn.T @ yn) / float(feat.shape[0])).pow(2).sum() / float(max(k_nc, 4))


def build_2d_gaussian_kernel(sigma: float = 3.0, kernel_size: int = 13) -> torch.Tensor:
    ax = torch.arange(-(kernel_size // 2), kernel_size // 2 + 1, dtype=torch.float32)
    gy, gx = torch.meshgrid(ax, ax, indexing="ij")
    k = torch.exp(-(gx.pow(2) + gy.pow(2)) / (2.0 * sigma * sigma))
    return (k / k.sum()).view(1, 1, kernel_size, kernel_size)


def summarize_actions_horizon(actions_ep: torch.Tensor, k_hor: int) -> torch.Tensor:
    t_out = actions_ep.shape[1] - k_hor + 1
    if k_hor == 1:
        return actions_ep[:, :t_out, :].contiguous()
    aw = actions_ep.unfold(dimension=1, size=k_hor, step=1)
    return torch.cat([aw.sum(dim=-1), aw[..., 0], aw[..., -1]], dim=-1).contiguous()


def window_cut_gate(w_cut: torch.Tensor, k_hor: int) -> torch.Tensor:
    tv = w_cut.shape[1] - k_hor + 1
    wk = w_cut[:, :tv].clone()
    for j in range(1, k_hor):
        wk = wk * w_cut[:, j : j + tv]
    return wk
