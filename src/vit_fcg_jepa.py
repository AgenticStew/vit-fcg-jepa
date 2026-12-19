"""ViT-FCG-JEPA: Unified Domain-General Kronecker-Factorized Causal-Geometric JEPA.

Audited 3-Stage Architecture (ZERO moving-BG shortcuts, ZERO env-specific heuristics):
- Stage 1.0: Per-patch mean mu_p, exact D x D (384D / 1024D) reduced-rank ZCA (lam > 1e-4 * lam_max,
             storing W_D and W_D_inv), spatial demeaning X_tilde / X_ring, median-patch shot-cut gate w_t^cut.
- Stage 1.1: Split-half disjoint-episode spatial-first VIB inverse-dynamics encoder (d_inv=16, sigma_ib=0.15)
             with [c_t, c_{t+k}, c_{t+k}-c_t] heads (k in {1,3}, encoding pose + gripper hold state),
             action-free affine Ridge gauge alignment (R_{2->1}, b_{2->1}), active VIB eigenmodes, and best head q*.
- Stage 1.2: Unified domain-general causal discovery (100% identical on Clean & DAVIS):
             (a) Factorized cross-fitted RFF-bilinear Ridge Delta_hat^(k) (k in {1,3,12}, degree-<=2 spatial
                 polynomial ripple projected out of W_a) -> truncated-SVD V_sem_init (cap 96, union cap 112);
             (b) Post-Contact Arrival/Departure Token Harvest + 3-iter Hard-Negative Contrastive LDA +
                 Arm-Residualized Contact-Locality filter + Self-Verifying Balanced Fisher Multi-Instance
                 Split + 16x episode-permutation causal gate + Pass-2 residual causal pursuit;
             (c) Arm-Excluded Lag-12 Persistent Causal Local Sites (sqrt(N)-scaled z-gate, eff>3.0,
                 3x3 NMS, Post-Contact Arm-Absent Persistence, moving-event site merging, 16x causal gate).
- Stage 1.3: LIVE strict zero-Tikhonov Theorem-1 state ZCA (lam > 0.002 * lam_max) -> LIVE Round-1 & Round-2
             Causal Closure Wiener -> y_ctrl = [y_obj, y_emb] (r_active <= 64), kurtosis alpha_i, unwhitened
             2-condition y_nc guard (k_nc <= 64), and crisp Stage-1 background mask bg_mask_s1.
- Stage 2A:  Pure vector-space geodesic-contact shaping G_geo(y_ctrl) -> z_geo in R^{48/52} (rank-matched
             d_obj = min(24, max(4, r_obj)) when r_obj > 0), 0.0-skip topo dec, kurtosis alpha_i,
             one-sided CAP-Reg, VelocityDualBranchPredictor, calibrated Stasis Overshoot.
- Stage 2B:  Zero-shot unseen-video amortization into Stage-1-buffer-free NullSinkPatchAdapter +
             VelocityDualBranchPredictor via 3-donor smooth bg CutMix + factored O(d_c r_sem) Theorem-3
             norm-preserving full-patch P_perp noise (sigma_fg=0.12, sigma_bg=0.95) + local P_perp
             consistency + null-sink bg-attn suppression + z_geo-orthogonalized Parseval y_nc orth +
             dormant-object stasis + late detached clean predictor co-adaptation + explicit `del` of auxiliaries.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.losses_3d import (
    build_2d_gaussian_kernel,
    calibrated_stasis_overshoot,
    noncausal_parseval_orthogonality,
    one_sided_cap_reg_loss,
    polarreg_loss,
    reshape_dataset_episodes,
    set_seed,
    summarize_actions_horizon,
    svreg_loss,
    window_cut_gate,
)
from src.models_3d import JEPA3DWorldModel, NullSinkPatchAdapter, VelocityDualBranchPredictor


@torch.no_grad()
def _empirical_wiener_subspace(
    c_real: torch.Tensor, c_null_runs: torch.Tensor, c_wiener: float = 1.65, max_rank: int = 96, min_gate: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    d, n_perm = c_real.shape[0], c_null_runs.shape[0]
    c_nm = c_null_runs.mean(0)
    c_diff = 0.5 * ((c_real - c_nm) + (c_real - c_nm).T)
    evals, evecs = torch.linalg.eigh(c_diff)
    evals, evecs = torch.flip(evals, [0]), torch.flip(evecs, [1])
    null_c = c_null_runs - c_nm.unsqueeze(0)
    lmax = torch.tensor([float(torch.linalg.eigvalsh(0.5 * (null_c[r] + null_c[r].T))[-1]) for r in range(n_perm)], device=c_real.device, dtype=torch.float64)
    bulk = float(torch.median(lmax))
    dstd = torch.einsum("di,rdj,dj->ri", evecs, null_c, evecs).std(0, unbiased=True)
    denom = torch.maximum(dstd + 0.05 * float(dstd.median()) + 1e-10, torch.full_like(dstd, max(bulk / float(c_wiener), 1e-10)))
    snr = torch.clamp(evals, min=0.0) / denom
    gates = torch.clamp(1.0 - float(c_wiener) / torch.clamp(snr, min=1e-8), 0.0, 1.0)
    n_raw = int((gates > min_gate).sum())
    nk = min(n_raw, max_rank)
    vk = evecs[:, :nk].contiguous() if nk > 0 else torch.zeros((d, 0), device=c_real.device, dtype=torch.float64)
    gk = gates[:nk].contiguous() if nk > 0 else torch.zeros((0,), device=c_real.device, dtype=torch.float64)
    return vk, gk, {"n_raw": n_raw, "n_kept": nk, "bulk_edge": round(bulk, 6), "max_snr": round(float(snr[0]), 3) if d > 0 else 0.0}


@torch.no_grad()
def _qr_union(vecs_list: List[torch.Tensor], d: int, max_rank: int, device: torch.device) -> torch.Tensor:
    ne = [v.double() for v in vecs_list if v is not None and v.shape[1] > 0]
    if not ne:
        return torch.zeros((d, 0), device=device, dtype=torch.float64)
    u, s, _ = torch.linalg.svd(torch.cat(ne, dim=1), full_matrices=False)
    return u[:, : min(int((s > 1e-4 * float(s[0] + 1e-12)).sum()), max_rank)].contiguous()


# -----------------------------------------------------------------------------
# Stage 1.1: Gauge-Aligned Spatial-First VIB Inverse-Dynamics Encoder
# -----------------------------------------------------------------------------


class _VIBInverseDynamicsEncoder(nn.Module):
    def __init__(self, d_in: int = 384, act_dim: int = 5, c_dim: int = 16, n_att: int = 8, v_dim: int = 4) -> None:
        super().__init__()
        self.n_att, self.c_dim = int(n_att), int(c_dim)
        self.att_w = nn.Linear(d_in, n_att, bias=False)
        self.v_proj = nn.Linear(d_in, v_dim, bias=False)
        self.log_temp = nn.Parameter(torch.full((n_att,), math.log(8.0)))
        self.null_logit = nn.Parameter(torch.full((1, n_att, 1), 1.0))
        coords = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32)
        gv, gu = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("cu", gu.reshape(1, 1, 256), persistent=False)
        self.register_buffer("cv", gv.reshape(1, 1, 256), persistent=False)
        self.mu_net = nn.Sequential(nn.Linear(n_att * (3 + v_dim), 64), nn.LayerNorm(64), nn.GELU(), nn.Linear(64, c_dim))
        self.inv_k1 = nn.Sequential(nn.Linear(c_dim * 3, 64), nn.GELU(), nn.Linear(64, act_dim))
        self.inv_k3 = nn.Sequential(nn.Linear(c_dim * 3, 64), nn.GELU(), nn.Linear(64, act_dim * 3))

    def encode_mu_and_attn(self, xr_raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        xn, wn = F.normalize(xr_raw.float(), dim=-1), F.normalize(self.att_w.weight.float(), dim=-1)
        lg = F.linear(xn, wn).transpose(1, 2) * self.log_temp.exp().clamp(3.0, 18.0).view(1, -1, 1)
        att = F.softmax(torch.cat([lg, self.null_logit.expand(xn.shape[0], -1, -1)], -1), -1)[:, :, :256]
        m = att.sum(-1)
        eu, ev = (att * self.cu).sum(-1) / (m + 0.05), (att * self.cv).sum(-1) / (m + 0.05)
        va = torch.bmm(att, self.v_proj(xn)).reshape(xn.shape[0], -1)
        return self.mu_net(torch.cat([eu, ev, m, va], -1)), att

    def predict_actions(self, c0: torch.Tensor, ck: torch.Tensor, horizon: int) -> torch.Tensor:
        inp = torch.cat([c0, ck, ck - c0], dim=-1)
        return self.inv_k1(inp) if horizon == 1 else self.inv_k3(inp)


def _train_vib_split(
    xr_sp: torch.Tensor, act_sp: torch.Tensor, wc_sp: torch.Tensor,
    as1: torch.Tensor, as3: torch.Tensor, seed: int, sigma_ib: float = 0.15, n_steps: int = 380,
) -> _VIBInverseDynamicsEncoder:
    dev, (ne, tp1, _, d), ad = xr_sp.device, xr_sp.shape, act_sp.shape[-1]
    gen = torch.Generator(device=dev); gen.manual_seed(seed)
    vib = _VIBInverseDynamicsEncoder(d_in=d, act_dim=ad).to(dev)
    opt = torch.optim.AdamW(vib.parameters(), lr=6.0e-3, weight_decay=1.5e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=6.0e-4)
    a3, w3t, mt = summarize_actions_horizon(act_sp, 3), window_cut_gate(wc_sp, 3), max(1, tp1 - 3)
    for _ in range(n_steps):
        ei, ti = torch.randint(0, ne, (384,), generator=gen, device=dev), torch.randint(0, mt, (384,), generator=gen, device=dev)
        opt.zero_grad(set_to_none=True)
        mu, att = vib.encode_mu_and_attn(torch.cat([xr_sp[ei, ti], xr_sp[ei, ti + 1], xr_sp[ei, ti + 3]], 0))
        c0, c1, c3 = (mu + torch.randn(mu.shape, generator=gen, device=dev, dtype=mu.dtype) * sigma_ib).chunk(3, 0)
        w1, w3 = wc_sp[ei, ti].unsqueeze(-1), w3t[ei, ti].unsqueeze(-1)
        l1 = (w1 * (vib.predict_actions(c0, c1, 1) - act_sp[ei, ti] / as1).pow(2)).sum() / (w1.sum() * ad + 1e-6)
        l3 = (w3 * (vib.predict_actions(c0, c3, 3) - a3[ei, ti] / as3).pow(2)).sum() / (w3.sum() * ad * 3 + 1e-6)
        pn = att / (att.sum(-1, keepdim=True) + 1e-6)
        loss = l1 + l3 + 4.5e-3 * 0.5 * (mu / sigma_ib).pow(2).mean() + 0.018 * att.sum(-1).mean() - 0.010 * (pn * torch.log(pn + 1e-6)).sum(-1).mean()
        loss.backward(); torch.nn.utils.clip_grad_norm_(vib.parameters(), 5.0); opt.step(); sch.step()
    vib.eval()
    return vib


@torch.no_grad()
def _eval_vib_and_pick_head(
    vib: _VIBInverseDynamicsEncoder, xr_ep: torch.Tensor, acts_tr: torch.Tensor, wc_tr: torch.Tensor, sl_tr: slice,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    dev, (ne, tp1, n_p, d_in) = xr_ep.device, xr_ep.shape
    xf = xr_ep.reshape(-1, n_p, d_in)
    mus, atts = zip(*[vib.encode_mu_and_attn(xf[s : s + 1024]) for s in range(0, xf.shape[0], 1024)])
    mu_all, att_all = torch.cat(mus, 0), torch.cat(atts, 0).reshape(ne, tp1, vib.n_att, 256)
    coords = torch.linspace(-1.0, 1.0, 16, device=dev)
    gv, gu = torch.meshgrid(coords, coords, indexing="ij")
    gu_f, gv_f = gu.reshape(1, 1, 256), gv.reshape(1, 1, 256)
    a3 = summarize_actions_horizon(acts_tr, 3).reshape(-1, acts_tr.shape[-1] * 3).double()
    w3 = window_cut_gate(wc_tr, 3).reshape(-1).double()
    a3a = torch.cat([a3, torch.ones((a3.shape[0], 1), device=dev, dtype=torch.float64)], -1)
    sw = torch.sqrt(w3.clamp(min=0.0)).unsqueeze(-1)
    gram = (a3a * sw).T @ (a3a * sw) + 10.0 * torch.eye(a3a.shape[1], device=dev, dtype=torch.float64)
    best_q, best_r2 = 0, -1e9
    for q in range(vib.n_att):
        wq = att_all[sl_tr, :, q, :]
        ms = wq.sum(-1)
        if float(ms.mean()) < 0.10:
            continue
        uv = torch.stack([(wq * gu_f).sum(-1) / (ms + 0.05), (wq * gv_f).sum(-1) / (ms + 0.05)], -1)
        duv = (uv[:, 3:] - uv[:, :-3]).reshape(-1, 2).double()
        pred = a3a @ torch.linalg.solve(gram, (a3a * sw).T @ (duv * sw))
        dm = (duv * w3.unsqueeze(-1)).sum(0, keepdim=True) / (w3.sum() + 1e-8)
        r2 = float(1.0 - ((duv - pred).pow(2) * w3.unsqueeze(-1)).sum() / (((duv - dm).pow(2) * w3.unsqueeze(-1)).sum() + 1e-8))
        if r2 > best_r2:
            best_r2, best_q = r2, q
    wb, wm = att_all[:, :, best_q, :], att_all.mean(2)
    return mu_all, wb / (wb.sum(-1, keepdim=True) + 1e-8), wm / (wm.sum(-1, keepdim=True) + 1e-8), best_q


# -----------------------------------------------------------------------------
# Stage 1.2 & 1.3 Core Linear Algebra & Post-Contact Object Discovery
# -----------------------------------------------------------------------------


@torch.no_grad()
def _build_psi_and_phi(
    c_tr: torch.Tensor, c_ev: torch.Tensor, a_tr: torch.Tensor, a_ev: torch.Tensor,
    w_tr: torch.Tensor, gen: torch.Generator, d_psi0: int = 64, max_phi_act: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dev, d_c, d_a = c_tr.device, c_tr.shape[-1], a_tr.shape[-1]
    wn = (w_tr / (w_tr.sum() + 1e-8)).unsqueeze(-1)
    c_mu = (c_tr * wn).sum(0, keepdim=True)
    c_std = torch.sqrt(((c_tr - c_mu).pow(2) * wn).sum(0, keepdim=True) + 1e-4)
    ct_n, ce_n = ((c_tr - c_mu) / c_std).clamp(-6.0, 6.0), ((c_ev - c_mu) / c_std).clamp(-6.0, 6.0)
    a_mu = (a_tr * wn).sum(0, keepdim=True)
    a_std = torch.sqrt(((a_tr - a_mu).pow(2) * wn).sum(0, keepdim=True) + 1e-4)
    at_c, ae_c = (a_tr - a_mu) / a_std, (a_ev - a_mu) / a_std
    m0, m_act = d_psi0 - 1, max(6, min(32, (max_phi_act // max(d_a, 1)) - 1))
    om0 = torch.cat([
        torch.randn((d_c, m0 // 2), generator=gen, device=dev) * (0.55 / math.sqrt(max(d_c, 1))),
        torch.randn((d_c, m0 - m0 // 2), generator=gen, device=dev) * (1.15 / math.sqrt(max(d_c, 1))),
    ], 1)
    ph0 = torch.rand((m0,), generator=gen, device=dev) * (2.0 * math.pi)
    r0_tr = math.sqrt(2.0 / float(m0)) * torch.cos(ct_n @ om0 + ph0.unsqueeze(0))
    r0_ev = math.sqrt(2.0 / float(m0)) * torch.cos(ce_n @ om0 + ph0.unsqueeze(0))
    psi0_tr, psi0_ev = torch.cat([torch.ones((ct_n.shape[0], 1), device=dev), r0_tr], -1), torch.cat([torch.ones((ce_n.shape[0], 1), device=dev), r0_ev], -1)
    fc_tr, fc_ev = r0_tr[:, :m_act], r0_ev[:, :m_act]
    phi_tr = torch.cat([at_c, (fc_tr.unsqueeze(2) * at_c.unsqueeze(1)).reshape(ct_n.shape[0], -1)], -1)
    phi_ev = torch.cat([ae_c, (fc_ev.unsqueeze(2) * ae_c.unsqueeze(1)).reshape(ce_n.shape[0], -1)], -1)
    return psi0_tr, phi_tr, psi0_ev, phi_ev, fc_ev, ae_c


@torch.no_grad()
def _solve_factorized_horizon(
    c_ep: torch.Tensor, a_ep_k: torch.Tensor, x_ring_ep: torch.Tensor, w_cut_k: torch.Tensor,
    k_hor: int, q_poly: torch.Tensor, gen: torch.Generator, lam_grid: Tuple[float, ...] = (30.0, 300.0),
) -> Dict[str, Any]:
    dev, (n_eps, _, n_p, d_c), tv, d_a = x_ring_ep.device, x_ring_ep.shape, a_ep_k.shape[1], a_ep_k.shape[-1]
    half, sub_p, folds_out = n_eps // 2, torch.arange(0, n_p, 8, device=dev), []
    for sl_tr, sl_ev in [(slice(0, half), slice(half, n_eps)), (slice(half, n_eps), slice(0, half))]:
        ntr, nev = x_ring_ep[sl_tr].shape[0], x_ring_ep[sl_ev].shape[0]
        w_tr, w_ev = w_cut_k[sl_tr].reshape(-1).float(), w_cut_k[sl_ev].reshape(-1).float()
        p0t, pht, p0e, phe, fce, aec = _build_psi_and_phi(
            c_ep[sl_tr, :tv].reshape(-1, c_ep.shape[-1]).float(), c_ep[sl_ev, :tv].reshape(-1, c_ep.shape[-1]).float(),
            a_ep_k[sl_tr].reshape(-1, d_a).float(), a_ep_k[sl_ev].reshape(-1, d_a).float(), w_tr, gen,
        )
        p0, pa = p0t.shape[1], pht.shape[1]
        zt, ze = torch.cat([p0t, pht], -1).double(), torch.cat([p0e, phe], -1).double()
        sw = torch.sqrt(w_tr.double().clamp(min=0.0)).unsqueeze(-1)
        zwt = zt * sw; gram = zwt.T @ zwt
        dx_trs = (x_ring_ep[sl_tr, k_hor : k_hor + tv, sub_p].float() - x_ring_ep[sl_tr, :tv, sub_p].float()).reshape(ntr * tv, -1).double()
        dx_evs = (x_ring_ep[sl_ev, k_hor : k_hor + tv, sub_p].float() - x_ring_ep[sl_ev, :tv, sub_p].float()).reshape(nev * tv, -1).double()
        rhs_s, best_lam, best_mse = zwt.T @ (dx_trs * sw), lam_grid[0], float("inf")
        for lam in lam_grid:
            reg = torch.full((p0 + pa,), float(lam), device=dev, dtype=torch.float64); reg[0] = 1e-6
            mse = float(((dx_evs - ze @ torch.linalg.solve(gram + torch.diag(reg), rhs_s)).pow(2) * w_ev.double().unsqueeze(-1)).sum())
            if mse < best_mse:
                best_mse, best_lam = mse, lam
        reg = torch.full((p0 + pa,), float(best_lam), device=dev, dtype=torch.float64); reg[0] = 1e-6
        a_sol = torch.linalg.solve(gram + torch.diag(reg), (zt * w_tr.double().unsqueeze(-1)).T).float()
        w0_f, wa_f = torch.empty((p0, n_p, d_c), device=dev, dtype=torch.float16), torch.empty((pa, n_p, d_c), device=dev)
        for p0i in range(0, n_p, 32):
            p1i = min(n_p, p0i + 32)
            dx_tr = (x_ring_ep[sl_tr, k_hor : k_hor + tv, p0i:p1i].float() - x_ring_ep[sl_tr, :tv, p0i:p1i].float()).reshape(ntr * tv, -1)
            wb = (a_sol @ dx_tr).reshape(p0 + pa, p1i - p0i, d_c)
            w0_f[:, p0i:p1i], wa_f[:, p0i:p1i] = wb[:p0].half(), wb[p0:]
        wa_f = wa_f - torch.einsum("pk,rkd->rpd", q_poly, torch.einsum("pk,rpd->rkd", q_poly, wa_f))
        g_act = sum((wa_f[:, p0i : min(n_p, p0i + 32)].reshape(pa, -1) @ wa_f[:, p0i : min(n_p, p0i + 32)].reshape(pa, -1).T).double() for p0i in range(0, n_p, 32))
        ep = ((phe.double() @ g_act) * phe.double()).sum(-1).clamp(min=0.0)
        em = float((ep * w_ev.double()).sum() / (float(w_ev.sum()) + 1e-8)) + 1e-8
        folds_out.append({
            "sl_ev": sl_ev, "n_ev_ep": nev, "psi0_ev": p0e, "phi_ev": phe, "fc_ev": fce, "ae_c_ep": aec.reshape(nev, tv, d_a),
            "w_ev": w_ev, "w_lev_ev": (torch.clamp(0.5 + 1.5 * (ep / em), 0.5, 6.0) * w_ev.double()).float(), "w0": w0_f, "wa": wa_f.half(),
        })
    return {"k": k_hor, "tv": tv, "folds": folds_out}


@torch.no_grad()
def _compute_c_sem_and_lag12_sites(
    solved: Dict[int, Dict[str, Any]], x_ring_ep: torch.Tensor, wp_mat: torch.Tensor,
    m_na_by_k: Dict[int, torch.Tensor], g_dil: torch.Tensor, gen: torch.Generator, n_perm: int = 16, lev_mode: str = "causal_pred",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dev, (n_eps, _, n_p, d_c) = x_ring_ep.device, x_ring_ep.shape
    half = n_eps // 2
    p_h2 = [torch.randperm(n_eps - half, generator=gen, device=dev) for _ in range(n_perm)]
    p_h1 = [torch.randperm(half, generator=gen, device=dev) for _ in range(n_perm)]
    cat, cnat = torch.zeros((d_c, d_c), device=dev, dtype=torch.float64), torch.zeros((n_perm, d_c, d_c), device=dev, dtype=torch.float64)
    cot, cnot = torch.zeros((d_c, d_c), device=dev, dtype=torch.float64), torch.zeros((n_perm, d_c, d_c), device=dev, dtype=torch.float64)
    tp12_r, tp12_n, tp12_d = torch.zeros((n_p,), device=dev, dtype=torch.float64), torch.zeros((n_perm, n_p), device=dev, dtype=torch.float64), torch.zeros((n_p,), device=dev, dtype=torch.float64)
    hs_all, hs_obj = sorted(solved.keys()), [k for k in sorted(solved.keys()) if k >= 3]

    for kh in hs_all:
        sk, tv = solved[kh], solved[kh]["tv"]
        cak, cnak, cok, cnok, wad, wod = torch.zeros_like(cat), torch.zeros_like(cnat), torch.zeros_like(cot), torch.zeros_like(cnot), 0.0, 0.0
        for fi, fold in enumerate(sk["folds"]):
            sl, ne, psi0, phi, fc, ae_ep = fold["sl_ev"], fold["n_ev_ep"], fold["psi0_ev"], fold["phi_ev"], fold["fc_ev"], fold["ae_c_ep"]
            nf, w0_f, wa_f, pa = ne * tv, fold["w0"], fold["wa"], phi.shape[1]
            if lev_mode == "raw_cubic":
                eo = torch.zeros((nf,), device=dev)
                for p0 in range(0, n_p, 32):
                    p1 = min(n_p, p0 + 32)
                    dxp = (x_ring_ep[sl, kh : kh + tv, p0:p1].float() - x_ring_ep[sl, :tv, p0:p1].float()).reshape(nf, -1)
                    eo.add_((dxp - psi0 @ w0_f[:, p0:p1].float().reshape(psi0.shape[1], -1)).pow(2).mean(-1))
                w_use = (torch.clamp(eo / (eo.mean() + 1e-8), 0.5, 25.0) * fold["w_ev"]).float()
            else:
                w_use = fold["w_lev_ev"]
            wad += float(w_use.sum()) * float(n_p)
            phi_ps = [torch.cat([ae_ep[ep].reshape(nf, -1), (fc.unsqueeze(2) * ae_ep[ep].reshape(nf, -1).unsqueeze(1)).reshape(nf, -1)], -1) for ep in (p_h2 if fi == 0 else p_h1)]
            wa_wp = torch.einsum("pq,rqd->rpd", wp_mat, wa_f.float())
            m_r, m_n = torch.empty((pa, n_p, d_c), device=dev), torch.empty((n_perm, pa, n_p, d_c), device=dev)
            pw = (phi * w_use.unsqueeze(-1)).T; pw0 = pw @ psi0
            ppws = [(pp * w_use.unsqueeze(-1)).T for pp in phi_ps]; ppw0s = [ppw @ psi0 for ppw in ppws]
            for p0 in range(0, n_p, 32):
                p1 = min(n_p, p0 + 32)
                w0b = w0_f[:, p0:p1].float().reshape(psi0.shape[1], -1)
                dxb = (x_ring_ep[sl, kh : kh + tv, p0:p1].float() - x_ring_ep[sl, :tv, p0:p1].float()).reshape(nf, -1)
                m_r[:, p0:p1] = (pw @ dxb - pw0 @ w0b).reshape(pa, p1 - p0, d_c)
                for r in range(n_perm):
                    m_n[r, :, p0:p1] = (ppws[r] @ dxb - ppw0s[r] @ w0b).reshape(pa, p1 - p0, d_c)
            crf = torch.einsum("rpd,rpe->de", wa_wp.double(), torch.einsum("pq,rqd->rpd", wp_mat, m_r).double())
            cak.add_(0.5 * (crf + crf.T))
            for r in range(n_perm):
                cnf = torch.einsum("rpd,rpe->de", wa_wp.double(), torch.einsum("pq,rqd->rpd", wp_mat, m_n[r]).double())
                cnak[r].add_(0.5 * (cnf + cnf.T))
            del wa_wp, m_r, m_n
            if kh in hs_obj:
                m_na = m_na_by_k[kh][sl].reshape(nf, n_p)
                w_om = w_use.unsqueeze(-1) * m_na * g_dil[sl, :tv].reshape(nf, n_p)
                wod += float(w_om.sum())
                w_sm = (fold["w_ev"].unsqueeze(-1) * m_na) if kh == 12 else None
                if w_sm is not None:
                    tp12_d.add_(w_sm.double().sum(0))
                for p0 in range(0, n_p, 16):
                    p1 = min(n_p, p0 + 16)
                    dxr = (x_ring_ep[sl, kh : kh + tv, p0:p1].float() - x_ring_ep[sl, :tv, p0:p1].float()).reshape(nf, p1 - p0, d_c) - torch.einsum("nb,bpd->npd", psi0, w0_f[:, p0:p1].float())
                    wap = wa_f[:, p0:p1].float().double()
                    dxo = dxr * w_om[:, p0:p1].unsqueeze(-1)
                    cor = torch.einsum("rpd,rpe->de", wap, torch.einsum("nr,npd->rpd", phi, dxo).double())
                    cok.add_(0.5 * (cor + cor.T))
                    for r in range(n_perm):
                        cnok[r].add_(0.5 * (torch.einsum("rpd,rpe->de", wap, torch.einsum("nr,npd->rpd", phi_ps[r], dxo).double()) + torch.einsum("rpd,rpe->ed", wap, torch.einsum("nr,npd->rpd", phi_ps[r], dxo).double())))
                    if w_sm is not None:
                        dxs = dxr * w_sm[:, p0:p1].unsqueeze(-1)
                        tp12_r[p0:p1].add_((wap * torch.einsum("nr,npd->rpd", phi, dxs).double()).sum((0, 2)))
                        for r in range(n_perm):
                            tp12_n[r, p0:p1].add_((wap * torch.einsum("nr,npd->rpd", phi_ps[r], dxs).double()).sum((0, 2)))
        for cm, cnm, den, tc, tcn, nh in [(cak, cnak, wad, cat, cnat, len(hs_all)), (cok, cnok, wod, cot, cnot, len(hs_obj))]:
            if den <= 1.0:
                continue
            cm, cnm = cm / den, cnm / den
            mn = cnm.mean(0)
            edge = float(torch.median(torch.tensor([float(torch.linalg.eigvalsh(0.5 * ((cnm[r] - mn) + (cnm[r] - mn).T))[-1]) for r in range(n_perm)], device=dev, dtype=torch.float64))) + 1e-10
            tc.add_((cm / edge) / float(nh)); tcn.add_((cnm / edge) / float(nh))
    den_p = tp12_d.clamp(min=10.0)
    return cat, cnat, cot, cnot, tp12_r / den_p, tp12_n / den_p.unsqueeze(0)


@torch.no_grad()
def _spherical_kmeans(pts_n: torch.Tensor, weights: torch.Tensor, k_init: int, seed: int) -> torch.Tensor:
    dev = pts_n.device
    if pts_n.shape[0] < 16:
        return torch.zeros((0, pts_n.shape[1]), device=dev)
    wn, rng = weights / (weights.sum() + 1e-12), torch.Generator(device=dev); rng.manual_seed(seed)
    ke = min(k_init, pts_n.shape[0])
    c = torch.empty((ke, pts_n.shape[1]), device=dev)
    c[0] = pts_n[torch.multinomial(wn, 1, generator=rng)[0]]
    md = torch.full((pts_n.shape[0],), 1e9, device=dev)
    for j in range(1, ke):
        md = torch.minimum(md, (1.0 - (pts_n @ c[j - 1]).clamp(-1.0, 1.0)).clamp(min=0.0))
        pp = wn * md.pow(2)
        c[j] = pts_n[torch.multinomial(pp / (pp.sum() + 1e-12), 1, generator=rng)[0]] if pp.sum() > 1e-12 else pts_n[j]
    for _ in range(25):
        a = (pts_n @ c.T).argmax(-1)
        for j in range(ke):
            mj = a == j
            if mj.any():
                c[j] = F.normalize((pts_n[mj] * wn[mj].unsqueeze(-1)).sum(0), dim=-1)
    return c


@torch.no_grad()
def _hard_negative_sharpen(xr_ep: torch.Tensor, protos: torch.Tensor, p_dist: torch.Tensor, n_iters: int = 3) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dev, nf, n_p, d_in = xr_ep.device, xr_ep.shape[0] * xr_ep.shape[1], xr_ep.shape[2], xr_ep.shape[3]
    sub = torch.linspace(0, nf - 1, min(1800, nf), dtype=torch.long, device=dev)
    xs = F.normalize(xr_ep.reshape(-1, n_p, d_in)[sub].float(), dim=-1)
    xf = xs.reshape(-1, d_in).double()
    cg = 0.5 * ((xf.T @ xf) + (xf.T @ xf).T) / float(xf.shape[0])
    ev, ec = torch.linalg.eigh(cg + 1.25 * (float(torch.trace(cg)) / float(d_in)) * torch.eye(d_in, device=dev, dtype=torch.float64))
    inv_s = (ec @ torch.diag(1.0 / ev.clamp(min=1e-6)) @ ec.T).float()
    inv_sh = (ec @ torch.diag(1.0 / torch.sqrt(ev.clamp(min=1e-6))) @ ec.T).float()
    if protos.shape[0] == 0:
        return protos, inv_s, inv_sh
    wc = F.normalize(protos.clone(), dim=-1)
    for _ in range(n_iters):
        wn = torch.empty_like(wc)
        for k0 in range(0, wc.shape[0], 16):
            k1 = min(wc.shape[0], k0 + 16)
            sim = torch.einsum("mpd,kd->mkp", xs, wc[k0:k1])
            t1v, t1i = sim.max(-1)
            mar = F.relu(t1v - torch.quantile(sim, 0.90, dim=-1))
            for j in range(k1 - k0):
                sel = mar[:, j] >= torch.quantile(mar[:, j], 0.65)
                if int(sel.sum()) < 20:
                    wn[k0 + j] = wc[k0 + j]; continue
                xss, sss, pkp = xs[sel], sim[sel, j], t1i[sel, j]
                pw = F.softmax(sss.masked_fill(p_dist[pkp] > 2.2, -1e4) * 15.0, -1)
                nw = F.softmax(sss.masked_fill(p_dist[pkp] < 3.5, -1e4) * 10.0, -1)
                wn[k0 + j] = F.normalize(((pw.unsqueeze(-1) * xss).sum(1).mean(0) - 0.85 * (nw.unsqueeze(-1) * xss).sum(1).mean(0)) @ inv_s, dim=-1)
        wc = wn
    return wc, inv_s, inv_sh


@torch.no_grad()
def _balanced_fisher_split(
    xr_ep: torch.Tensor, w_proto: torch.Tensor, pts_harv: torch.Tensor,
    p_dist: torch.Tensor, inv_s: torch.Tensor, inv_sh: torch.Tensor,
) -> Optional[torch.Tensor]:
    """Split a prototype firing on 2 same-class instances (e.g. red & blue cubes) via balanced Fisher LDA."""
    dev, nf, n_p, d_in = xr_ep.device, xr_ep.shape[0] * xr_ep.shape[1], xr_ep.shape[2], xr_ep.shape[3]
    sub = torch.linspace(0, nf - 1, min(2048, nf), dtype=torch.long, device=dev)
    xs = F.normalize(xr_ep.reshape(nf, n_p, d_in)[sub].float(), dim=-1)
    sim = torch.einsum("mpd,d->mp", xs, w_proto)
    p1_v, p1_i = sim.max(-1)
    p2_v, p2_i = sim.masked_fill(p_dist[p1_i] < 2.8, -1e4).max(-1)
    q90 = torch.quantile(sim, 0.90, dim=-1)
    has_2nd = (F.relu(p1_v - q90) > 0.08) & (F.relu(p2_v - q90) > 0.50 * F.relu(p1_v - q90))
    if float(has_2nd.float().mean()) < 0.25 or pts_harv.shape[0] < 32:
        return None
    idx_f = torch.where(has_2nd)[0]
    sh = pts_harv @ w_proto
    pc = pts_harv[sh >= torch.quantile(sh, 0.70)]
    if pc.shape[0] < 16:
        return None
    _, _, vh = torch.linalg.svd(((pc - pc.mean(0, keepdim=True)) @ inv_sh).double(), full_matrices=False)
    proj = (pc - pc.mean(0, keepdim=True)) @ inv_sh @ vh[0].float()
    if int((proj >= 0).sum()) < 4 or int((proj < 0).sum()) < 4:
        return None
    mu_a, mu_b = pc[proj >= 0].mean(0), pc[proj < 0].mean(0)
    far_bg = (p_dist[p1_i[idx_f]] >= 3.5) & (p_dist[p2_i[idx_f]] >= 3.5)
    mu_bg = (F.softmax(sim[idx_f].masked_fill(~far_bg, -1e4) * 10.0, -1).unsqueeze(-1) * xs[idx_f]).sum(1).mean(0)
    w_a = F.normalize((mu_a - 0.50 * mu_b - 0.45 * mu_bg) @ inv_s, dim=-1)
    w_b = F.normalize((mu_b - 0.50 * mu_a - 0.45 * mu_bg) @ inv_s, dim=-1)
    b_ar = torch.arange(len(idx_f), device=dev)
    for _ in range(3):
        sa, sb = torch.einsum("mpd,d->mp", xs[idx_f], w_a), torch.einsum("mpd,d->mp", xs[idx_f], w_b)
        s12 = sa[b_ar, p1_i[idx_f]] + sb[b_ar, p2_i[idx_f]]
        s21 = sa[b_ar, p2_i[idx_f]] + sb[b_ar, p1_i[idx_f]]
        pa_i = torch.where(s12 >= s21, p1_i[idx_f], p2_i[idx_f])
        pb_i = torch.where(s12 >= s21, p2_i[idx_f], p1_i[idx_f])
        xa, xb = xs[idx_f, pa_i], xs[idx_f, pb_i]
        ma_n = (F.softmax(sa.masked_fill(p_dist[pa_i] < 3.0, -1e4) * 10.0, -1).unsqueeze(-1) * xs[idx_f]).sum(1).mean(0)
        mb_n = (F.softmax(sb.masked_fill(p_dist[pb_i] < 3.0, -1e4) * 10.0, -1).unsqueeze(-1) * xs[idx_f]).sum(1).mean(0)
        w_a = F.normalize((xa.mean(0) - 0.50 * xb.mean(0) - 0.48 * ma_n) @ inv_s, dim=-1)
        w_b = F.normalize((xb.mean(0) - 0.50 * xa.mean(0) - 0.48 * mb_n) @ inv_s, dim=-1)
    return torch.stack([w_a, w_b], 0)


@torch.no_grad()
def _contact_locality_ratio(fk: torch.Tensor, uv_a: torch.Tensor, wk3: torch.Tensor, wk12: Optional[torch.Tensor] = None) -> Tuple[float, float]:
    """Return (cloc_k3, persist_k12_noarm): passive moving objects move on contact AND stay moved after arm leaves."""
    dk = torch.hypot(uv_a[:, :, 0] - fk[:, :, 0], uv_a[:, :, 1] - fk[:, :, 1]) * 7.5
    d_min = torch.minimum(dk[:, :-3], dk[:, 3:])
    dfk = (fk[:, 3:] - fk[:, :-3]).pow(2).sum(-1)
    ok = wk3 > 0.7
    nk, fkk = (d_min < 4.5) & ok, (d_min > 5.5) & ok
    cloc3 = float(dfk[nk].mean() / (dfk[fkk].mean() + 1e-8)) if (int(nk.sum()) >= 30 and int(fkk.sum()) >= 30) else -1.0
    if wk12 is None or fk.shape[1] <= 14:
        return cloc3, cloc3
    d_w12 = dk.unfold(1, 13, 1).min(dim=-1).values
    noarm = (dk[:, :-12] > 3.2) & (dk[:, 12:] > 3.2) & (wk12 > 0.7)
    df12 = (fk[:, 12:] - fk[:, :-12]).pow(2).sum(-1)
    n12, f12 = (d_w12 < 4.5) & noarm, (d_w12 > 6.0) & noarm
    pc12 = float(df12[n12].mean() / (df12[f12].mean() + 1e-8)) if (int(n12.sum()) >= 25 and int(f12.sum()) >= 25) else -1.0
    return cloc3, pc12


@torch.no_grad()
def _residualize_arm_rff(fn: torch.Tensor, c_arm_ep: torch.Tensor, gen: torch.Generator) -> Tuple[torch.Tensor, float]:
    dev, (ne, tp1, df), dc = fn.device, fn.shape, c_arm_ep.shape[-1]
    half, cf = ne // 2, c_arm_ep.reshape(-1, dc).float()
    cn = ((cf - cf.mean(0, keepdim=True)) / torch.sqrt(cf.var(0, unbiased=False, keepdim=True) + 1e-4)).clamp(-6.0, 6.0)
    om = torch.cat([
        torch.randn((dc, 24), generator=gen, device=dev) * (0.55 / math.sqrt(max(dc, 1))),
        torch.randn((dc, 24), generator=gen, device=dev) * (1.15 / math.sqrt(max(dc, 1))),
    ], 1)
    ph = torch.rand((48,), generator=gen, device=dev) * (2.0 * math.pi)
    psi = torch.cat([torch.ones((cn.shape[0], 1), device=dev), math.sqrt(2.0 / 48.0) * torch.cos(cn @ om + ph.unsqueeze(0))], -1).reshape(ne, tp1, -1).double()
    fn_r = torch.empty_like(fn)
    for sl_tr, sl_ev in [(slice(0, half), slice(half, ne)), (slice(half, ne), slice(0, half))]:
        zt, ze = psi[sl_tr].reshape(-1, psi.shape[-1]), psi[sl_ev].reshape(-1, psi.shape[-1])
        grm = zt.T @ zt
        rg = torch.full((zt.shape[1],), 0.02 * max(float(torch.diag(grm).mean()), 1.0), device=dev, dtype=torch.float64); rg[0] = 1e-6
        ws = torch.linalg.solve(grm + torch.diag(rg), zt.T @ fn[sl_tr].reshape(-1, df).double())
        fn_r[sl_ev] = (fn[sl_ev].reshape(-1, df).double() - ze @ ws).float().reshape(-1, tp1, df)
    rem = float(fn_r.var(unbiased=False)) / (float(fn.var(unbiased=False)) + 1e-8)
    return (fn_r - fn_r.mean((0, 1), keepdim=True)) / torch.sqrt(fn_r.var((0, 1), unbiased=False, keepdim=True) + 1e-6), rem


@torch.no_grad()
def _gate_causal_candidates(
    cand_feats: List[torch.Tensor], c_arm_ep: torch.Tensor, actions_g: torch.Tensor, w_cut: torch.Tensor,
    gen: torch.Generator, c_wiener: float = 1.65, horizons: Tuple[int, ...] = (3, 6), min_r2: float = 0.015,
    max_sel: int = 6, min_unexp: float = 0.25, lev_mode: str = "causal_pred", residualize_arm: bool = True, z_mult: float = 2.4,
) -> Tuple[List[int], List[float]]:
    dev, (ne, tp1) = actions_g.device, c_arm_ep.shape[:2]
    half, el = ne // 2, tp1 - 1
    hs = [k for k in horizons if el >= k + 4] or [1, 3]
    p2, p1 = [torch.randperm(ne - half, generator=gen, device=dev) for _ in range(16)], [torch.randperm(half, generator=gen, device=dev) for _ in range(16)]
    a_h, w_h = {k: summarize_actions_horizon(actions_g, k) for k in hs}, {k: window_cut_gate(w_cut, k) for k in hs}
    snrs, normed = [], []
    for fk in cand_feats:
        fk_c = fk - fk.mean((0, 1), keepdim=True)
        if float((fk - fk.mean(1, keepdim=True)).pow(2).mean()) / (float(fk_c.pow(2).mean()) + 1e-8) < 0.015:
            snrs.append(0.0); normed.append(None); continue
        fn = fk_c / torch.sqrt(fk_c.pow(2).mean((0, 1), keepdim=True) + 1e-6)
        if residualize_arm:
            fn_t, rem = _residualize_arm_rff(fn, c_arm_ep, gen)
            if rem < 0.20:
                snrs.append(0.0); normed.append(None); continue
        else:
            fn_t = fn
        normed.append(fn_t)
        zb = 0.0
        for kh in hs:
            ak, wk = a_h[kh], w_h[kh]; tv = ak.shape[1]
            dy, cc = fn_t[:, kh : kh + tv] - fn_t[:, :tv], torch.cat([c_arm_ep[:, :tv], fn_t[:, :tv]], -1)
            tr_r, tr_n, wd = 0.0, torch.zeros((16,), device=dev, dtype=torch.float64), 0.0
            for fi, (sl_tr, sl_ev) in enumerate([(slice(0, half), slice(half, ne)), (slice(half, ne), slice(0, half))]):
                nee = dy[sl_ev].shape[0]
                p0t, pht, p0e, phe, fce, aec = _build_psi_and_phi(cc[sl_tr].reshape(-1, cc.shape[-1]), cc[sl_ev].reshape(-1, cc.shape[-1]), ak[sl_tr].reshape(-1, ak.shape[-1]), ak[sl_ev].reshape(-1, ak.shape[-1]), wk[sl_tr].reshape(-1), gen, 32, 128)
                p0, pa = p0t.shape[1], pht.shape[1]
                zt, sw = torch.cat([p0t, pht], -1).double(), torch.sqrt(wk[sl_tr].reshape(-1).double().clamp(min=0.0)).unsqueeze(-1)
                grm = (zt * sw).T @ (zt * sw)
                rg = torch.full((p0 + pa,), 0.04 * max(float(torch.diag(grm).mean()), 1.0), device=dev, dtype=torch.float64); rg[0] = 1e-6
                ws = torch.linalg.solve(grm + torch.diag(rg), (zt * sw).T @ (dy[sl_tr].reshape(-1, fn_t.shape[-1]).double() * sw))
                yr = dy[sl_ev].reshape(-1, fn_t.shape[-1]).double() - p0e.double() @ ws[:p0]
                dh, we = phe.double() @ ws[p0:], wk[sl_ev].reshape(-1).double()
                if lev_mode == "raw_cubic":
                    eo = yr.pow(2).mean(-1); lev = torch.clamp(eo / (eo.mean() + 1e-8), 0.5, 25.0) * we
                else:
                    ep = dh.pow(2).mean(-1); lev = torch.clamp(0.5 + 1.5 * (ep / ((ep * we).sum() / (we.sum() + 1e-8) + 1e-8)), 0.5, 6.0) * we
                yw = yr * lev.unsqueeze(-1)
                tr_r += float((dh * yw).sum()); wd += float(we.sum())
                ae_ep = aec.reshape(nee, tv, -1)
                for r_i, ep_p in enumerate(p2 if fi == 0 else p1):
                    ap = ae_ep[ep_p].reshape(-1, ae_ep.shape[-1])
                    tr_n[r_i].add_((torch.cat([ap, (fce.unsqueeze(2) * ap.unsqueeze(1)).reshape(ap.shape[0], -1)], -1).double() @ ws[p0:] * yw).sum())
            tr_r, tr_n = tr_r / max(wd, 1.0), tr_n / max(wd, 1.0)
            tmu, tsd = float(tr_n.mean()), float(tr_n.std(unbiased=True)) + 1e-8
            r2k = max(0.0, tr_r - tmu) / (float((dy.pow(2).sum(-1) * wk).sum() / (wk.sum() + 1e-8)) + 1e-8)
            zb = max(zb, (max(0.0, tr_r - tmu) / tsd) if r2k >= min_r2 else 0.0)
        snrs.append(zb)
    passing = sorted([i for i, z in enumerate(snrs) if z > z_mult * c_wiener], key=lambda i: snrs[i], reverse=True)
    sub_f = torch.linspace(0, ne * tp1 - 1, min(2048, ne * tp1), dtype=torch.long, device=dev)
    basis, sel = torch.zeros((len(sub_f), 0), device=dev, dtype=torch.float64), []
    for i in passing:
        if len(sel) >= max_sel:
            break
        fm = normed[i].reshape(ne * tp1, -1)[sub_f].double()
        fm = fm - fm.mean(0, keepdim=True)
        if basis.shape[1] > 0 and float((fm - basis @ (basis.T @ fm)).pow(2).sum()) / (float(fm.pow(2).sum()) + 1e-12) < min_unexp:
            continue
        sel.append(i)
        basis, _ = torch.linalg.qr(torch.cat([basis, fm], 1), mode="reduced")
    return sel, [round(snrs[i], 2) for i in sel]


# -----------------------------------------------------------------------------
# Stage 1 Cache & Deterministic Transform (Strictly Deleted Before Test Eval!)
# -----------------------------------------------------------------------------


@dataclass
class Stage1ViTCache:
    y_ctrl: torch.Tensor
    y_nc: torch.Tensor
    alpha: torch.Tensor
    step_surprise_w: torch.Tensor
    w_cut: torch.Tensor
    mu_p: torch.Tensor
    w_d: torch.Tensor
    w_d_inv: torch.Tensor
    v_sem_full: torch.Tensor
    p_perp_full: torch.Tensor
    bg_mask_50: torch.Tensor
    vib_pair: Optional[Tuple[Any, ...]]
    naive_pca_proj: Optional[Tuple[torch.Tensor, torch.Tensor]]
    w_protos: torch.Tensor
    site_masks: torch.Tensor
    site_pcs: torch.Tensor
    u_bg16: torch.Tensor
    h_mu: torch.Tensor
    h_std: torch.Tensor
    w_wh_h: torch.Tensor
    u_ctrl_h: torch.Tensor
    ctrl_std: torch.Tensor
    d_c_eff: int
    r_sem: int
    d_eff_h: int
    r_active: int
    k_nc: int
    stage1_sec: float
    # v3 Unsupervised Embodiment-vs-Object Factorization Fields (zero extra test-time params; deleted pre-eval!)
    has_prim: bool = False
    w_sec: Optional[torch.Tensor] = None
    v_sem_arm8: Optional[torch.Tensor] = None
    sec_use_fg: Optional[torch.Tensor] = None
    y_emb: Optional[torch.Tensor] = None
    y_obj: Optional[torch.Tensor] = None
    alpha_emb: Optional[torch.Tensor] = None
    alpha_obj: Optional[torch.Tensor] = None
    step_surprise_w_obj: Optional[torch.Tensor] = None
    r_emb: int = 0
    r_obj: int = 0
    h_obj_mu: Optional[torch.Tensor] = None
    h_obj_std: Optional[torch.Tensor] = None
    w_wh_obj: Optional[torch.Tensor] = None
    u_ctrl_obj: Optional[torch.Tensor] = None
    obj_std: Optional[torch.Tensor] = None
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    @torch.no_grad()
    def _build_h_emb_obj_bg(
        self, xb_raw: torch.Tensor, c_al: Optional[torch.Tensor] = None, w_best: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        dev = self.mu_p.device
        coords = torch.linspace(-1.0, 1.0, 16, device=dev)
        gv, gu = torch.meshgrid(coords, coords, indexing="ij")
        gu_1, gv_1 = gu.reshape(1, 256, 1), gv.reshape(1, 256, 1)
        xc = xb_raw.to(dev, non_blocking=True).float() - self.mu_p.unsqueeze(0)
        xr_raw = (xc - xc.mean(1, keepdim=True)).clamp(-50.0, 50.0)
        x_ring = torch.matmul(xr_raw, self.w_d).clamp(-50.0, 50.0)
        if c_al is None or w_best is None:
            if self.vib_pair is not None:
                v1, v2, r21, b21, q1, q2, c_mu_v, v_vib_act = self.vib_pair
                m1, a1 = v1.encode_mu_and_attn(xr_raw); m2, a2 = v2.encode_mu_and_attn(xr_raw)
                c_al = torch.matmul(0.5 * (m1 + m2 @ r21 + b21) - c_mu_v, v_vib_act)
                wb = 0.5 * (a1[:, q1] + a2[:, q2]); w_best = wb / (wb.sum(-1, keepdim=True) + 1e-8)
            else:
                mu_q, proj_q = self.naive_pca_proj
                c_al = torch.matmul(xr_raw.reshape(xb_raw.shape[0], 2, 8, 2, 8, -1).mean((2, 4)).reshape(xb_raw.shape[0], -1) - mu_q, proj_q)
                w_best = torch.full((xb_raw.shape[0], 256), 1.0 / 256.0, device=dev)
        emb_parts = [c_al, (w_best * gu_1.squeeze(-1)).sum(-1, keepdim=True), (w_best * gv_1.squeeze(-1)).sum(-1, keepdim=True)]
        if self.v_sem_arm8 is not None and self.v_sem_arm8.shape[1] > 0:
            x_arm = torch.einsum("bp,bpd->bd", w_best, x_ring)
            emb_parts.append(torch.matmul(x_arm, self.v_sem_arm8))
        xn = F.normalize(xr_raw, dim=-1)
        if self.has_prim and self.w_protos.shape[0] > 0:
            att0 = F.softmax(torch.matmul(xn, self.w_protos[0:1].T) * 22.0, dim=1)
            emb_parts.append(torch.stack([(att0 * gu_1).sum(1), (att0 * gv_1).sum(1)], -1).reshape(xb_raw.shape[0], -1))
        obj_parts: List[torch.Tensor] = []
        ws_sec = self.w_sec if self.w_sec is not None else (self.w_protos[1:] if self.has_prim else self.w_protos)
        if ws_sec.shape[0] > 0:
            sim_s = torch.matmul(xn, ws_sec.T)
            att_s = F.softmax(sim_s * 22.0, dim=1)
            uv_s = torch.stack([(att_s * gu_1).sum(1), (att_s * gv_1).sum(1)], -1).reshape(xb_raw.shape[0], -1)
            obj_parts.append(uv_s)
            if self.sec_use_fg is not None and bool(self.sec_use_fg.any()):
                fg_m = torch.sigmoid((sim_s.topk(2, dim=1).values.mean(1) - 0.22) * 14.0)
                obj_parts.append(fg_m[:, self.sec_use_fg])
        if self.site_masks.shape[0] > 0:
            xs = torch.einsum("sp,bpd->bsd", self.site_masks, x_ring)
            obj_parts.append(torch.einsum("bsd,sdk->bsk", xs, self.site_pcs).reshape(xb_raw.shape[0], -1))
        x_perp = x_ring - torch.matmul(torch.matmul(x_ring, self.v_sem_full), self.v_sem_full.T)
        xq = x_perp.reshape(xb_raw.shape[0], 2, 8, 2, 8, -1).mean((2, 4)).reshape(xb_raw.shape[0], -1)
        h_obj = torch.cat(obj_parts, -1) if obj_parts else None
        return torch.cat(emb_parts, -1), h_obj, torch.matmul(xq, self.u_bg16)

    @torch.no_grad()
    def transform_tokens(self, tokens: torch.Tensor, chunk_size: int = 512) -> torch.Tensor:
        outs = []
        for s in range(0, tokens.shape[0], chunk_size):
            he, ho, _ = self._build_h_emb_obj_bg(tokens[s : s + chunk_size])
            ye = torch.matmul(torch.matmul((he - self.h_mu) / self.h_std, self.w_wh_h), self.u_ctrl_h) / self.ctrl_std.unsqueeze(0)
            if self.r_obj > 0 and ho is not None and self.u_ctrl_obj is not None:
                yo = torch.matmul(torch.matmul((ho - self.h_obj_mu) / self.h_obj_std, self.w_wh_obj), self.u_ctrl_obj) / self.obj_std.unsqueeze(0)
                outs.append(torch.cat([yo, ye], -1))
            else:
                outs.append(ye)
        return torch.cat(outs, 0)


# -----------------------------------------------------------------------------
# Full Unified Stage 1 (Steps 1.0 -> 1.1 -> 1.2 -> 1.3)
# -----------------------------------------------------------------------------


def run_stage1_vit_causal_discovery(
    tokens_ep: torch.Tensor, actions_ep: torch.Tensor, seed: int = 0, c_wiener: float = 1.65,
    r_sem_cap: int = 96, max_modes: int = 64, sigma_ib: float = 0.15, vib_steps: int = 380,
    use_local_branch: bool = True, use_shot_cut_gate: bool = True, leverage_mode: str = "causal_pred",
    conditioning_mode: str = "vib_split_half", use_knc_guard: bool = True,
    use_site_merge: bool = True, use_pass2_pursuit: bool = True, device: str | torch.device = "cuda",
) -> Stage1ViTCache:
    set_seed(seed + 5000)
    dev = torch.device(device if torch.cuda.is_available() or str(device) == "cpu" else "cpu")
    n_eps, t_p1, n_p, d_raw = tokens_ep.shape
    ep_len, act_dim, n_frames, half = t_p1 - 1, actions_ep.shape[-1], n_eps * t_p1, n_eps // 2
    assert n_p == 256 and d_raw >= 64 and half >= 2
    actions_g = actions_ep.to(dev, non_blocking=True).float()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    gen = torch.Generator(device=dev); gen.manual_seed(seed * 7919 + 313)
    chunk_f = 512 if d_raw > 512 else 1024
    ep_chunk_r = 10 if d_raw > 512 else 20
    tok_flat = tokens_ep.reshape(n_frames, n_p, d_raw)
    coords = torch.linspace(-1.0, 1.0, 16, device=dev)
    gv, gu = torch.meshgrid(coords, coords, indexing="ij")
    gu_f, gv_f, gu_1, gv_1 = gu.reshape(1, 1, 256), gv.reshape(1, 1, 256), gu.reshape(1, 256, 1), gv.reshape(1, 256, 1)
    uf, vf = gu.reshape(256), gv.reshape(256)
    q_poly, _ = torch.linalg.qr(torch.stack([torch.ones_like(uf), uf, vf, uf * uf, uf * vf, vf * vf], 1), mode="reduced")
    gy_i, gx_i = torch.meshgrid(torch.arange(16, device=dev, dtype=torch.float32), torch.arange(16, device=dev, dtype=torch.float32), indexing="ij")
    p_dist = torch.cdist(torch.stack([gx_i.reshape(256), gy_i.reshape(256)], -1), torch.stack([gx_i.reshape(256), gy_i.reshape(256)], -1))

    # --- STAGE 1.0: mu_p, 384x384 Reduced-Rank ZCA, Spatial Demean, Shot-Cut Gate ---
    with torch.no_grad():
        mu_p = (sum(tok_flat[s : s + chunk_f].to(dev, non_blocking=True).double().sum(0) for s in range(0, n_frames, chunk_f)) / float(n_frames)).float()
        cov_c = torch.zeros((d_raw, d_raw), device=dev, dtype=torch.float64)
        for s in range(0, n_frames, chunk_f):
            xf = (tok_flat[s : s + chunk_f].to(dev, non_blocking=True).double() - mu_p.double().unsqueeze(0)).reshape(-1, d_raw)
            cov_c.add_(xf.T @ xf)
        ec, vc = torch.linalg.eigh(0.5 * (cov_c + cov_c.T) / float(n_frames * n_p))
        ec = ec.clamp(min=0.0); ac = ec > (1e-4 * float(ec.max()))
        if int(ac.sum()) < 32:
            ac = torch.zeros_like(ec, dtype=torch.bool); ac[-min(64, d_raw) :] = True
        d_c = int(ac.sum().item())
        w_d = (vc[:, ac] / torch.sqrt(ec[ac] + 1e-12).unsqueeze(0)).float().contiguous()
        w_d_inv = (torch.sqrt(ec[ac]).unsqueeze(1) * vc[:, ac].T).float().contiguous()
        xr_raw, x_ring = torch.empty((n_frames, n_p, d_raw), device=dev, dtype=torch.float16), torch.empty((n_frames, n_p, d_c), device=dev, dtype=torch.float16)
        for s in range(0, n_frames, chunk_f):
            xb = tok_flat[s : s + chunk_f].to(dev, non_blocking=True).float() - mu_p.unsqueeze(0)
            xr = (xb - xb.mean(1, keepdim=True)).clamp(-50.0, 50.0)
            xr_raw[s : s + chunk_f], x_ring[s : s + chunk_f] = xr.half(), torch.matmul(xr, w_d).clamp(-50.0, 50.0).half()
        xr_ep, x_ring_ep = xr_raw.reshape(n_eps, t_p1, n_p, d_raw), x_ring.reshape(n_eps, t_p1, n_p, d_c)
        m_cut = torch.empty((n_eps, ep_len), device=dev)
        for e0 in range(0, n_eps, 16):
            xn = F.normalize(tokens_ep[e0 : min(n_eps, e0 + 16)].to(dev, non_blocking=True).float(), dim=-1)
            m_cut[e0 : min(n_eps, e0 + 16)] = torch.median(1.0 - (xn[:, 1:] * xn[:, :-1]).sum(-1), -1).values
        if use_shot_cut_gate:
            med_e = torch.median(m_cut, 1, keepdim=True).values
            sc_e = torch.clamp(1.4826 * torch.median((m_cut - med_e).abs(), 1, keepdim=True).values, min=0.25 * med_e.clamp(min=0.05))
            w_cut = 1.0 / (1.0 + (F.relu(F.relu((m_cut - med_e) / sc_e) - 4.5) / 1.5).pow(4))
        else:
            w_cut = torch.ones((n_eps, ep_len), device=dev)
        cut_frac = float((w_cut < 0.5).float().mean())
    t_s10 = time.perf_counter()

    # --- STAGE 1.1: Gauge-Aligned VIB (or Naive Full-State PCA for Unit Test 1) ---
    vib_pair, naive_pca_proj = None, None
    if conditioning_mode == "vib_split_half":
        with torch.no_grad():
            as1 = torch.sqrt(actions_g.reshape(-1, act_dim).var(0, unbiased=False) + 1e-4).clamp(min=0.05)
            as3 = torch.sqrt(summarize_actions_horizon(actions_g, 3).reshape(-1, act_dim * 3).var(0, unbiased=False) + 1e-4).clamp(min=0.05)
        vib1 = _train_vib_split(xr_ep[:half], actions_g[:half], w_cut[:half], as1, as3, seed * 131 + 17, sigma_ib, vib_steps)
        vib2 = _train_vib_split(xr_ep[half:], actions_g[half:], w_cut[half:], as1, as3, seed * 131 + 29, sigma_ib, vib_steps)
        with torch.no_grad():
            m1, wb1, wm1, q1 = _eval_vib_and_pick_head(vib1, xr_ep, actions_g[:half], w_cut[:half], slice(0, half))
            m2, wb2, wm2, q2 = _eval_vib_and_pick_head(vib2, xr_ep, actions_g[half:], w_cut[half:], slice(half, n_eps))
            m1m, m2m = m1.mean(0, keepdim=True).double(), m2.mean(0, keepdim=True).double()
            x2c, x1c = m2.double() - m2m, m1.double() - m1m
            r21 = torch.linalg.solve(x2c.T @ x2c + 1e-4 * float(n_frames) * torch.eye(16, device=dev, dtype=torch.float64), x2c.T @ x1c)
            b21, r21_f = (m1m - m2m @ r21).float(), r21.float().contiguous()
            c_al_full = torch.cat([(m2 @ r21_f + b21).reshape(n_eps, t_p1, 16)[:half], m1.reshape(n_eps, t_p1, 16)[half:]], 0).contiguous()
            cf = c_al_full.reshape(n_frames, 16); c_mu_v = cf.mean(0, keepdim=True); cc = (cf - c_mu_v).double()
            ev_v, vec_v = torch.linalg.eigh(0.5 * (cc.T @ cc + (cc.T @ cc).T) / float(n_frames))
            keep_v = ev_v.clamp(min=0.0) > (0.03 * float(ev_v.max() + 1e-12))
            if int(keep_v.sum()) < 1:
                keep_v = torch.zeros_like(ev_v, dtype=torch.bool); keep_v[-min(2, 16) :] = True
            v_vib_act = vec_v[:, keep_v].float().contiguous()
            c_al_act = torch.matmul(cf - c_mu_v, v_vib_act).reshape(n_eps, t_p1, -1).contiguous()
            w_best, w_arm = torch.cat([wb2[:half], wb1[half:]], 0).contiguous(), torch.cat([wm2[:half], wm1[half:]], 0).contiguous()
            vib_pair = (vib1, vib2, r21_f, b21, q1, q2, c_mu_v.contiguous(), v_vib_act)
    elif conditioning_mode == "naive_full_state":
        with torch.no_grad():
            xq = torch.cat([xr_raw[s : s + chunk_f].float().reshape(-1, 2, 8, 2, 8, d_raw).mean((2, 4)).reshape(-1, 4 * d_raw) for s in range(0, n_frames, chunk_f)], 0)
            mu_q = xq.mean(0, keepdim=True)
            _, _, vh = torch.linalg.svd((xq - mu_q)[: min(4096, n_frames)], full_matrices=False)
            proj_q = vh[:24].T.contiguous()
            c_al_full = c_al_act = ((xq - mu_q) @ proj_q).reshape(n_eps, t_p1, 24).contiguous()
            w_best = w_arm = torch.full((n_eps, t_p1, 256), 1.0 / 256.0, device=dev)
            naive_pca_proj = (mu_q, proj_q); del xq
    else:
        raise ValueError(f"Unknown conditioning_mode '{conditioning_mode}'")

    with torch.no_grad():
        dc_al = torch.zeros_like(c_al_act); dc_al[:, 1:] = c_al_act[:, 1:] - c_al_act[:, :-1]
        c_tilde = torch.cat([c_al_act, dc_al], -1).contiguous()
        uv_a = torch.stack([(w_best * gu_f).sum(-1), (w_best * gv_f).sum(-1)], -1)
        arm_full_cond = torch.cat([c_al_full, uv_a], -1)
        kern_dil = build_2d_gaussian_kernel(3.0, 13).to(dev)
    t_s11 = time.perf_counter()

    # --- STAGE 1.2: Unified Eulerian + Post-Contact Object Discovery + Persistent Local Sites ---
    horizons = tuple(k for k in (1, 3, 12) if ep_len >= k + 4) or (1, 3)
    with torch.no_grad():
        sigma_p, wsp = torch.zeros((256, 256), device=dev, dtype=torch.float64), 0.0
        for e0 in range(0, n_eps, 16):
            e1 = min(n_eps, e0 + 16)
            dx = ((x_ring_ep[e0:e1, 1:].float() - x_ring_ep[e0:e1, :-1].float()) * torch.sqrt(w_cut[e0:e1].clamp(min=0.0)).unsqueeze(-1).unsqueeze(-1)).reshape(-1, 256, d_c).double()
            sigma_p.add_(torch.einsum("bpd,bqd->pq", dx, dx)); wsp += float(w_cut[e0:e1].sum())
        sigma_p = 0.5 * (sigma_p + sigma_p.T) / max(wsp * float(d_c), 1.0)
        epv, epu = torch.linalg.eigh(sigma_p + 0.05 * (float(torch.trace(sigma_p)) / 256.0) * torch.eye(256, device=dev, dtype=torch.float64))
        wp_mat = (epu @ torch.diag(1.0 / torch.sqrt(epv.clamp(min=1e-8))) @ epu.T).float().contiguous()

        solved = {k: _solve_factorized_horizon(c_tilde, summarize_actions_horizon(actions_g, k), x_ring_ep, window_cut_gate(w_cut, k), k, q_poly, gen) for k in horizons}
        arm_occ = ((w_arm >= 2.0 / 256.0) | (w_best >= 2.0 / 256.0)).clone() if conditioning_mode == "vib_split_half" else torch.zeros((n_eps, t_p1, 256), dtype=torch.bool, device=dev)
        if conditioning_mode == "vib_split_half":
            for km in [k for k in (1, 3) if k in solved]:
                tv, ek = solved[km]["tv"], torch.zeros((n_eps, solved[km]["tv"], 256), device=dev)
                for fold in solved[km]["folds"]:
                    sl, ne, phi, wa = fold["sl_ev"], fold["n_ev_ep"], fold["phi_ev"], fold["wa"].float()
                    for p0 in range(0, 256, 32):
                        p1 = min(256, p0 + 32); wp = wa[:, p0:p1].permute(1, 0, 2)
                        ek[sl, :, p0:p1] = torch.einsum("nr,prs,ns->np", phi, torch.bmm(wp, wp.transpose(1, 2)), phi).clamp(min=0.0).sqrt().reshape(ne, tv, p1 - p0)
                med_ek = torch.median(ek, -1, keepdim=True).values
                q95_ek = torch.quantile(ek, 0.95, dim=-1, keepdim=True)
                thr_ek = torch.maximum(1.5 * med_ek, 0.45 * q95_ek)
                bd = F.max_pool2d((ek > thr_ek).float().reshape(-1, 1, 16, 16), 3, 1, 1).reshape(n_eps, tv, 256) > 0.5
                arm_occ[:, :tv] |= bd; arm_occ[:, km : km + tv] |= bd
        g_dil = F.conv2d((arm_occ.float() if arm_occ.any() else w_best).reshape(-1, 1, 16, 16), kern_dil, padding=6).reshape(n_eps, t_p1, 256)
        g_dil = g_dil / (g_dil.max(-1, keepdim=True).values + 1e-8)
        m_na = {k: ((~arm_occ[:, : ep_len - k + 1]) & (~arm_occ[:, k : ep_len + 1])).float() for k in horizons}

        c_all, cn_all, c_obj, cn_obj, tp12_r, tp12_n = _compute_c_sem_and_lag12_sites(solved, x_ring_ep, wp_mat, m_na, g_dil, gen, 16, leverage_mode)
        v_all, _, info_all = _empirical_wiener_subspace(c_all, cn_all, c_wiener=c_wiener, max_rank=r_sem_cap)
        v_obj, _, info_obj = _empirical_wiener_subspace(c_obj, cn_obj, c_wiener=c_wiener, max_rank=r_sem_cap) if use_local_branch else (torch.zeros((d_c, 0), device=dev, dtype=torch.float64), torch.zeros((0,), device=dev, dtype=torch.float64), {"n_raw": 0, "max_snr": 0.0})

        # (1.2B) Domain-General Arm-Excluded Lag-12 Persistent Causal Local Sites + Compact Event-Merge (k_pc=2)
        site_masks, site_pcs, v_site_list, site_peaks_sel = torch.zeros((0, 256), device=dev), torch.zeros((0, d_c, 2), device=dev), [], []
        site_info: Dict[str, Any] = {"k_site_cand": 0, "k_site": 0, "k_site_merged": 0}
        if use_local_branch and 12 in solved and conditioning_mode == "vib_split_half":
            nmu, nsd = tp12_n.mean(0), tp12_n.std(0, unbiased=True)
            eff_p = F.relu(tp12_r - nmu); eff_rat = eff_p / (torch.median(eff_p) + 1e-8)
            z_p = (tp12_r - nmu) / (nsd + 0.25 * float(nsd.median()) + 1e-8)
            z_thr = max(10.5, 11.5 * math.sqrt(min(float(n_eps), 100.0) / 100.0))
            sg = (z_p * (eff_rat > 3.0).double()).reshape(16, 16).float()
            lmax = F.max_pool2d(sg.view(1, 1, 16, 16), 3, 1, 1).view(16, 16)
            pks = torch.where(((sg >= lmax - 1e-6) & (sg > z_thr)).reshape(-1))[0]
            pks = pks[torch.argsort(z_p[pks], descending=True)[:16]].tolist()
            if pks:
                wa_cat = torch.cat([f["wa"].float() for f in solved[12]["folds"]], 0)
                sm_c, sp_c = torch.zeros((len(pks), 256), device=dev), torch.zeros((len(pks), d_c, 2), device=dev)
                nbs = []
                for si, pp in enumerate(pks):
                    r0, c0 = pp // 16, pp % 16
                    nb = [rr * 16 + cc for rr in range(max(0, r0 - 1), min(16, r0 + 2)) for cc in range(max(0, c0 - 1), min(16, c0 + 2))]
                    nbs.append(nb)
                    wn = F.relu(z_p[nb].float()).clamp(min=0.1); sm_c[si, nb] = wn / wn.sum()
                    _, _, vh = torch.linalg.svd(torch.einsum("k,rkd->rd", sm_c[si, nb], wa_cat[:, nb]).double(), full_matrices=False)
                    sp_c[si] = vh[:2].T.float()
                sf_all = torch.cat([torch.einsum("bsd,sdk->bsk", torch.einsum("sp,bpd->bsd", sm_c, x_ring[s : s + chunk_f].float()), sp_c) for s in range(0, n_frames, chunk_f)], 0).reshape(n_eps, t_p1, len(pks), 2)
                wk12, loc_ok = window_cut_gate(w_cut, 12) > 0.7, []
                for si, pp in enumerate(pks):
                    su, sv = -1.0 + 2.0 * float(pp % 16) / 15.0, -1.0 + 2.0 * float(pp // 16) / 15.0
                    d_all = torch.hypot(uv_a[:, :, 0] - su, uv_a[:, :, 1] - sv) * 7.5
                    d_win = d_all.unfold(1, 13, 1).min(dim=-1).values
                    nb_occ = arm_occ[:, :, nbs[si]].any(dim=-1)
                    noarm_end = (~nb_occ[:, :-12]) & (~nb_occ[:, 12:])
                    ds12 = (sf_all[:, 12:, si] - sf_all[:, :-12, si]).pow(2).sum(-1)
                    nr, fr = (d_win < 5.0) & wk12, (d_win > 6.5) & wk12
                    nn_, fn_ = nr & noarm_end, fr & noarm_end
                    if int(nr.sum()) >= 30 and int(fr.sum()) >= 30 and int(nn_.sum()) >= 30 and int(fn_.sum()) >= 30:
                        if float(ds12[nr].mean() / (ds12[fr].mean() + 1e-8)) >= 4.0 and float(ds12[nn_].mean() / (ds12[fn_].mean() + 1e-8)) >= 1.80:
                            loc_ok.append(si)
                sel_sub, sel_szs = _gate_causal_candidates([sf_all[:, :, si, :] for si in loc_ok], arm_full_cond, actions_g, w_cut, gen, c_wiener, (6, 12), 0.015, 12, 0.14, leverage_mode, True, 2.2) if loc_ok else ([], [])
                sel_raw = [loc_ok[i] for i in sel_sub]
                # Compact Moving-Event Site Merge: merge adjacent correlated peaks (p_dist <= 4.5, corr > 0.65) keeping <= 9 sharp patches!
                m_masks, m_pcs, m_peaks, m_jmps, m_zs, n_merged = [], [], [], [], [], 0
                wk12_f = wk12.reshape(-1)
                for idx_r, si in enumerate(sel_raw):
                    pp = pks[si]
                    jmp = torch.linalg.norm(sf_all[:, 12:, si] - sf_all[:, :-12, si], dim=-1).reshape(-1)[wk12_f]
                    jmp_c = jmp - jmp.mean()
                    jmp_n = jmp_c / (torch.linalg.norm(jmp_c) + 1e-8)
                    merged_into = -1
                    if use_site_merge:
                        for j, pj in enumerate(m_peaks):
                            if float(p_dist[pp, pj]) <= 4.5 and float((jmp_n * m_jmps[j]).sum()) > 0.65:
                                merged_into = j; break
                    if merged_into >= 0:
                        comb = m_masks[merged_into] + 0.75 * sm_c[si]
                        t9 = comb.topk(min(9, int((comb > 1e-4).sum()))).indices
                        nm = torch.zeros_like(comb); nm[t9] = comb[t9]
                        nm = nm / (nm.sum() + 1e-8)
                        m_masks[merged_into] = nm
                        _, _, vh = torch.linalg.svd(torch.einsum("k,rkd->rd", nm[t9], wa_cat[:, t9]).double(), full_matrices=False)
                        m_pcs[merged_into] = vh[:2].T.float()
                        n_merged += 1
                    elif len(m_peaks) < 6:
                        m_masks.append(sm_c[si].clone()); m_pcs.append(sp_c[si].clone())
                        m_peaks.append(pp); m_jmps.append(jmp_n); m_zs.append(sel_szs[idx_r])
                if m_masks:
                    site_masks, site_pcs = torch.stack(m_masks, 0).contiguous(), torch.stack(m_pcs, 0).contiguous()
                    site_peaks_sel = list(m_peaks)
                    v_site_list = [site_pcs[i] for i in range(len(m_masks))]
                site_info = {"k_site_cand": len(pks), "k_site_loc": len(loc_ok), "k_site_raw": len(sel_raw), "k_site_merged": n_merged, "k_site": len(m_masks), "site_peaks_rc": [(p // 16, p % 16) for p in site_peaks_sel], "site_top_z": m_zs[:6]}

        # (1.2C) Post-Contact Arrival/Departure Harvest (Pass 1) + Iterative Residual Causal Pursuit (Pass 2)
        w_protos, w_sec, has_prim = torch.zeros((0, d_raw), device=dev), torch.zeros((0, d_raw), device=dev), False
        proto_info: Dict[str, Any] = {"k_protos": 0, "k_sec_protos": 0, "k_sec_p2": 0, "split_accepted": 0}
        if use_local_branch and conditioning_mode == "vib_split_half":
            sub_a = torch.linspace(0, n_frames - 1, min(1024, n_frames), dtype=torch.long, device=dev)
            tp_a = w_best.reshape(-1, 256).topk(2, dim=-1).indices[sub_a]
            p_prim = F.normalize(F.normalize(xr_raw[sub_a.unsqueeze(1), tp_a].float(), dim=-1).mean((0, 1)), dim=-1).unsqueeze(0)
            p_sec_raw, pts_h = torch.zeros((0, d_raw), device=dev), torch.zeros((0, d_raw), device=dev)
            kh_pc = 12 if ep_len >= 16 else max(3, ep_len // 4)
            tv_pc = ep_len - kh_pc + 1
            clean_f = torch.ones((n_eps, t_p1), dtype=torch.bool, device=dev)
            clean_f[:, 1:-1] = (w_cut[:, :-1] > 0.7) & (w_cut[:, 1:] > 0.7)
            clean_f[:, 0] = w_cut[:, 0] > 0.7
            clean_f[:, -1] = w_cut[:, -1] > 0.7
            wk_pc = clean_f[:, :tv_pc] & clean_f[:, kh_pc : kh_pc + tv_pc]
            d_arm_p = torch.hypot(uv_a[:, :, 0:1] - gu_f, uv_a[:, :, 1:2] - gv_f) * 7.5
            d_win = d_arm_p.masked_fill(~clean_f.unsqueeze(-1), 99.0).unfold(1, kh_pc + 1, 1).min(dim=-1).values
            visited = (d_win < 3.5) & (~arm_occ[:, :tv_pc]) & (~arm_occ[:, kh_pc : kh_pc + tv_pc]) & (d_arm_p[:, :tv_pc] > 2.8) & (d_arm_p[:, kh_pc : kh_pc + tv_pc] > 2.8) & wk_pc.unsqueeze(-1)
            unvis = (d_win > 6.5) & (~arm_occ[:, :tv_pc]) & (~arm_occ[:, kh_pc : kh_pc + tv_pc]) & wk_pc.unsqueeze(-1)
            xn_ep = F.normalize(xr_ep.float(), dim=-1)
            enorm = torch.linalg.norm(xr_ep.float(), dim=-1)
            # Pass 1 Branch A (24 slots): Angular post-contact innovation
            dcos = 1.0 - (xn_ep[:, kh_pc : kh_pc + tv_pc] * xn_ep[:, :tv_pc]).sum(-1)
            bg_base = torch.where(unvis, dcos, torch.nan).nanmedian(dim=1, keepdim=True).values.nan_to_num(0.3)
            excess_ang = F.relu(dcos - bg_base - 0.25).clamp(max=0.65) * visited.float()
            ef_a = excess_ang.reshape(-1)
            n_ev_a = int((ef_a > 0.08).sum())
            p_parts = []
            if n_ev_a >= 32:
                arr_a = enorm[:, kh_pc : kh_pc + tv_pc] > enorm[:, :tv_pc]
                top_a = ef_a.topk(min(4000, n_ev_a)).indices
                e_a, rem_a = top_a // (tv_pc * 256), top_a % (tv_pc * 256)
                t_a, p_a = rem_a // 256, rem_a % 256
                pts_h = xn_ep[e_a, torch.where(arr_a[e_a, t_a, p_a], t_a + kh_pc, t_a), p_a]
                p_parts.append(_spherical_kmeans(pts_h, ef_a[top_a], 24, seed + 99))

            # Pass 1 Branch B (12 slots): Arm-appearance-residualized energy innovation
            ac_f = arm_full_cond.reshape(n_frames, -1)
            ac_n = (ac_f - ac_f.mean(0, keepdim=True)) / torch.sqrt(ac_f.var(0, unbiased=False, keepdim=True) + 1e-4)
            om_a = torch.randn((ac_n.shape[1], 48), generator=gen, device=dev) * (1.2 / math.sqrt(ac_n.shape[1]))
            ph_a = torch.rand((48,), generator=gen, device=dev) * (2.0 * math.pi)
            phi_a = torch.cat([torch.ones((n_frames, 1), device=dev), ac_n, torch.cos(ac_n @ om_a + ph_a) * math.sqrt(2.0 / 48.0)], -1)
            nf_a = phi_a.shape[1]
            sub_fit = torch.linspace(0, n_frames - 1, min(4096, n_frames), dtype=torch.long, device=dev)
            phi_s = phi_a[sub_fit]
            g_a = (phi_s.T @ phi_s).double() + 0.01 * float(len(sub_fit)) * torch.eye(nf_a, device=dev, dtype=torch.float64)
            g_a[0, 0] -= 0.01 * float(len(sub_fit)) - 1e-4
            rhs_a = (phi_s.T @ xr_raw[sub_fit].float().reshape(len(sub_fit), -1)).double()
            w_arm_app = torch.linalg.solve(g_a, rhs_a).float()
            d_res = torch.empty((n_eps, tv_pc, 256), device=dev, dtype=torch.float32)
            en_res = torch.empty((n_eps, t_p1, 256), device=dev, dtype=torch.float32)
            for e0 in range(0, n_eps, ep_chunk_r):
                e1 = min(n_eps, e0 + ep_chunk_r); ne_b = e1 - e0
                pa_b = phi_a.reshape(n_eps, t_p1, nf_a)[e0:e1].reshape(ne_b * t_p1, nf_a)
                res_b = (xr_ep[e0:e1].float().reshape(ne_b * t_p1, -1) - pa_b @ w_arm_app).reshape(ne_b, t_p1, 256, d_raw)
                d_res[e0:e1] = torch.linalg.norm(res_b[:, kh_pc : kh_pc + tv_pc] - res_b[:, :tv_pc], dim=-1)
                en_res[e0:e1] = torch.linalg.norm(res_b, dim=-1)
            del w_arm_app, rhs_a
            bg_r = torch.where(unvis, d_res, torch.nan).nanmedian(dim=1, keepdim=True).values.nan_to_num(5.0)
            bg_s = torch.where(unvis, (d_res - bg_r).abs(), torch.nan).nanmedian(dim=1, keepdim=True).values.nan_to_num(2.0).clamp(min=1.0)
            ef_r = (F.relu((d_res - bg_r) / bg_s - 2.5).clamp(max=5.0) * visited.float()).reshape(-1)
            n_ev_r = int((ef_r > 0.1).sum())
            if n_ev_r >= 32:
                arr_r = en_res[:, kh_pc : kh_pc + tv_pc] > en_res[:, :tv_pc]
                top_r = ef_r.topk(min(4000, n_ev_r)).indices
                e_r, rem_r = top_r // (tv_pc * 256), top_r % (tv_pc * 256)
                t_r, p_r = rem_r // 256, rem_r % 256
                pts_r = xn_ep[e_r, torch.where(arr_r[e_r, t_r, p_r], t_r + kh_pc, t_r), p_r]
                p_parts.append(_spherical_kmeans(pts_r, ef_r[top_r], 12, seed + 173))
                if pts_h.shape[0] == 0:
                    pts_h = pts_r
            if p_parts:
                p_sec_raw = torch.cat(p_parts, 0)

            p_sh, inv_s, inv_sh = _hard_negative_sharpen(xr_ep, torch.cat([p_prim, p_sec_raw], 0), p_dist, n_iters=3)
            def _proto_uv(ws: torch.Tensor) -> torch.Tensor:
                return torch.cat([
                    torch.stack([(F.softmax((F.normalize(xr_raw[s : s + chunk_f].float(), dim=-1) @ ws.T) * 22.0, 1) * gu_1).sum(1),
                                 (F.softmax((F.normalize(xr_raw[s : s + chunk_f].float(), dim=-1) @ ws.T) * 22.0, 1) * gv_1).sum(1)], -1)
                    for s in range(0, n_frames, chunk_f)
                ], 0).reshape(n_eps, t_p1, ws.shape[0], 2)

            fc_all = _proto_uv(p_sh)
            sel_prim, zs_prim = _gate_causal_candidates([fc_all[:, :, 0, :]], c_al_act, actions_g, w_cut, gen, c_wiener, (3, 6), 0.015, 1, 0.25, leverage_mode, False, 2.2)
            wk3 = (clean_f[:, :-3] & clean_f[:, 3:]).float() if ep_len >= 4 else w_cut[:, : max(1, ep_len - 2)]
            wk12_p = (clean_f[:, :-12] & clean_f[:, 12:]).float() if ep_len >= 16 else None
            sec_ws, sec_feats, n_splits = [], [], 0
            for k in range(1, p_sh.shape[0]):
                fk = fc_all[:, :, k, :]
                fn = (fk - fk.mean((0, 1), keepdim=True)) / torch.sqrt(fk.var((0, 1), unbiased=False, keepdim=True) + 1e-6)
                _, rem18 = _residualize_arm_rff(fn, arm_full_cond, gen)
                cloc, pc12 = _contact_locality_ratio(fk, uv_a, wk3, wk12_p) if ep_len >= 4 else (-1.0, -1.0)
                if rem18 < 0.45 or cloc < 2.5 or pc12 < 1.35:
                    continue
                sp = _balanced_fisher_split(xr_ep, p_sh[k], pts_h, p_dist, inv_s, inv_sh)
                if sp is not None:
                    f_sp = _proto_uv(sp)
                    (cl_a, pc_a), (cl_b, pc_b) = _contact_locality_ratio(f_sp[:, :, 0, :], uv_a, wk3, wk12_p), _contact_locality_ratio(f_sp[:, :, 1, :], uv_a, wk3, wk12_p)
                    if min(cl_a, cl_b) > max(3.0, cloc) and min(pc_a, pc_b) >= 1.35:
                        sec_ws.extend([sp[0], sp[1]]); sec_feats.extend([f_sp[:, :, 0, :], f_sp[:, :, 1, :]]); n_splits += 1; continue
                sec_ws.append(p_sh[k]); sec_feats.append(fk)
            sel_sec, zs_sec = _gate_causal_candidates(sec_feats, arm_full_cond, actions_g, w_cut, gen, c_wiener, (3, 6), 0.015, 6, 0.25, leverage_mode, True, 2.3) if sec_feats else ([], [])
            sec_sel_ws = [sec_ws[i] for i in sel_sec]
            sec_sel_fs = [sec_feats[i] for i in sel_sec]

            # Pass 2 — Iterative Residual Causal Pursuit (zero spatial halo masking; reveals minor objects masked by giant mechanisms!)
            n_sec_p2 = 0
            if use_pass2_pursuit and (len(sec_sel_ws) > 0 or site_masks.shape[0] > 0) and ep_len >= 16:
                f1_parts = [arm_full_cond]
                if site_masks.shape[0] > 0:
                    sf_p1 = torch.cat([torch.einsum("bsd,sdk->bsk", torch.einsum("sp,bpd->bsd", site_masks, x_ring[s : s + chunk_f].float()), site_pcs) for s in range(0, n_frames, chunk_f)], 0).reshape(n_eps, t_p1, -1)
                    f1_parts.append(sf_p1)
                if sec_sel_fs:
                    f1_parts.append(torch.cat(sec_sel_fs, -1))
                f1_ep = torch.cat(f1_parts, -1)
                f1_flat = f1_ep.reshape(n_frames, -1)
                f1_n = ((f1_flat - f1_flat.mean(0, keepdim=True)) / torch.sqrt(f1_flat.var(0, unbiased=False, keepdim=True) + 1e-4)).clamp(-6.0, 6.0)
                om_f1 = torch.randn((f1_n.shape[1], 64), generator=gen, device=dev) * (1.1 / math.sqrt(max(f1_n.shape[1], 1)))
                ph_f1 = torch.rand((64,), generator=gen, device=dev) * (2.0 * math.pi)
                phi_f1 = torch.cat([torch.ones((n_frames, 1), device=dev), f1_n, torch.cos(f1_n @ om_f1 + ph_f1) * math.sqrt(2.0 / 64.0)], -1).reshape(n_eps, t_p1, -1)
                nf1 = phi_f1.shape[-1]
                # Cross-fitted split-half RFF Ridge W_res^(1): phi(F^(1)_t) -> X_ring_raw (strictly out-of-fold, crisp lam=0.004*N!)
                d_res2 = torch.empty((n_eps, tv_pc, 256), device=dev, dtype=torch.float32)
                en_res2 = torch.empty((n_eps, t_p1, 256), device=dev, dtype=torch.float32)
                for sl_tr, sl_ev in [(slice(0, half), slice(half, n_eps)), (slice(half, n_eps), slice(0, half))]:
                    p_tr = phi_f1[sl_tr].reshape(-1, nf1)
                    x_tr = xr_ep[sl_tr].reshape(-1, 256 * d_raw)
                    s_tr = torch.linspace(0, p_tr.shape[0] - 1, min(4096, p_tr.shape[0]), dtype=torch.long, device=dev)
                    ps_tr = p_tr[s_tr]
                    g_1 = (ps_tr.T @ ps_tr).double() + 0.004 * float(len(s_tr)) * torch.eye(nf1, device=dev, dtype=torch.float64)
                    g_1[0, 0] -= 0.004 * float(len(s_tr)) - 1e-4
                    w_f = torch.linalg.solve(g_1, (ps_tr.T @ x_tr[s_tr].float()).double()).float()
                    ne_ev = xr_ep[sl_ev].shape[0]
                    for e0 in range(0, ne_ev, ep_chunk_r):
                        e1 = min(ne_ev, e0 + ep_chunk_r); nb = e1 - e0
                        pa_b = phi_f1[sl_ev][e0:e1].reshape(nb * t_p1, nf1)
                        res_b = (xr_ep[sl_ev][e0:e1].float().reshape(nb * t_p1, -1) - pa_b @ w_f).reshape(nb, t_p1, 256, d_raw)
                        i0 = (sl_ev.start or 0) + e0
                        d_res2[i0 : i0 + nb] = torch.linalg.norm(res_b[:, kh_pc : kh_pc + tv_pc] - res_b[:, :tv_pc], dim=-1)
                        en_res2[i0 : i0 + nb] = torch.linalg.norm(res_b, dim=-1)
                    del w_f
                bg_r2 = torch.where(unvis, d_res2, torch.nan).nanmedian(dim=1, keepdim=True).values.nan_to_num(5.0)
                bg_s2 = torch.where(unvis, (d_res2 - bg_r2).abs(), torch.nan).nanmedian(dim=1, keepdim=True).values.nan_to_num(2.0).clamp(min=1.0)
                z_res2 = F.relu((d_res2 - bg_r2) / bg_s2 - 2.5).clamp(max=5.0)
                ef_r2 = (z_res2 * visited.float()).reshape(-1)
                n_ev_r2 = int((ef_r2 > 0.1).sum())
                if n_ev_r2 >= 32:
                    arr_r2 = en_res2[:, kh_pc : kh_pc + tv_pc] > en_res2[:, :tv_pc]
                    top_r2 = ef_r2.topk(min(4000, n_ev_r2)).indices
                    e_r2, rem_r2 = top_r2 // (tv_pc * 256), top_r2 % (tv_pc * 256)
                    t_r2, p_r2 = rem_r2 // 256, rem_r2 % 256
                    pts_r2 = xn_ep[e_r2, torch.where(arr_r2[e_r2, t_r2, p_r2], t_r2 + kh_pc, t_r2), p_r2]
                    p_cand2 = _spherical_kmeans(pts_r2, ef_r2[top_r2], 16, seed + 257)
                    p_sh2, _, _ = _hard_negative_sharpen(xr_ep, p_cand2, p_dist, n_iters=3)
                    fc2 = _proto_uv(p_sh2)
                    p2_ws, p2_fs = [], []
                    for k in range(p_sh2.shape[0]):
                        fk = fc2[:, :, k, :]
                        fn = (fk - fk.mean((0, 1), keepdim=True)) / torch.sqrt(fk.var((0, 1), unbiased=False, keepdim=True) + 1e-6)
                        _, rem_f1 = _residualize_arm_rff(fn, f1_ep, gen)
                        cloc, pc12 = _contact_locality_ratio(fk, uv_a, wk3, wk12_p)
                        if rem_f1 < 0.45 or cloc < 2.8 or pc12 < 1.40:
                            continue
                        sp = _balanced_fisher_split(xr_ep, p_sh2[k], pts_r2, p_dist, inv_s, inv_sh)
                        if sp is not None:
                            f_sp = _proto_uv(sp)
                            (cl_a, pc_a), (cl_b, pc_b) = _contact_locality_ratio(f_sp[:, :, 0, :], uv_a, wk3, wk12_p), _contact_locality_ratio(f_sp[:, :, 1, :], uv_a, wk3, wk12_p)
                            if min(cl_a, cl_b) > max(3.0, cloc) and min(pc_a, pc_b) >= 1.40:
                                p2_ws.extend([sp[0], sp[1]]); p2_fs.extend([f_sp[:, :, 0, :], f_sp[:, :, 1, :]]); n_splits += 1; continue
                        p2_ws.append(p_sh2[k]); p2_fs.append(fk)
                    sel_p2, zs_p2 = _gate_causal_candidates(p2_fs, f1_ep, actions_g, w_cut, gen, c_wiener, (3, 6), 0.015, 3, 0.25, leverage_mode, True, 2.3) if p2_fs else ([], [])
                    for idx2, ii in enumerate(sel_p2):
                        sec_sel_ws.append(p2_ws[ii]); sec_sel_fs.append(p2_fs[ii]); zs_sec.append(zs_p2[idx2])
                    n_sec_p2 = len(sel_p2)
                del d_res2, en_res2

            has_prim = bool(sel_prim)
            if sec_sel_ws:
                w_sec = torch.stack(sec_sel_ws, 0).contiguous()
            final_ws = ([p_sh[0]] if has_prim else []) + sec_sel_ws
            if final_ws:
                w_protos = torch.stack(final_ws, 0).contiguous()
            proto_info = {"k_protos": int(w_protos.shape[0]), "has_prim": has_prim, "k_sec_protos": len(sec_sel_ws), "k_sec_p2": n_sec_p2, "split_accepted": n_splits, "proto_top_z": (zs_prim + zs_sec)[:6]}

        v_p_w = [w_d_inv @ w_protos.T] if w_protos.shape[0] > 0 else []
        v_vib_w = [w_d_inv @ vib_pair[0].att_w.weight.detach().T, w_d_inv @ vib_pair[0].v_proj.weight.detach().T,
                   w_d_inv @ vib_pair[1].att_w.weight.detach().T, w_d_inv @ vib_pair[1].v_proj.weight.detach().T] if vib_pair is not None else []
        v_sem_full = _qr_union([v_all, v_obj] + v_p_w + v_site_list + v_vib_w, d=d_c, max_rank=max(r_sem_cap, 112), device=dev).float().contiguous()
        if v_sem_full.shape[1] < 4:
            _, ev_fb = torch.linalg.eigh(0.5 * (c_all + c_all.T))
            v_sem_full = torch.flip(ev_fb, [1])[:, : min(8, d_c)].float().contiguous()
        r_sem = int(v_sem_full.shape[1])
        v_sem_arm8 = v_sem_full[:, : min(8, r_sem)].contiguous() if conditioning_mode == "vib_split_half" else torch.zeros((d_c, 0), device=dev)
        p_perp_full = (torch.eye(d_c, device=dev) - v_sem_full @ v_sem_full.T).contiguous()
        del solved, m_na
    t_s12 = time.perf_counter()

    # --- STAGE 1.3: Unsupervised Embodiment vs. Object Partition -> Theorem-1 ZCA -> Round-1 & Round-2 Causal Closure Wiener ---
    with torch.no_grad():
        fg_s1 = arm_occ.clone()
        # Protect top-4 agent patches + top-4 per prototype + top-4 per site in fg_core (v3 multi-object preservation!)
        fg_core = torch.zeros((n_eps, t_p1, 256), dtype=torch.bool, device=dev)
        if conditioning_mode == "vib_split_half":
            t4_a = w_best.topk(4, dim=-1).indices
            fg_core.scatter_(2, t4_a, True)
        if w_protos.shape[0] > 0:
            pm_l = []
            for s in range(0, n_frames, chunk_f):
                t4 = (F.normalize(xr_raw[s : s + chunk_f].float(), dim=-1) @ w_protos.T).topk(4, dim=1).indices
                pm = torch.zeros((t4.shape[0], 256), dtype=torch.bool, device=dev)
                pm.scatter_(1, t4.reshape(t4.shape[0], -1), True); pm_l.append(pm)
            p_mask = torch.cat(pm_l, 0).reshape(n_eps, t_p1, 256)
            fg_s1 |= p_mask
            fg_core |= p_mask
        if site_masks.shape[0] > 0:
            s_mask = (site_masks.sum(0) > 0.01).view(1, 1, 256)
            fg_s1 |= s_mask
            fg_core |= s_mask
        sal_f = torch.cat([torch.matmul(x_ring[s : s + chunk_f].float(), v_sem_full).pow(2).sum(-1) for s in range(0, n_frames, chunk_f)], 0)
        low_50 = (sal_f <= torch.median(sal_f, -1, keepdim=True).values).reshape(n_eps, t_p1, 256)
        if not fg_s1.any():
            bg_mask_50 = low_50.contiguous()
        else:
            bg_dil = ~(F.max_pool2d(fg_s1.float().reshape(-1, 1, 16, 16), 3, 1, 1).reshape(n_eps, t_p1, 256) > 0.5)
            need_more = bg_dil.float().mean(-1) < 0.50
            bg_fallback = ((~fg_s1) | low_50) & (~fg_core)
            bg_mask_50 = torch.where(need_more.unsqueeze(-1), bg_dil | bg_fallback, bg_dil).contiguous()

        d_q = 4 * d_c
        q_sum, q_cov = torch.zeros((d_q,), device=dev, dtype=torch.float64), torch.zeros((d_q, d_q), device=dev, dtype=torch.float64)
        for s in range(0, n_frames, chunk_f):
            xr = x_ring[s : s + chunk_f].float()
            xq = (xr - torch.matmul(torch.matmul(xr, v_sem_full), v_sem_full.T)).reshape(xr.shape[0], 2, 8, 2, 8, d_c).mean((2, 4)).reshape(xr.shape[0], d_q).double()
            q_sum.add_(xq.sum(0)); q_cov.add_(xq.T @ xq)
        qm = q_sum / float(n_frames)
        q_cov = 0.5 * ((q_cov / float(n_frames) - torch.outer(qm, qm)) + (q_cov / float(n_frames) - torch.outer(qm, qm)).T)
        ev_bg, vec_bg = torch.linalg.eigh(q_cov)
        u_bg16 = torch.flip(vec_bg, [1])[:, : min(16, int((ev_bg > 1e-6 * float(ev_bg.max() + 1e-12)).sum()) or 1)].float().contiguous()

        sec_use_fg = None
        if w_sec.shape[0] > 0:
            fg_l = []
            for s in range(0, n_frames, chunk_f):
                sm_b = torch.matmul(F.normalize(xr_raw[s : s + chunk_f].float(), dim=-1), w_sec.T)
                fg_l.append(torch.sigmoid((sm_b.topk(2, dim=1).values.mean(1) - 0.22) * 14.0))
            fg_all = torch.cat(fg_l, 0)
            # Only emit presence indicator when object genuinely toggles bimodal presence/state (NOT rare arm occlusion on always-visible objects!)
            fg_mu = fg_all.mean(0)
            sec_use_fg = ((fg_all.std(0, unbiased=False) > 0.22) & (fg_mu > 0.12) & (fg_mu < 0.85)).contiguous()

        cache = Stage1ViTCache(
            y_ctrl=torch.empty(0), y_nc=torch.empty(0), alpha=torch.empty(0), step_surprise_w=torch.empty(0), w_cut=w_cut,
            mu_p=mu_p, w_d=w_d, w_d_inv=w_d_inv, v_sem_full=v_sem_full, p_perp_full=p_perp_full, bg_mask_50=bg_mask_50,
            vib_pair=vib_pair, naive_pca_proj=naive_pca_proj, w_protos=w_protos, site_masks=site_masks, site_pcs=site_pcs,
            u_bg16=u_bg16, h_mu=torch.empty(0), h_std=torch.empty(0), w_wh_h=torch.empty(0), u_ctrl_h=torch.empty(0),
            ctrl_std=torch.empty(0), d_c_eff=d_c, r_sem=r_sem, d_eff_h=0, r_active=0, k_nc=0, stage1_sec=0.0,
            has_prim=has_prim, w_sec=w_sec, v_sem_arm8=v_sem_arm8, sec_use_fg=sec_use_fg,
        )
        c_al_f, wb_f = c_al_act.reshape(n_frames, -1), w_best.reshape(n_frames, 256)
        he_l, ho_l, bg_l = zip(*[cache._build_h_emb_obj_bg(tok_flat[s : s + chunk_f], c_al=c_al_f[s : s + chunk_f], w_best=wb_f[s : s + chunk_f]) for s in range(0, n_frames, chunk_f)])
        he_flat, bg_flat = torch.cat(he_l, 0), torch.cat(bg_l, 0)
        ho_flat = torch.cat(ho_l, 0) if ho_l[0] is not None else None
        del xr_raw, xr_ep, x_ring, x_ring_ep

        def _zca_and_wiener(hp_in: torch.Tensor, c_init: torch.Tensor, min_keep: int = 2, max_m: int = 48, unwhitened_guard: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
            hm = hp_in.mean(0, keepdim=True)
            hs = torch.sqrt(hp_in.var(0, unbiased=False, keepdim=True) + 1e-4)
            hn = ((hp_in - hm) / hs).double()
            eh, vh = torch.linalg.eigh(0.5 * ((hn.T @ hn) + (hn.T @ hn).T) / float(max(1, n_frames - 1)))
            eh = eh.clamp(min=0.0); ah = eh > (0.002 * float(eh.max() + 1e-12))
            if int(ah.sum()) < min(min_keep, eh.shape[0]):
                ah = torch.zeros_like(eh, dtype=torch.bool); ah[-min(max(min_keep, 4), eh.shape[0]) :] = True
            deff = int(ah.sum().item())
            wwh = (vh[:, ah] / torch.sqrt(eh[ah] + 1e-12).unsqueeze(0)).float().contiguous()
            hw_ep = torch.matmul(hn.float(), wwh).reshape(n_eps, t_p1, deff).contiguous()
            guard_diag = {"max_fdyn": 0.0, "max_r2_act_oof": 0.0, "n_wiener_raw": 0, "n_guard_kept": 0}

            def _round(c_cond: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
                vecs_h, max_snr_r = [], 0.0
                p2, p1 = [torch.randperm(n_eps - half, generator=gen, device=dev) for _ in range(16)], [torch.randperm(half, generator=gen, device=dev) for _ in range(16)]
                for kh in horizons:
                    ak, wk = summarize_actions_horizon(actions_g, kh), window_cut_gate(w_cut, kh); tv = ak.shape[1]
                    dh_raw = hw_ep[:, kh : kh + tv] - hw_ep[:, :tv]
                    if unwhitened_guard:
                        s_ih = torch.eye(deff, device=dev, dtype=torch.float64)
                        dh = dh_raw.float()
                        d_hat_all = torch.empty((n_eps, tv, deff), device=dev, dtype=torch.float64)
                    else:
                        df = (dh_raw * torch.sqrt(wk).unsqueeze(-1)).reshape(-1, deff).double()
                        ed, vd = torch.linalg.eigh(0.5 * (df.T @ df + (df.T @ df).T) / max(float(wk.sum()), 1.0))
                        s_ih = (vd @ torch.diag(1.0 / torch.sqrt(ed.clamp(min=0.0) + 0.10 * float(ed.clamp(min=0.0).mean() + 1e-8))) @ vd.T).double()
                        dh = torch.matmul(dh_raw.double(), s_ih).float()
                        d_hat_all = None
                    ck_r, ck_n, wd = torch.zeros((deff, deff), device=dev, dtype=torch.float64), torch.zeros((16, deff, deff), device=dev, dtype=torch.float64), 0.0
                    for fi, (sl_tr, sl_ev) in enumerate([(slice(0, half), slice(half, n_eps)), (slice(half, n_eps), slice(0, half))]):
                        ne = dh[sl_ev].shape[0]
                        p0t, pht, p0e, phe, fce, aec = _build_psi_and_phi(c_cond[sl_tr, :tv].reshape(-1, c_cond.shape[-1]), c_cond[sl_ev, :tv].reshape(-1, c_cond.shape[-1]), ak[sl_tr].reshape(-1, ak.shape[-1]), ak[sl_ev].reshape(-1, ak.shape[-1]), wk[sl_tr].reshape(-1), gen)
                        p0, pa = p0t.shape[1], pht.shape[1]
                        zt, sw = torch.cat([p0t, pht], -1).double(), torch.sqrt(wk[sl_tr].reshape(-1).double().clamp(min=0.0)).unsqueeze(-1)
                        grm = (zt * sw).T @ (zt * sw)
                        rg = torch.full((p0 + pa,), 0.02 * max(float(torch.diag(grm).mean()), 1.0), device=dev, dtype=torch.float64); rg[0] = 1e-6
                        w_sol = torch.linalg.solve(grm + torch.diag(rg), (zt * sw).T @ (dh[sl_tr].reshape(-1, deff).double() * sw))
                        yr = dh[sl_ev].reshape(-1, deff).double() - p0e.double() @ w_sol[:p0]
                        d_hat, we = phe.double() @ w_sol[p0:], wk[sl_ev].reshape(-1).double()
                        if d_hat_all is not None:
                            d_hat_all[sl_ev] = d_hat.reshape(ne, tv, deff)
                        if leverage_mode == "raw_cubic":
                            eo = yr.pow(2).mean(-1); lev = torch.clamp(eo / (eo.mean() + 1e-8), 0.5, 25.0) * we
                        else:
                            lev = torch.clamp(0.5 + 1.5 * (d_hat.pow(2) / (d_hat.pow(2).mean(0, keepdim=True) + 1e-6)).mean(-1), 0.5, 6.0) * we
                        yw = yr * lev.unsqueeze(-1)
                        ck_r.add_(0.5 * (d_hat.T @ yw + yw.T @ d_hat)); wd += float(we.sum())
                        ae_ep = aec.reshape(ne, tv, -1)
                        for r_i, ep_p in enumerate(p2 if fi == 0 else p1):
                            ap = ae_ep[ep_p].reshape(-1, ae_ep.shape[-1])
                            dp = torch.cat([ap, (fce.unsqueeze(2) * ap.unsqueeze(1)).reshape(ap.shape[0], -1)], -1).double() @ w_sol[p0:]
                            ck_n[r_i].add_(0.5 * (dp.T @ yw + yw.T @ dp))
                    vk, _, inf = _empirical_wiener_subspace(ck_r / max(wd, 1.0), ck_n / max(wd, 1.0), c_wiener=c_wiener, max_rank=max_m)
                    max_snr_r = max(max_snr_r, inf["max_snr"])
                    if vk.shape[1] > 0:
                        if unwhitened_guard and d_hat_all is not None:
                            # v3.1 Unwhitened 2-Condition Guard: exclude from y_nc ONLY if f_dyn > 0.05 AND R^2_act_oof > 0.10 AND z > c_wiener
                            m_c = vk.shape[1]
                            hw_v = (hw_ep.double() @ vk).reshape(-1, m_c)
                            var_hw = hw_v.var(0, unbiased=False)
                            wk_n = (wk.double() / (wk.double().sum() + 1e-8)).reshape(-1, 1)
                            dh_v = (dh_raw.double() @ vk).reshape(-1, m_c)
                            dh_mu = (dh_v * wk_n).sum(0, keepdim=True)
                            var_dh = ((dh_v - dh_mu).pow(2) * wk_n).sum(0)
                            err_v = ((dh_raw.double() - d_hat_all) @ vk).reshape(-1, m_c)
                            err_mu = (err_v * wk_n).sum(0, keepdim=True)
                            var_err = ((err_v - err_mu).pow(2) * wk_n).sum(0)
                            f_dyn = var_dh / (var_hw + 1e-8)
                            r2_oof = torch.clamp(1.0 - var_err / (var_dh + 1e-8), min=0.0)
                            keep_g = (f_dyn > 0.05) & (r2_oof > 0.10)
                            guard_diag["max_fdyn"] = max(guard_diag["max_fdyn"], round(float(f_dyn.max()), 4))
                            guard_diag["max_r2_act_oof"] = max(guard_diag["max_r2_act_oof"], round(float(r2_oof.max()), 4))
                            guard_diag["n_wiener_raw"] += int(m_c)
                            guard_diag["n_guard_kept"] += int(keep_g.sum())
                            if int(keep_g.sum()) > 0:
                                vecs_h.append(vk[:, keep_g])
                        else:
                            vecs_h.append(s_ih @ vk)
                u_out = _qr_union(vecs_h, d=deff, max_rank=max_m, device=dev)
                return u_out, {"n_raw": int(u_out.shape[1]), "max_snr": round(max_snr_r, 3)}

            ur1, ir1 = _round(c_init)
            if ur1.shape[1] > 0:
                y1 = torch.matmul(hw_ep, ur1[:, : min(16, ur1.shape[1])].float())
                dy1 = torch.zeros_like(y1); dy1[:, 1:] = y1[:, 1:] - y1[:, :-1]
                ur2, ir2 = _round(torch.cat([c_init, y1, dy1], -1))
            else:
                ur2, ir2 = torch.zeros((deff, 0), device=dev, dtype=torch.float64), {"n_raw": 0, "max_snr": 0.0}
            u_all = _qr_union([ur1, ur2], d=deff, max_rank=max_m, device=dev)
            if u_all.shape[1] < min_keep:
                u_all = torch.eye(deff, device=dev, dtype=torch.float64)[:, : min(max(min_keep, 2), deff)] if min_keep > 0 else u_all
            r_k = int(u_all.shape[1])
            if r_k == 0:
                return torch.zeros((n_eps, t_p1, 0), device=dev), torch.zeros((0,), device=dev), torch.ones((n_eps, ep_len), device=dev), hm, hs, wwh, u_all.float(), torch.zeros((0,), device=dev), {"d_eff": deff, "r1": ir1, "r2": ir2, "nc_ep": hw_ep, "guard": guard_diag}
            uc = u_all.float().contiguous()
            pc = torch.matmul(hw_ep, uc)
            csd = torch.sqrt(pc.reshape(-1, r_k).var(0, unbiased=False) + 1e-6)
            yk = (pc / csd.view(1, 1, -1)).contiguous()
            dy_c, wn = (yk[:, 1:] - yk[:, :-1]).double().reshape(-1, r_k), w_cut.double().reshape(-1, 1)
            wn = wn / (wn.sum() + 1e-8)
            kap = torch.clamp((dy_c.pow(4) * wn).sum(0) / ((dy_c.pow(2) * wn).sum(0) + 1e-8).pow(2), 1.0, 24.0)
            alp = torch.pow(kap, 0.38).float()
            alp = (alp / (alp.mean() + 1e-8)).clamp(0.68, 1.72)
            alp = (alp / (alp.mean() + 1e-8)).contiguous()
            e_s = ((yk[:, 1:] - yk[:, :-1]).pow(2) * alp.view(1, 1, -1)).mean(-1) * w_cut
            sw = torch.clamp(0.78 + 0.36 * (e_s / (e_s.mean() + 1e-6)), 0.78, 3.00)
            sw = (sw / (sw.mean() + 1e-6)).contiguous()
            nc_ep = None
            if deff > r_k:
                pnc = torch.eye(deff, device=dev, dtype=torch.float64) - u_all @ u_all.T
                _, evnc = torch.linalg.eigh(0.5 * (pnc + pnc.T))
                nc_ep = torch.matmul(hw_ep, evnc[:, -(deff - r_k) :].float())
            return yk, alp, sw, hm, hs, wwh, uc, csd, {"d_eff": deff, "r1": ir1, "r2": ir2, "kap": kap, "nc_ep": nc_ep, "guard": guard_diag}

        # (1.3A) Embodiment ZCA + Causal Closure Wiener -> y_emb
        y_emb, alpha_emb, sw_emb, h_mu, h_std, w_wh_h, u_ctrl_h, ctrl_std, inf_e = _zca_and_wiener(he_flat, c_tilde, min_keep=2, max_m=min(32, max_modes))
        r_emb = int(y_emb.shape[-1])
        nc_parts: List[torch.Tensor] = []
        if inf_e["nc_ep"] is not None:
            nc_parts.append(inf_e["nc_ep"])

        # (1.3C) Background Control-Variate Causal Rejection (v3.1 unwhitened 2-condition guard prevents k_nc=0 collapse!)
        _, _, _, _, _, _, _, _, inf_bg = _zca_and_wiener(bg_flat, c_tilde, min_keep=0, max_m=16, unwhitened_guard=use_knc_guard)
        if inf_bg.get("nc_ep") is not None:
            nc_parts.append(inf_bg["nc_ep"])

        # (1.3B) Object Partition: residualize ONLY stationary site features against arm shadow (ZERO collider bias on mobile prototypes!)
        y_obj = torch.zeros((n_eps, t_p1, 0), device=dev)
        alpha_obj = torch.zeros((0,), device=dev)
        sw_obj = torch.ones((n_eps, ep_len), device=dev)
        h_obj_mu = h_obj_std = w_wh_obj = u_ctrl_obj = obj_std = None
        inf_o: Dict[str, Any] = {"d_eff": 0, "r1": {"n_raw": 0, "max_snr": 0.0}, "r2": {"n_raw": 0, "max_snr": 0.0}}
        if ho_flat is not None and ho_flat.shape[1] > 0:
            ho_in = ho_flat
            n_site_cols = int(site_masks.shape[0] * site_pcs.shape[-1]) if site_masks.shape[0] > 0 else 0
            if n_site_cols > 0:
                ho_ep = ho_flat.reshape(n_eps, t_p1, -1)
                sp_raw = ho_ep[:, :, -n_site_cols:]
                sp_n = (sp_raw - sp_raw.mean((0, 1), keepdim=True)) / torch.sqrt(sp_raw.var((0, 1), unbiased=False, keepdim=True) + 1e-4)
                sp_res, _ = _residualize_arm_rff(sp_n, arm_full_cond, gen)
                if ho_ep.shape[-1] > n_site_cols:
                    ho_in = torch.cat([ho_ep[:, :, :-n_site_cols], sp_res], -1).reshape(n_frames, -1)
                else:
                    ho_in = sp_res.reshape(n_frames, -1)
            y_obj, alpha_obj, sw_obj, h_obj_mu, h_obj_std, w_wh_obj, u_ctrl_obj, obj_std, inf_o = _zca_and_wiener(
                ho_in, torch.cat([c_tilde, y_emb[:, :, : min(8, r_emb)]], -1), min_keep=0, max_m=min(32, max_modes)
            )
            if inf_o.get("nc_ep") is not None:
                nc_parts.append(inf_o["nc_ep"])
        r_obj = int(y_obj.shape[-1])

        if r_obj > 0:
            y_ctrl = torch.cat([y_obj, y_emb], -1).contiguous()
            alpha = torch.cat([alpha_obj, alpha_emb], 0)
            alpha = (alpha / (alpha.mean() + 1e-8)).contiguous()
            step_surprise_w = (0.60 * sw_obj + 0.40 * sw_emb).contiguous()
            kappa = torch.cat([inf_o["kap"], inf_e["kap"]], 0)
        else:
            y_ctrl, alpha, step_surprise_w, kappa = y_emb, alpha_emb, sw_emb, inf_e["kap"]
        r_active = int(y_ctrl.shape[-1])
        d_eff_h = int(inf_e["d_eff"] + inf_o["d_eff"])

        if nc_parts:
            nc_all = torch.cat(nc_parts, -1).reshape(n_frames, -1)
            nc_c = (nc_all - nc_all.mean(0, keepdim=True)).double()
            # Strictly orthogonalize y_nc against y_ctrl so Parseval orth NEVER suppresses causal agent/object coordinates!
            yc_f = y_ctrl.reshape(n_frames, r_active).double()
            yc_c = yc_f - yc_f.mean(0, keepdim=True)
            w_nc = torch.linalg.solve(yc_c.T @ yc_c + 1e-4 * float(n_frames) * torch.eye(r_active, device=dev, dtype=torch.float64), yc_c.T @ nc_c)
            nc_c = nc_c - yc_c @ w_nc
            ev_n, vec_n = torch.linalg.eigh(0.5 * (nc_c.T @ nc_c + (nc_c.T @ nc_c).T) / float(n_frames))
            keep_n = ev_n > max(1e-4 * float(ev_n.max() + 1e-12), 1e-4)
            k_nc = min(64, int(keep_n.sum()))
            y_nc = (nc_c.float() @ torch.flip(vec_n, [1])[:, :k_nc].float()).reshape(n_eps, t_p1, k_nc).contiguous() if k_nc > 0 else torch.zeros((n_eps, t_p1, 0), device=dev)
        else:
            k_nc = 0
            y_nc = torch.zeros((n_eps, t_p1, 0), device=dev)

    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_end = time.perf_counter()
    stage1_sec = round(t_end - t0, 3)
    cache.y_ctrl, cache.y_nc, cache.alpha, cache.step_surprise_w = y_ctrl, y_nc, alpha, step_surprise_w
    cache.h_mu, cache.h_std, cache.w_wh_h, cache.u_ctrl_h, cache.ctrl_std = h_mu, h_std, w_wh_h, u_ctrl_h, ctrl_std
    cache.y_emb, cache.y_obj, cache.alpha_emb, cache.alpha_obj, cache.step_surprise_w_obj = y_emb, y_obj, alpha_emb, alpha_obj, sw_obj
    cache.r_emb, cache.r_obj = r_emb, r_obj
    cache.h_obj_mu, cache.h_obj_std, cache.w_wh_obj, cache.u_ctrl_obj, cache.obj_std = h_obj_mu, h_obj_std, w_wh_obj, u_ctrl_obj, obj_std
    cache.d_eff_h, cache.r_active, cache.k_nc, cache.stage1_sec = d_eff_h, r_active, k_nc, stage1_sec
    s11_vib_frames = int(2 * vib_steps * 384 * 3) if conditioning_mode == "vib_split_half" else 0
    cache.diagnostics = {
        "stage1_sec": stage1_sec, "s10_sec": round(t_s10 - t0, 3), "s11_sec": round(t_s11 - t_s10, 3),
        "s12_sec": round(t_s12 - t_s11, 3), "s13_sec": round(t_end - t_s12, 3), "d_c_eff": d_c, "r_sem": r_sem,
        "s11_vib_encoder_frames": s11_vib_frames, "bg_guard": inf_bg.get("guard", {}),
        "s12_global_max_snr": info_all["max_snr"], "s12_local_max_snr": info_obj["max_snr"],
        "s12_protos": proto_info, "s12_sites": site_info, "d_h": int(he_flat.shape[1] + (0 if ho_flat is None else ho_flat.shape[1])),
        "d_eff_h": d_eff_h, "r_emb": r_emb, "r_obj": r_obj, "r_active": r_active, "k_nc": k_nc,
        "r_round1": inf_e["r1"]["n_raw"] + inf_o["r1"]["n_raw"], "r_round2": inf_e["r2"]["n_raw"] + inf_o["r2"]["n_raw"],
        "r_round1_max_snr": max(inf_e["r1"]["max_snr"], inf_o["r1"]["max_snr"]),
        "r_round2_max_snr": max(inf_e["r2"]["max_snr"], inf_o["r2"]["max_snr"]),
        "bg_mask_mean_frac": round(float(bg_mask_50.float().mean()), 4), "shot_cut_gated_frac": round(cut_frac, 4),
        "kurt_min": round(float(kappa.min()), 3), "kurt_max": round(float(kappa.max()), 3),
    }
    return cache


# -----------------------------------------------------------------------------
# Stage 2A & 2B: Geodesic-Contact Shaping & Pure Buffer-Free Amortization
# -----------------------------------------------------------------------------


class VectorGeodesicChart(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 128, latent_dim: int = 64) -> None:
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.SiLU(inplace=True), nn.Linear(hidden_dim, hidden_dim), nn.SiLU(inplace=True), nn.Linear(hidden_dim, hidden_dim))
        self.projector = nn.Sequential(nn.Linear(hidden_dim, hidden_dim, bias=False), nn.BatchNorm1d(hidden_dim), nn.GELU(), nn.Linear(hidden_dim, latent_dim))

    def forward(self, y_in: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        hg = self.stem(y_in)
        return hg, self.projector(hg)


class PureNonlinearTopoDecoder(nn.Module):
    def __init__(self, latent_dim: int, target_dim: int, hidden_dim: int = 128, skip_weight: float = 0.0) -> None:
        super().__init__()
        self.skip_weight = float(skip_weight)
        self.net = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, target_dim))
        self.lin_skip = nn.Linear(latent_dim, target_dim) if self.skip_weight > 0.0 else None

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        out = self.net(z)
        if self.lin_skip is not None:
            out = out + self.skip_weight * self.lin_skip(z)
        return out


def _rollout_pred_losses(
    pred: VelocityDualBranchPredictor, z_seq: torch.Tensor, a_seq: torch.Tensor, w_seq: torch.Tensor, gen: torch.Generator,
    obj_dim: int = 0, w_obj_seq: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = z_seq.device
    z_prev, z_sub = torch.cat([z_seq[:, 0], z_seq[:, 3]], 0), torch.cat([z_seq[:, 1:5], z_seq[:, 4:8]], 0)
    a_sub, w_sub = torch.cat([a_seq[:, 1:4], a_seq[:, 4:7]], 0), torch.cat([w_seq[:, 1:4], w_seq[:, 4:7]], 0)
    wo_sub = torch.cat([w_obj_seq[:, 1:4], w_obj_seq[:, 4:7]], 0) if (w_obj_seq is not None and obj_dim > 0) else None
    cold = (torch.rand((z_prev.shape[0], 1), generator=gen, device=dev) < 0.25).float()
    dz_c, z_c = (1.0 - cold) * (z_sub[:, 0] - z_prev), z_sub[:, 0]
    lp, lps, lst, w_cum = torch.zeros((), device=dev), torch.zeros((), device=dev), torch.zeros((), device=dev), torch.ones((z_prev.shape[0],), device=dev)
    for k in range(3):
        zn, _, _ = pred.forward_with_components(z_c, dz_c, a_sub[:, k])
        w_cum = w_cum * w_sub[:, k]
        if obj_dim > 0 and wo_sub is not None:
            e_obj = (zn[:, :obj_dim] - z_sub[:, k + 1, :obj_dim]).pow(2).mean(-1)
            e_emb = (zn[:, obj_dim:] - z_sub[:, k + 1, obj_dim:]).pow(2).mean(-1)
            wo_k = w_cum * (1.0 + 0.50 * wo_sub[:, k])
            lp = lp + (0.55 * (wo_k * e_obj).sum() / (wo_k.sum() + 1e-6) + 0.45 * (w_cum * e_emb).sum() / (w_cum.sum() + 1e-6)) / 3.0
        else:
            lp = lp + ((w_cum * (zn - z_sub[:, k + 1]).pow(2).mean(-1)).sum() / (w_cum.sum() + 1e-6)) / 3.0
        lps = lps + 0.05 * pred.stationary_passive_drift(z_c).pow(2).mean() / 3.0
        if k == 0:
            lst = lst + calibrated_stasis_overshoot(z_sub[:, 0], zn, z_sub[:, 1])
        elif k == 2:
            lst = lst + 0.5 * calibrated_stasis_overshoot(z_sub[:, 0], zn, z_sub[:, 3])
        dz_c, z_c = zn - z_c, zn
    return lp, lps, lst


def _linear_project_unit_rms(y: torch.Tensor, out_dim: int, gen: torch.Generator) -> torch.Tensor:
    """Deterministic linear orthogonal projection of y (..., in_dim) -> (..., out_dim) scaled to unit RMS."""
    orig = y.shape[:-1]
    in_dim = int(y.shape[-1])
    yf = y.reshape(-1, in_dim).float()
    if in_dim == out_dim:
        zf = yf.clone()
    elif in_dim > out_dim:
        yc = (yf - yf.mean(0, keepdim=True)).double()
        _, evecs = torch.linalg.eigh(0.5 * (yc.T @ yc + (yc.T @ yc).T) / float(max(1, yc.shape[0] - 1)))
        zf = torch.matmul(yf, torch.flip(evecs, [1])[:, :out_dim].float())
    else:
        q, _ = torch.linalg.qr(torch.randn((out_dim, in_dim), generator=gen, device=y.device, dtype=torch.float32), mode="reduced")
        zf = torch.matmul(yf, q.T) * math.sqrt(float(out_dim) / float(max(in_dim, 1)))
    zf = zf - zf.mean(0, keepdim=True)
    rms = torch.sqrt(zf.pow(2).mean() + 1e-6)
    return (zf / rms).reshape(*orig, out_dim).contiguous()


def train_stage2a_geodesic_3d(
    stage1_cache: Stage1ViTCache, actions_ep: torch.Tensor, seed: int = 0, n_steps: int = 1100,
    lr: float = 2.2e-3, latent_dim: int = 52, hidden_dim: int = 128, use_kurtosis: bool = True,
    skip_weight: float = 0.0, factorized_obj_dim: int = 32, factorized_emb_dim: int = 16,
    true_skip_s2a: bool = False, device: str | torch.device = "cuda",
) -> Tuple[torch.Tensor, VelocityDualBranchPredictor, Dict[str, float]]:
    set_seed(seed + 10000)
    dev = torch.device(device if torch.cuda.is_available() or str(device) == "cpu" else "cpu")
    acts, w_cut = actions_ep.to(dev).float(), stage1_cache.w_cut.to(dev)
    n_eps, ep_len, act_dim = acts.shape
    use_fact = (stage1_cache.r_obj > 0 and factorized_obj_dim > 0 and stage1_cache.y_obj is not None and stage1_cache.y_emb is not None)
    gen = torch.Generator(device=dev); gen.manual_seed(seed * 17389 + 409)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0, b_2a, w_win, tail = time.perf_counter(), 160, 8, min(20, n_steps)
    off_o, off_a, max_t0 = torch.arange(w_win, device=dev).unsqueeze(0), torch.arange(w_win - 1, device=dev).unsqueeze(0), ep_len - 7 + 1
    stats: Dict[str, float] = {"s2a_pred": 0.0, "s2a_topo": 0.0, "s2a_pass_stat": 0.0, "obj_dim": 0, "true_skip_s2a": bool(true_skip_s2a)}

    if true_skip_s2a:
        with torch.no_grad():
            if use_fact:
                assert stage1_cache.y_obj is not None and stage1_cache.y_emb is not None
                yo_g, ye_g = stage1_cache.y_obj.to(dev), stage1_cache.y_emb.to(dev)
                od = min(24, max(4, int(stage1_cache.r_obj)))
                ed = max(16, (48 if latent_dim == 52 else latent_dim) - od)
                z_geo = torch.cat([_linear_project_unit_rms(yo_g, od, gen), _linear_project_unit_rms(ye_g, ed, gen)], -1).contiguous()
                pred_2a = VelocityDualBranchPredictor(od + ed, act_dim, hidden_dim=256).to(dev)
                pred_2a.set_action_scale(acts)
                stats["obj_dim"] = od
            else:
                z_geo = _linear_project_unit_rms(stage1_cache.y_ctrl.to(dev), latent_dim, gen)
                pred_2a = VelocityDualBranchPredictor(latent_dim, act_dim, hidden_dim=256).to(dev)
                pred_2a.set_action_scale(acts)
        pred_2a.eval()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        stats["stage2a_time_sec"] = round(time.perf_counter() - t0, 3)
        return z_geo, pred_2a, stats

    if use_fact:
        assert stage1_cache.y_obj is not None and stage1_cache.y_emb is not None
        assert stage1_cache.alpha_obj is not None and stage1_cache.alpha_emb is not None
        yo_g, ye_g = stage1_cache.y_obj.to(dev), stage1_cache.y_emb.to(dev)
        ao_g = stage1_cache.alpha_obj.to(dev) if use_kurtosis else torch.ones_like(stage1_cache.alpha_obj, device=dev)
        ae_g = stage1_cache.alpha_emb.to(dev) if use_kurtosis else torch.ones_like(stage1_cache.alpha_emb, device=dev)
        wo_g = stage1_cache.step_surprise_w_obj.to(dev) if stage1_cache.step_surprise_w_obj is not None else None
        ro, re = stage1_cache.r_obj, stage1_cache.r_emb
        # Smooth rank-matched object diffeomorphism: obj_dim = min(24, max(4, r_obj)) with gentle SVReg (zero space-filling harmonics!)
        od = min(24, max(4, int(ro)))
        ed = max(16, (48 if latent_dim == 52 else latent_dim) - od)  # od + ed = 48 at default geo_dim=52 (16D kin comp -> 64D); 64 at geo_dim=64 ablation
        g_obj = VectorGeodesicChart(ro, hidden_dim, od).to(dev)
        g_emb = VectorGeodesicChart(re, hidden_dim, ed).to(dev)
        pred_2a = VelocityDualBranchPredictor(od + ed, act_dim, hidden_dim=256).to(dev)
        pred_2a.set_action_scale(acts)
        topo_obj = PureNonlinearTopoDecoder(od, ro, hidden_dim=192, skip_weight=skip_weight).to(dev)
        topo_emb = PureNonlinearTopoDecoder(ed, re, hidden_dim=128, skip_weight=skip_weight).to(dev)
        params = list(g_obj.parameters()) + list(g_emb.parameters()) + list(pred_2a.parameters()) + list(topo_obj.parameters()) + list(topo_emb.parameters())
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1.5e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.1)
        for step in range(n_steps):
            opt.zero_grad(set_to_none=True)
            ei, t0i = torch.randint(0, n_eps, (b_2a, 1), generator=gen, device=dev), torch.randint(0, max_t0, (b_2a, 1), generator=gen, device=dev)
            yo_s, ye_s = yo_g[ei, t0i + off_o], ye_g[ei, t0i + off_o]
            _, zo_all = g_obj(yo_s.reshape(b_2a * w_win, ro))
            _, ze_all = g_emb(ye_s.reshape(b_2a * w_win, re))
            z_all = torch.cat([zo_all, ze_all], -1)
            lp, lps, lst = _rollout_pred_losses(pred_2a, z_all.reshape(b_2a, w_win, od + ed), acts[ei, t0i + off_a], w_cut[ei, t0i + off_a], gen, obj_dim=od, w_obj_seq=None if wo_g is None else wo_g[ei, t0i + off_a])
            lt_o = (ao_g.unsqueeze(0) * (topo_obj(zo_all) - yo_s.reshape(b_2a * w_win, ro)).pow(2)).mean()
            lt_e = (ae_g.unsqueeze(0) * (topo_emb(ze_all) - ye_s.reshape(b_2a * w_win, re)).pow(2)).mean()
            lcap_o = 0.35 * svreg_loss(zo_all, gamma=1.00, num_proj=64)
            lcap_e = one_sided_cap_reg_loss(ze_all, step, n_steps, 1.00)
            (lp + lcap_o + lcap_e + lps + 0.25 * lst + 0.70 * lt_o + 0.55 * lt_e).backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0); opt.step(); sch.step()
            if step >= n_steps - tail:
                stats["s2a_pred"] += float(lp) / tail; stats["s2a_topo"] += float(0.5 * (lt_o + lt_e)) / tail; stats["s2a_pass_stat"] += float(lps) / tail
        g_obj.eval(); g_emb.eval(); pred_2a.eval()
        with torch.no_grad():
            yof, yef = yo_g.reshape(-1, ro), ye_g.reshape(-1, re)
            zo = torch.cat([g_obj(yof[i : i + 4096])[1] for i in range(0, yof.shape[0], 4096)], 0)
            ze = torch.cat([g_emb(yef[i : i + 4096])[1] for i in range(0, yef.shape[0], 4096)], 0)
            z_geo = torch.cat([zo, ze], -1).reshape(n_eps, ep_len + 1, od + ed).contiguous()
        del g_obj, g_emb, topo_obj, topo_emb
        stats["obj_dim"] = od
    else:
        y_ctrl = stage1_cache.y_ctrl.to(dev)
        alpha = stage1_cache.alpha.to(dev) if use_kurtosis else torch.ones_like(stage1_cache.alpha, device=dev)
        r_act = stage1_cache.r_active
        g_geo = VectorGeodesicChart(r_act, hidden_dim, latent_dim).to(dev)
        pred_2a = VelocityDualBranchPredictor(latent_dim, act_dim, hidden_dim=256).to(dev)
        pred_2a.set_action_scale(acts)
        topo_dec = PureNonlinearTopoDecoder(latent_dim, r_act, hidden_dim=192, skip_weight=skip_weight).to(dev)
        params = list(g_geo.parameters()) + list(pred_2a.parameters()) + list(topo_dec.parameters())
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1.5e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.1)
        for step in range(n_steps):
            opt.zero_grad(set_to_none=True)
            ei, t0i = torch.randint(0, n_eps, (b_2a, 1), generator=gen, device=dev), torch.randint(0, max_t0, (b_2a, 1), generator=gen, device=dev)
            yc_seq = y_ctrl[ei, t0i + off_o]
            _, z_all = g_geo(yc_seq.reshape(b_2a * w_win, r_act))
            lp, lps, lst = _rollout_pred_losses(pred_2a, z_all.reshape(b_2a, w_win, latent_dim), acts[ei, t0i + off_a], w_cut[ei, t0i + off_a], gen)
            ltopo = (alpha.unsqueeze(0) * (topo_dec(z_all) - yc_seq.reshape(b_2a * w_win, r_act)).pow(2)).mean()
            (lp + one_sided_cap_reg_loss(z_all, step, n_steps, 1.00) + lps + 0.25 * lst + 0.55 * ltopo).backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0); opt.step(); sch.step()
            if step >= n_steps - tail:
                stats["s2a_pred"] += float(lp) / tail; stats["s2a_topo"] += float(ltopo) / tail; stats["s2a_pass_stat"] += float(lps) / tail
        g_geo.eval(); pred_2a.eval()
        with torch.no_grad():
            ycf = y_ctrl.reshape(-1, r_act)
            z_geo = torch.cat([g_geo(ycf[i : i + 4096])[1] for i in range(0, ycf.shape[0], 4096)], 0).reshape(n_eps, ep_len + 1, latent_dim).contiguous()
        del g_geo, topo_dec
    if dev.type == "cuda":
        torch.cuda.synchronize()
    stats["stage2a_time_sec"] = round(time.perf_counter() - t0, 3)
    return z_geo, pred_2a, stats


@torch.no_grad()
def _apply_norm_preserving_orth_noise(
    tok_b: torch.Tensor, bg_m: torch.Tensor, mu_p: torch.Tensor, w_d: torch.Tensor,
    v_sem_full: torch.Tensor, w_d_inv: torch.Tensor, gen: torch.Generator, sigma_fg: float = 0.15, sigma_bg: float = 0.80,
) -> torch.Tensor:
    bsz, n_p, _ = tok_b.shape; d_c, dev = v_sem_full.shape[0], tok_b.device
    dt = torch.bfloat16 if dev.type == "cuda" else torch.float32
    xc = tok_b.to(dt) - mu_p.to(dt).unsqueeze(0)
    x_z = torch.matmul(xc - xc.mean(1, keepdim=True), w_d.to(dt))
    orig_n = torch.linalg.norm(x_z.float(), dim=-1, keepdim=True).clamp(min=1e-4).to(dt)
    xi_i = torch.randn((bsz, n_p, d_c), generator=gen, device=dev, dtype=dt)
    xi_s = F.interpolate(torch.randn((bsz, d_c, 4, 4), generator=gen, device=dev, dtype=dt), size=(16, 16), mode="bilinear", align_corners=False).reshape(bsz, d_c, n_p).transpose(1, 2)
    xi_mix = (xi_i + 1.35 * xi_s) * (1.0 / math.sqrt(2.0))
    v_dt = v_sem_full.to(dt)
    # Exact factored P_perp = I - V V^T projection (O(d_c * r_sem) instead of dense O(d_c^2)!)
    eta = xi_mix - torch.matmul(torch.matmul(xi_mix, v_dt), v_dt.T)
    eta_u = eta / torch.linalg.norm(eta.float(), dim=-1, keepdim=True).clamp(min=1e-4).to(dt)
    sig = (sigma_fg + (sigma_bg - sigma_fg) * bg_m.to(dt)).unsqueeze(-1)
    xz_t = x_z + (sig * orig_n) * eta_u
    xz_t = xz_t * (orig_n / torch.linalg.norm(xz_t.float(), dim=-1, keepdim=True).clamp(min=1e-4).to(dt))
    return (tok_b.to(dt) + torch.matmul(xz_t - x_z, w_d_inv.to(dt))).to(tok_b.dtype)


def train_stage2b_vit_amortization(
    tokens_ep: torch.Tensor, actions_ep: torch.Tensor, stage1_cache: Stage1ViTCache,
    z_geo_all: torch.Tensor, pred_2a_init: VelocityDualBranchPredictor, seed: int = 0,
    n_steps: int = 1400, lr: float = 1.6e-3, latent_dim: int = 64, hidden_dim: int = 128, n_queries: int = 16,
    obj_dim: int = 0, use_orth_noise: bool = True, use_bg_cutmix: bool = True, use_bg_attn_supp: bool = True,
    use_null_sink: bool = True, use_spatial_demean: bool = True, use_parseval_ync: bool = True,
    use_clean_aug_consistency: bool = True, use_aux_inv: bool = True, use_s2b_kurtosis: bool = True,
    use_disent_stasis: bool = True, pred_extra_steps: int = 0, sigma_fg: float = 0.12, sigma_bg: float = 0.95,
    lambda_bg_attn: float = 0.85, lambda_cons: float = 4.50, lambda_id: float = 1.60, device: str | torch.device = "cuda",
) -> Tuple[JEPA3DWorldModel, Dict[str, float]]:
    """Stage 2B (v3.1): Pure buffer-free NullSinkPatchAdapter amortization with CutMix + factored Theorem-3 P_perp + z_geo-orthogonalized y_nc + multi-object preservation (all auxiliaries deleted pre-eval)."""
    set_seed(seed)
    dev = torch.device(device if torch.cuda.is_available() or str(device) == "cpu" else "cpu")
    dt = torch.bfloat16 if dev.type == "cuda" else torch.float32
    tok_g, act_g = tokens_ep.to(dev), actions_ep.to(dev).float()
    zg_g, ync_g = z_geo_all.to(dev).float(), stage1_cache.y_nc.to(dev).float()
    geo_dim = int(zg_g.shape[-1])
    res_dim = int(latent_dim - geo_dim)
    obj_dim = int(obj_dim)
    assert 0 <= res_dim < latent_dim and 0 <= obj_dim <= geo_dim, f"Invalid dims: geo={geo_dim}, obj={obj_dim}, lat={latent_dim}"
    res_rms = 1.00 if obj_dim > 0 else 0.45
    ws_g, wc_g, bg_all = stage1_cache.step_surprise_w.to(dev).float(), stage1_cache.w_cut.to(dev).float(), stage1_cache.bg_mask_50.to(dev)
    wo_g = stage1_cache.step_surprise_w_obj.to(dev).float() if (obj_dim > 0 and stage1_cache.step_surprise_w_obj is not None) else None
    yobj_g = stage1_cache.y_obj.to(dev).float() if (obj_dim > 0 and stage1_cache.y_obj is not None and stage1_cache.r_obj > 0) else None
    aobj_g = stage1_cache.alpha_obj.to(dev).float() if (yobj_g is not None and stage1_cache.alpha_obj is not None) else None
    mu_p, w_d, v_sem_full, w_d_inv = stage1_cache.mu_p.to(dev), stage1_cache.w_d.to(dev), stage1_cache.v_sem_full.to(dev), stage1_cache.w_d_inv.to(dev)
    n_eps, ep_len, act_dim = act_g.shape; t_p1 = ep_len + 1
    d_in = int(tok_g.shape[-1])

    with torch.no_grad():
        # v3.1 Fix 2: Linearly orthogonalize y_nc against Stage-2A z_geo so l_orth NEVER fights d_mse(z_c, z_geo)!
        if ync_g.shape[-1] > 0:
            nf_2b = n_eps * t_p1
            zg_f = zg_g.reshape(nf_2b, geo_dim).double()
            zg_c = zg_f - zg_f.mean(0, keepdim=True)
            yn_f = ync_g.reshape(nf_2b, -1).double()
            yn_c = yn_f - yn_f.mean(0, keepdim=True)
            w_orth = torch.linalg.solve(
                zg_c.T @ zg_c + 1e-4 * float(nf_2b) * torch.eye(geo_dim, device=dev, dtype=torch.float64),
                zg_c.T @ yn_c,
            )
            yn_res = yn_c - zg_c @ w_orth
            keep_yn = yn_res.var(0, unbiased=False) > 0.05 * (yn_c.var(0, unbiased=False) + 1e-8)
            if int(keep_yn.sum()) > 0:
                yn_res = yn_res[:, keep_yn]
                yn_res = yn_res / torch.sqrt(yn_res.var(0, unbiased=False, keepdim=True) + 1e-6)
                ync_g = yn_res.float().reshape(n_eps, t_p1, -1).contiguous()
            else:
                ync_g = torch.zeros((n_eps, t_p1, 0), device=dev, dtype=torch.float32)
        k_nc_s2b = int(ync_g.shape[-1])
        ep_bg_mu = torch.stack([tok_g[e][bg_all[e]].float().mean(0) if bg_all[e].any() else tok_g[e].float().mean((0, 1)) for e in range(n_eps)], 0)
        ep_bg_mu = ep_bg_mu - ep_bg_mu.mean(0, keepdim=True)
        as1 = torch.sqrt(act_g.reshape(-1, act_dim).var(0, unbiased=False) + 1e-4).clamp(min=0.05)
        as3 = torch.sqrt(summarize_actions_horizon(act_g, 3).reshape(-1, act_dim * 3).var(0, unbiased=False) + 1e-4).clamp(min=0.05)
        # Per-dim variance-normalized + kurtosis-weighted distillation targets (v3 multi-object preservation!)
        zg_sd = torch.sqrt(zg_g.reshape(-1, geo_dim).var(0, unbiased=False) + 1e-4).clamp(min=0.10)
        dz1_all = (zg_g[:, 1:] - zg_g[:, :-1]).reshape(-1, geo_dim).double()
        wn_g = wc_g.reshape(-1, 1).double(); wn_g = wn_g / (wn_g.sum() + 1e-8)
        m2_g = (dz1_all.pow(2) * wn_g).sum(0) + 1e-8
        kurt_g = torch.clamp((dz1_all.pow(4) * wn_g).sum(0) / m2_g.pow(2), 1.0, 24.0)
        if use_s2b_kurtosis:
            beta_g = torch.pow(kurt_g, 0.40).float().clamp(0.65, 2.0)
            beta_g = (beta_g / (beta_g.mean() + 1e-8)).contiguous()
        else:
            beta_g = torch.ones((geo_dim,), device=dev, dtype=torch.float32)
        dz1_sd = torch.sqrt(m2_g.float()).clamp(min=0.05).contiguous()
        dz3_all = (zg_g[:, 3:] - zg_g[:, :-3]).reshape(-1, geo_dim).double()
        w3_g = window_cut_gate(wc_g, 3).reshape(-1, 1).double(); w3_g = w3_g / (w3_g.sum() + 1e-8)
        dz3_sd = torch.sqrt((dz3_all.pow(2) * w3_g).sum(0).float() + 1e-8).clamp(min=0.05).contiguous()
        off_q_mask = (1.0 - torch.eye(n_queries, device=dev)).unsqueeze(0)

    enc = NullSinkPatchAdapter(d_in, latent_dim, hidden_dim, n_queries, spatial_demean=use_spatial_demean, use_null_sink=use_null_sink, use_bn_projector=True).to(dev)
    if res_dim == 0:
        pred = copy.deepcopy(pred_2a_init).to(dev)
        unfreeze = int(round(0.62 * n_steps))
        pred_lr_scale = 0.25
    else:
        pred = VelocityDualBranchPredictor(latent_dim, act_dim, hidden_dim=256).to(dev)
        pred.set_action_scale(act_g)
        unfreeze = int(round(0.38 * n_steps))
        pred_lr_scale = 0.85
    model = JEPA3DWorldModel(encoder=enc, predictor=pred, obj_dim=obj_dim).to(dev)
    # Training-only auxiliary heads (ALL explicitly `del`'d before eval -> 0 extra test params!)
    id_in_dim = res_dim if res_dim > 0 else latent_dim
    aux_inv1 = nn.Sequential(nn.Linear(id_in_dim * 3, 192), nn.LayerNorm(192), nn.GELU(), nn.Linear(192, act_dim)).to(dev) if use_aux_inv else None
    aux_inv3 = nn.Sequential(nn.Linear(id_in_dim * 3, 192), nn.LayerNorm(192), nn.GELU(), nn.Linear(192, act_dim * 3)).to(dev) if use_aux_inv else None
    aux_tr_emb = nn.Sequential(nn.Linear(id_in_dim * 3, 128), nn.GELU(), nn.Linear(128, 64)).to(dev) if (use_aux_inv and res_dim > 0) else None
    aux_act_emb = nn.Sequential(nn.Linear(act_dim, 128), nn.GELU(), nn.Linear(128, 64)).to(dev) if (use_aux_inv and res_dim > 0) else None
    aux_pred_res = VelocityDualBranchPredictor(res_dim, act_dim, hidden_dim=96).to(dev) if (use_aux_inv and res_dim > 0) else None
    if aux_pred_res is not None:
        aux_pred_res.set_action_scale(act_g)
    aux_topo_obj = PureNonlinearTopoDecoder(obj_dim, int(yobj_g.shape[-1]), hidden_dim=192, skip_weight=0.0).to(dev) if yobj_g is not None else None
    aux_mods = [m for m in (aux_inv1, aux_inv3, aux_tr_emb, aux_act_emb, aux_pred_res, aux_topo_obj) if m is not None]
    enc_params = list(enc.parameters()) + [p for m in aux_mods for p in m.parameters()]
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for p in pred.parameters():
        p.requires_grad_(False)
    pred.eval()
    opt_e = torch.optim.AdamW(enc_params, lr=lr, weight_decay=1.0e-3)
    sch_e = torch.optim.lr_scheduler.CosineAnnealingLR(opt_e, T_max=n_steps, eta_min=lr * 0.08)
    opt_p, sch_p = None, None
    gen = torch.Generator(device=dev); gen.manual_seed(seed * 31337 + 503)
    b_win, n_iid, n_loc, w_win = 36, 224, 96, 8
    off_o, off_a, max_t0, tail = torch.arange(w_win, device=dev).unsqueeze(0), torch.arange(w_win - 1, device=dev).unsqueeze(0), ep_len - 7 + 1, min(20, n_steps)
    stats = {"s2b_distill_mse": 0.0, "s2b_cons": 0.0, "s2b_orth": 0.0, "s2b_bg_attn_mass": 0.0, "s2b_inv": 0.0, "s2b_pred": 0.0, "s2b_disent": 0.0, "s2b_topo_obj": 0.0}

    @torch.no_grad()
    def _augment_views(tok_b: torch.Tensor, bg_b: torch.Tensor, ep_src: torch.Tensor, do_cutmix: bool = True) -> torch.Tensor:
        out, bs = tok_b.to(dt), tok_b.shape[0]
        if do_cutmix and use_bg_cutmix and n_eps >= 2:
            ed1 = (ep_src + torch.randint(1, n_eps, (bs,), generator=gen, device=dev)) % n_eps
            ed2 = (ep_src + torch.randint(1, n_eps, (bs,), generator=gen, device=dev)) % n_eps
            ed3 = (ep_src + torch.randint(1, n_eps, (bs,), generator=gen, device=dev)) % n_eps
            td1, td2, td3 = torch.randint(0, t_p1, (bs,), generator=gen, device=dev), torch.randint(0, t_p1, (bs,), generator=gen, device=dev), torch.randint(0, t_p1, (bs,), generator=gen, device=dev)
            r1, r2 = int(torch.randint(0, 16, (1,), generator=gen, device=dev)), int(torch.randint(0, 16, (1,), generator=gen, device=dev))
            d1 = torch.roll(tok_g[ed1, td1].to(dt).reshape(bs, 16, 16, d_in), shifts=(r1, r2), dims=(1, 2)).reshape(bs, 256, d_in)
            d2 = torch.roll(tok_g[ed2, td2].to(dt).reshape(bs, 16, 16, d_in), shifts=(r2, r1), dims=(1, 2)).reshape(bs, 256, d_in)
            d3 = torch.roll(tok_g[ed3, td3].to(dt).reshape(bs, 16, 16, d_in), shifts=(r1, (r2 + 8) % 16), dims=(1, 2)).reshape(bs, 256, d_in)
            dbg1 = torch.roll(bg_all[ed1, td1].reshape(bs, 16, 16), shifts=(r1, r2), dims=(1, 2)).reshape(bs, 256)
            dbg2 = torch.roll(bg_all[ed2, td2].reshape(bs, 16, 16), shifts=(r2, r1), dims=(1, 2)).reshape(bs, 256)
            dbg3 = torch.roll(bg_all[ed3, td3].reshape(bs, 16, 16), shifts=(r1, (r2 + 8) % 16), dims=(1, 2)).reshape(bs, 256)
            lam = torch.rand((bs, 1, 1), generator=gen, device=dev, dtype=dt)
            mix = torch.where((dbg1 & dbg2).unsqueeze(-1), lam * d1 + (1.0 - lam) * d2,
                  torch.where(dbg1.unsqueeze(-1), d1, torch.where(dbg2.unsqueeze(-1), d2, torch.where(dbg3.unsqueeze(-1), d3, out))))
            out = torch.where(bg_b.unsqueeze(-1), mix, out)
            gs = (ep_bg_mu[ed1] - ep_bg_mu[ep_src]) * torch.empty((bs, 1), device=dev).uniform_(0.20, 0.70, generator=gen)
            gs_w = gs @ w_d
            gs_p = gs_w - (gs_w @ v_sem_full) @ v_sem_full.T
            out = out + (gs_p @ w_d_inv).to(dt).unsqueeze(1)
        if use_orth_noise:
            out = _apply_norm_preserving_orth_noise(out.to(tok_b.dtype), bg_b, mu_p, w_d, v_sem_full, w_d_inv, gen, sigma_fg, sigma_bg)
        return out.to(tok_b.dtype)

    def _seq_inv_loss(zs: torch.Tensor, a_w: torch.Tensor, wc_w: torch.Tensor) -> torch.Tensor:
        assert aux_inv1 is not None and aux_inv3 is not None
        zi = (zs[:, :, geo_dim:] / res_rms) if res_dim > 0 else zs
        z0_1, z1_1 = zi[:, :-1].reshape(-1, id_in_dim), zi[:, 1:].reshape(-1, id_in_dim)
        a1_t = (a_w / as1).reshape(-1, act_dim)
        w1_t = wc_w.reshape(-1, 1)
        tr1 = torch.cat([z0_1, z1_1, z1_1 - z0_1], -1)
        l_id1 = (w1_t * (aux_inv1(tr1) - a1_t).pow(2)).sum() / (w1_t.sum() * act_dim + 1e-6)
        z0_3, z3_3 = zi[:, :-3].reshape(-1, id_in_dim), zi[:, 3:].reshape(-1, id_in_dim)
        a3_raw = torch.cat([a_w[:, :-2] + a_w[:, 1:-1] + a_w[:, 2:], a_w[:, :-2], a_w[:, 2:]], -1) / as3
        w3_t = (wc_w[:, :-2] * wc_w[:, 1:-1] * wc_w[:, 2:]).reshape(-1, 1)
        l_id3 = (w3_t * (aux_inv3(torch.cat([z0_3, z3_3, z3_3 - z0_3], -1)) - a3_raw.reshape(-1, act_dim * 3)).pow(2)).sum() / (w3_t.sum() * act_dim * 3 + 1e-6)
        l_out = 0.55 * l_id1 + 0.45 * l_id3
        if aux_tr_emb is not None and aux_act_emb is not None:
            idx_n = torch.arange(0, tr1.shape[0], 2, device=dev)
            te = F.normalize(aux_tr_emb(tr1[idx_n]), dim=-1)
            ae = F.normalize(aux_act_emb(a1_t[idx_n]), dim=-1)
            lg = (te @ ae.T) / 0.15
            lbl = torch.arange(te.shape[0], device=dev)
            l_out = l_out + 0.28 * 0.5 * (F.cross_entropy(lg, lbl) + F.cross_entropy(lg.T, lbl))
        return l_out

    do_aug = use_bg_cutmix or use_orth_noise
    for step in range(n_steps):
        if step == unfreeze:
            for p in pred.parameters():
                p.requires_grad_(True)
            pred.train()
            opt_p = torch.optim.AdamW(pred.parameters(), lr=lr * pred_lr_scale, weight_decay=1e-4)
            sch_p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p, T_max=max(1, n_steps - unfreeze), eta_min=lr * 0.05)
        opt_e.zero_grad(set_to_none=True)
        if opt_p is not None:
            opt_p.zero_grad(set_to_none=True)

        ew, tw = torch.randint(0, n_eps, (b_win, 1), generator=gen, device=dev), torch.randint(0, max_t0, (b_win, 1), generator=gen, device=dev)
        tok_w = tok_g[ew, tw + off_o].reshape(b_win * w_win, 256, d_in)
        bg_w, zg_w, ync_w = bg_all[ew, tw + off_o].reshape(b_win * w_win, 256), zg_g[ew, tw + off_o], ync_g[ew, tw + off_o].reshape(b_win * w_win, -1)
        a_w, ws_w, wc_w = act_g[ew, tw + off_a], ws_g[ew, tw + off_a], wc_g[ew, tw + off_a]
        wo_w = wo_g[ew, tw + off_a] if wo_g is not None else None

        ei, ti = torch.randint(0, n_eps, (n_iid,), generator=gen, device=dev), torch.randint(0, t_p1, (n_iid,), generator=gen, device=dev)
        tok_ic, bg_i, zg_i, ync_i = tok_g[ei, ti], bg_all[ei, ti], zg_g[ei, ti], ync_g[ei, ti]
        nw = b_win * w_win
        if yobj_g is not None:
            yo_w, yo_i = yobj_g[ew, tw + off_o].reshape(nw, -1), yobj_g[ei, ti]
        if do_aug:
            ew_rep = ew.expand(b_win, w_win).reshape(-1)
            tok_wa = _augment_views(tok_w, bg_w, ew_rep, do_cutmix=True)
            a1 = _augment_views(tok_ic, bg_i, ei, do_cutmix=True)
            if use_orth_noise:
                a3 = _augment_views(tok_ic[:n_loc], bg_i[:n_loc], ei[:n_loc], do_cutmix=False)
                tok_cat = torch.cat([tok_w, tok_wa, tok_ic, a1, a3], 0)
                bg_cat = torch.cat([bg_w, bg_w, bg_i, bg_i, bg_i[:n_loc]], 0)
                zg_cat = torch.cat([zg_w.reshape(-1, geo_dim), zg_w.reshape(-1, geo_dim), zg_i, zg_i, zg_i[:n_loc]], 0)
                yo_cat = torch.cat([yo_w, yo_w, yo_i, yo_i, yo_i[:n_loc]], 0) if yobj_g is not None else None
            else:
                tok_cat = torch.cat([tok_w, tok_wa, tok_ic, a1], 0)
                bg_cat = torch.cat([bg_w, bg_w, bg_i, bg_i], 0)
                zg_cat = torch.cat([zg_w.reshape(-1, geo_dim), zg_w.reshape(-1, geo_dim), zg_i, zg_i], 0)
                yo_cat = torch.cat([yo_w, yo_w, yo_i, yo_i], 0) if yobj_g is not None else None
        else:
            tok_cat, bg_cat, zg_cat = torch.cat([tok_w, tok_ic], 0), torch.cat([bg_w, bg_i], 0), torch.cat([zg_w.reshape(-1, geo_dim), zg_i], 0)
            yo_cat = torch.cat([yo_w, yo_i], 0) if yobj_g is not None else None

        with torch.amp.autocast("cuda", enabled=dev.type == "cuda", dtype=torch.bfloat16):
            z_cat, h_cat, att_cat = enc(tok_cat)
        z_cat, h_cat, att_cat = z_cat.float(), h_cat.float(), att_cat.float()
        z_geo_cat = z_cat[:, :geo_dim]
        z_seq = z_cat[:nw].reshape(b_win, w_win, latent_dim)
        z_seq_g = z_seq[:, :, :geo_dim]
        if do_aug:
            z_seq_a = z_cat[nw : 2 * nw].reshape(b_win, w_win, latent_dim)
            z_cl = z_cat[2 * nw : 2 * nw + n_iid]
            z_a1 = z_cat[2 * nw + n_iid : 2 * nw + 2 * n_iid]
            h_cl_cat = torch.cat([h_cat[:nw], h_cat[2 * nw : 2 * nw + n_iid]], 0)
        else:
            z_seq_a = None
            z_cl = z_cat[nw : nw + n_iid]
            z_a1 = None
            h_cl_cat = torch.cat([h_cat[:nw], h_cat[nw : nw + n_iid]], 0)

        # v3 Balanced block kurtosis-weighted distillation (exact mean-1 weights, ZERO dz1_sd^2 gradient blow-up!)
        d_raw = (z_geo_cat - zg_cat).pow(2)
        if obj_dim > 0 and obj_dim < geo_dim:
            bo = beta_g[:obj_dim]; bo = bo / (bo.mean() + 1e-8)
            be = beta_g[obj_dim:]; be = be / (be.mean() + 1e-8)
            d_mse = 0.50 * (bo.unsqueeze(0) * d_raw[:, :obj_dim]).mean() + 0.50 * (be.unsqueeze(0) * d_raw[:, obj_dim:]).mean()
            l_amp = 0.50 * F.mse_loss(torch.sqrt(z_geo_cat[:, :obj_dim].var(0, unbiased=False) + 1e-6), torch.sqrt(zg_cat[:, :obj_dim].var(0, unbiased=False) + 1e-6).detach()) + 0.50 * F.mse_loss(torch.sqrt(z_geo_cat[:, obj_dim:].var(0, unbiased=False) + 1e-6), torch.sqrt(zg_cat[:, obj_dim:].var(0, unbiased=False) + 1e-6).detach())
        else:
            d_mse = (beta_g.unsqueeze(0) * d_raw).mean()
            l_amp = F.mse_loss(torch.sqrt(z_geo_cat.var(0, unbiased=False) + 1e-6), torch.sqrt(zg_cat.var(0, unbiased=False) + 1e-6).detach())
        if do_aug and use_clean_aug_consistency:
            assert z_seq_a is not None and z_a1 is not None
            def _cons_pair(za: torch.Tensor, zt: torch.Tensor) -> torch.Tensor:
                if obj_dim > 0:
                    return 0.50 * F.mse_loss(za[..., :obj_dim], zt[..., :obj_dim]) + 0.50 * F.mse_loss(za[..., obj_dim:], zt[..., obj_dim:])
                return F.mse_loss(za, zt)
            l_cons = 1.5 * _cons_pair(z_seq_a, z_seq.detach()) + 1.5 * _cons_pair(z_a1, z_cl.detach())
            if use_orth_noise:
                z_a3 = z_cat[2 * nw + 2 * n_iid :]
                l_cons = l_cons + 2.0 * _cons_pair(z_a3, z_cl[:n_loc].detach())
        else:
            l_cons = torch.zeros((), device=dev)
        w1 = ((0.78 + 0.22 * ws_w) * wc_w).unsqueeze(-1).detach()
        e1 = ((z_seq_g[:, 1:] - z_seq_g[:, :-1]) - (zg_w[:, 1:] - zg_w[:, :-1])).pow(2)
        w3 = ((0.78 + 0.22 * F.avg_pool1d(ws_w.unsqueeze(1), 3, 1).squeeze(1)) * window_cut_gate(wc_w, 3)).unsqueeze(-1).detach()
        e3 = ((z_seq_g[:, 3:] - z_seq_g[:, :-3]) - (zg_w[:, 3:] - zg_w[:, :-3])).pow(2)
        if obj_dim > 0 and obj_dim < geo_dim:
            bo = beta_g[:obj_dim]; bo = (bo / (bo.mean() + 1e-8)).view(1, 1, -1)
            be = beta_g[obj_dim:]; be = (be / (be.mean() + 1e-8)).view(1, 1, -1)
            dz1 = 0.50 * (w1 * bo * e1[:, :, :obj_dim]).mean() + 0.50 * (w1 * be * e1[:, :, obj_dim:]).mean()
            dz3 = 0.50 * (w3 * bo * e3[:, :, :obj_dim]).mean() + 0.50 * (w3 * be * e3[:, :, obj_dim:]).mean()
        else:
            dz1 = (w1 * beta_g.view(1, 1, -1) * e1).mean()
            dz3 = (w3 * beta_g.view(1, 1, -1) * e3).mean()
        z_c = torch.cat([z_cat[:nw], z_cl], 0)
        if use_parseval_ync and ync_g.shape[-1] > 0:
            ync_c = torch.cat([ync_w, ync_i], 0)
            l_orth = 0.80 * noncausal_parseval_orthogonality(h_cl_cat, ync_c) + 0.68 * noncausal_parseval_orthogonality(z_c, ync_c)
            if obj_dim > 0:
                l_orth = l_orth + 0.90 * noncausal_parseval_orthogonality(z_c[:, :obj_dim], ync_c)
        else:
            l_orth = torch.zeros((), device=dev)
        # v3 Unsupervised Dormant-Object Stasis (ZERO collider bias: freezes z_obj when y_obj is stationary while arm moves!)
        if use_disent_stasis and obj_dim > 0 and yobj_g is not None:
            yo_seq = yobj_g[ew, tw + off_o]
            dy_o2 = (yo_seq[:, 1:] - yo_seq[:, :-1]).pow(2).mean(-1)
            w_dorm = torch.exp(-dy_o2 / 0.08) * wc_w
            dz_o_cl = (z_seq[:, 1:, :obj_dim] - z_seq[:, :-1, :obj_dim]).pow(2).mean(-1)
            l_disent = (w_dorm.detach() * dz_o_cl).sum() / (w_dorm.sum() + 1e-6)
        else:
            l_disent = torch.zeros((), device=dev)
        # v3 Training-only nonlinear aux_topo_obj(z_obj_clean) -> y_obj (clean frames only so it never fights l_cons!)
        if aux_topo_obj is not None and yobj_g is not None and aobj_g is not None:
            yo_cl = torch.cat([yo_w, yo_i], 0)
            l_topo_o = (aobj_g.unsqueeze(0) * (aux_topo_obj(z_c[:, :obj_dim]) - yo_cl).pow(2)).mean()
        else:
            l_topo_o = torch.zeros((), device=dev)
        bg_m = (att_cat * bg_cat.float().unsqueeze(1)).sum(-1)
        l_bg = (bg_m.pow(2).mean() + 0.50 * bg_m.mean()) if use_bg_attn_supp else torch.zeros((), device=dev)
        # v3 Foreground-mass-weighted query decorrelation (ONLY when obj_dim > 0, with detached m_q so queries NEVER flee into null-sink!)
        if obj_dim > 0:
            m_q = att_cat.sum(-1).detach()
            a_u = att_cat / (torch.linalg.norm(att_cat, dim=-1, keepdim=True) + 1e-6)
            cos2_q = torch.bmm(a_u, a_u.transpose(1, 2)).pow(2) * off_q_mask
            l_qdec = ((m_q.unsqueeze(2) * m_q.unsqueeze(1)) * cos2_q).sum() / float(att_cat.shape[0] * n_queries * max(1, n_queries - 1))
        else:
            l_qdec = torch.zeros((), device=dev)
        if use_aux_inv and aux_inv1 is not None and aux_inv3 is not None:
            l_inv = 0.45 * _seq_inv_loss(z_seq, a_w, wc_w) + 0.55 * _seq_inv_loss(z_seq_a if z_seq_a is not None else z_seq, a_w, wc_w)
        else:
            l_inv = torch.zeros((), device=dev)
        if res_dim > 0:
            z_res = z_cat[:, geo_dim:]
            l_res = 0.45 * svreg_loss(z_res / res_rms, gamma=1.00, num_proj=128) + 0.35 * F.mse_loss(torch.sqrt(z_res.var(0, unbiased=False) + 1e-6), torch.full((res_dim,), res_rms, device=dev))
            if aux_pred_res is not None:
                lpr, lpsr, lstr = _rollout_pred_losses(aux_pred_res, z_seq[:, :, geo_dim:] / res_rms, a_w, wc_w, gen)
                l_res = l_res + 0.85 * (lpr + lpsr + 0.20 * lstr)
        else:
            l_res = torch.zeros((), device=dev)
        loss_e = (
            4.40 * d_mse + l_amp + 3.60 * dz1 + 2.10 * dz3 + lambda_cons * l_cons + l_orth
            + 1.80 * l_disent + 0.65 * l_topo_o + 0.08 * l_qdec
            + lambda_bg_attn * l_bg + lambda_id * l_inv + l_res + 0.12 * svreg_loss(h_cat, 0.50, 128)
        )

        lp_val = 0.0
        if opt_p is not None:
            lp, lps, lst = _rollout_pred_losses(pred, z_seq.detach(), a_w, wc_w, gen, obj_dim=obj_dim, w_obj_seq=wo_w)
            total, lp_val = loss_e + lp + lps + 0.25 * lst, float(lp)
        else:
            total = loss_e
        total.backward()
        torch.nn.utils.clip_grad_norm_(enc_params, 5.0)
        if opt_p is not None:
            torch.nn.utils.clip_grad_norm_(pred.parameters(), 5.0)
            opt_p.step(); assert sch_p is not None; sch_p.step()
        opt_e.step(); sch_e.step()
        if step >= n_steps - tail:
            stats["s2b_distill_mse"] += float(d_mse) / tail; stats["s2b_cons"] += float(l_cons) / tail
            stats["s2b_orth"] += float(l_orth) / tail; stats["s2b_bg_attn_mass"] += float(bg_m.mean()) / tail
            stats["s2b_inv"] += float(l_inv) / tail; stats["s2b_pred"] += lp_val / tail
            stats["s2b_disent"] += float(l_disent) / tail; stats["s2b_topo_obj"] += float(l_topo_o) / tail

    # STRICT INTEGRITY RULE #5: Explicitly delete ALL training-only Stage-2B auxiliary heads before eval!
    del aux_inv1, aux_inv3, aux_tr_emb, aux_act_emb, aux_pred_res, aux_topo_obj, aux_mods, enc_params
    if any(isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)) for m in enc.modules()):
        enc.train()
        with torch.no_grad():
            for _ in range(10):
                ei, ti = torch.randint(0, n_eps, (512,), generator=gen, device=dev), torch.randint(0, t_p1, (512,), generator=gen, device=dev)
                with torch.amp.autocast("cuda", enabled=dev.type == "cuda", dtype=torch.bfloat16):
                    _ = enc(tok_g[ei, ti])
    enc.eval()
    if pred_extra_steps > 0:
        # Optional diagnostic predictor-only co-adaptation on strictly frozen encoder latents (default 0 -> untouched v3.1!)
        with torch.no_grad():
            tok_f = tok_g.reshape(-1, 256, d_in)
            z_all_l = []
            for s0 in range(0, tok_f.shape[0], 512):
                with torch.amp.autocast("cuda", enabled=dev.type == "cuda", dtype=torch.bfloat16):
                    z_all_l.append(enc(tok_f[s0 : s0 + 512])[0].float())
            z_frozen_ep = torch.cat(z_all_l, 0).reshape(n_eps, t_p1, latent_dim).contiguous()
        for p in pred.parameters():
            p.requires_grad_(True)
        pred.train()
        opt_px = torch.optim.AdamW(pred.parameters(), lr=lr * 0.5, weight_decay=1e-4)
        sch_px = torch.optim.lr_scheduler.CosineAnnealingLR(opt_px, T_max=pred_extra_steps, eta_min=lr * 0.05)
        for _ in range(pred_extra_steps):
            opt_px.zero_grad(set_to_none=True)
            ew = torch.randint(0, n_eps, (64, 1), generator=gen, device=dev)
            tw = torch.randint(0, max_t0, (64, 1), generator=gen, device=dev)
            lp, lps, lst = _rollout_pred_losses(pred, z_frozen_ep[ew, tw + off_o], act_g[ew, tw + off_a], wc_g[ew, tw + off_a], gen, obj_dim=obj_dim, w_obj_seq=None if wo_g is None else wo_g[ew, tw + off_a])
            (lp + lps + 0.25 * lst).backward()
            torch.nn.utils.clip_grad_norm_(pred.parameters(), 5.0)
            opt_px.step(); sch_px.step()
        del z_frozen_ep, opt_px, sch_px
    model.eval()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    frames_per_step = (2 * b_win * w_win + 2 * n_iid + (n_loc if use_orth_noise else 0)) if do_aug else (b_win * w_win + n_iid)
    s2b_frames = int(n_steps * frames_per_step)
    stats["n_steps"] = int(n_steps)
    stats["obj_dim"] = obj_dim
    stats["k_nc_s2b"] = k_nc_s2b
    stats["s2b_encoder_frames"] = s2b_frames
    stats["total_encoder_frames"] = s2b_frames
    stats["pred_steps_trained"] = int((n_steps - unfreeze) + pred_extra_steps)
    stats["stage2b_time_sec"] = round(time.perf_counter() - t0, 3)
    stats.update(model.param_summary())
    return model, stats


def train_vit_fcg_jepa(
    dataset: Dict[str, Any], seed: int = 0, s2a_steps: int = 1100, s2b_steps: int = 1400,
    geo_dim: int = 52, s1_kwargs: Optional[Dict[str, Any]] = None, s2a_kwargs: Optional[Dict[str, Any]] = None,
    device: str | torch.device = "cuda", **s2b_kwargs: Any,
) -> Tuple[JEPA3DWorldModel, Dict[str, Any]]:
    """Train full 3-stage ViT-FCG-JEPA v3.1 and explicitly delete ALL Stage-1, Stage-2A, and Stage-2B auxiliaries."""
    tok_ep, act_ep, _, _ = reshape_dataset_episodes(dataset)
    s1 = run_stage1_vit_causal_discovery(tok_ep, act_ep, seed=seed, device=device, **(s1_kwargs or {}))
    s1_diag = dict(s1.diagnostics)
    z_geo, pred_2a, st_2a = train_stage2a_geodesic_3d(s1, act_ep, seed=seed, n_steps=s2a_steps, latent_dim=geo_dim, device=device, **(s2a_kwargs or {}))
    obj_dim = int(st_2a.get("obj_dim", 0))
    model, st_2b = train_stage2b_vit_amortization(tok_ep, act_ep, s1, z_geo, pred_2a, seed=seed, n_steps=s2b_steps, latent_dim=64, obj_dim=obj_dim, device=device, **s2b_kwargs)
    del s1, z_geo, pred_2a
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    tot_t = round(s1_diag["stage1_sec"] + st_2a["stage2a_time_sec"] + st_2b["stage2b_time_sec"], 3)
    s11_f = int(s1_diag.get("s11_vib_encoder_frames", 0))
    s2b_f = int(st_2b.get("s2b_encoder_frames", 0))
    return model, {
        **s1_diag, **st_2a, **st_2b,
        "s11_vib_encoder_frames": s11_f,
        "s2b_encoder_frames": s2b_f,
        "total_true_encoder_frames": int(s11_f + s2b_f),
        "total_train_sec": tot_t, "train_time_sec": tot_t, "auxiliaries_deleted": True,
    }
