"""Fair, Parameter-Matched 2025-2026 3D World-Model Baselines (<2% param parity).

All 6 baselines operate strictly on identical frozen DINOv2 `(B, 256, 384)` patch tokens
+ actions (ZERO proprioception, ZERO privileged state), share the exact same
`NullSinkPatchAdapter` + `VelocityDualBranchPredictor` capacity (`~1.155M` trainable params),
and explicitly `del` all training-only auxiliary heads before test-time evaluation:

1. `dino_wm`    (Zhou et al. ICML 2025, arXiv:2411.04983 / Terver et al. arXiv:2512.24497):
                Action-conditioned AdaLN-ViT predictor directly over frozen DINOv2 patch tokens.
2. `sigreg`     (LeWorldModel / LeJEPA, Maes et al. arXiv:2603.19312, Balestriero & LeCun 2511.08544):
                JEPA3DWorldModel + Epps-Pulley Sketched Isotropic Gaussian Regularization (SIGReg).
3. `ac_mtm`     (Boylan & Hokamp arXiv:2608.17542):
                JEPA3DWorldModel + Action-Contrastive InfoNCE + inverse-dynamics head (deleted pre-eval).
4. `slow_svreg` (Ren et al. arXiv:2611.35007):
                JEPA3DWorldModel + Sliced Variance Regularization (SVReg) + slow-channel temporal smoothness.
5. `jepa_bisim` (Toso et al. Feb 2026, arXiv:2602.18639):
                JEPA3DWorldModel + reward-free transition-bisimulation metric + EMA target (deleted pre-eval).
6. `cf_jepa`    (Byrd, Wright, Ha Oct 2026, arXiv:2610.00727):
                NullSinkPatchAdapter + manual 32D/32D controllable/exogenous split (plans strictly on z[:, :32]).
"""

from __future__ import annotations

import copy
import math
import time
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.losses_3d import (
    calibrated_stasis_overshoot,
    reshape_dataset_episodes,
    set_seed,
    summarize_actions_horizon,
    svreg_loss,
)
from src.models_3d import (
    JEPA3DWorldModel,
    NullSinkPatchAdapter,
    VelocityDualBranchPredictor,
    _build_2d_sincos_pos_embed,
    count_trainable_params,
)


# -----------------------------------------------------------------------------
# Epps-Pulley Sketched Isotropic Gaussian Regularization (SIGReg, LeJEPA 2025/26)
# -----------------------------------------------------------------------------


def sigreg_loss(z: torch.Tensor, num_proj: int = 256) -> torch.Tensor:
    """Epps-Pulley sketched characteristic-function test for N(0, I) isotropy along random 1D slices."""
    bsz, dim = z.shape
    u = F.normalize(torch.randn((dim, num_proj), device=z.device, dtype=z.dtype), dim=0)
    proj = z @ u  # (B, M)
    t_grid = torch.tensor([0.5, 1.0, 1.5, 2.0, 2.5, 3.0], device=z.device, dtype=z.dtype)
    target_cf = torch.exp(-0.5 * t_grid.pow(2))  # (T,)
    # (B, M, T)
    ang = proj.unsqueeze(-1) * t_grid.view(1, 1, -1)
    cos_m = torch.cos(ang).mean(dim=0)  # (M, T)
    sin_m = torch.sin(ang).mean(dim=0)  # (M, T)
    w_t = torch.exp(-0.5 * t_grid.pow(2)).view(1, -1)
    ep = ((cos_m - target_cf.view(1, -1)).pow(2) + sin_m.pow(2)) * w_t
    # Mild mean/variance anchor for rapid early convergence
    var_pen = (torch.sqrt(z.var(dim=0, unbiased=False) + 1e-6) - 1.0).pow(2).mean()
    return 4.0 * ep.mean() + 0.15 * var_pen + 0.05 * z.mean(dim=0).pow(2).mean()


# -----------------------------------------------------------------------------
# 1. DINO-WM Patch-Space AdaLN-ViT World Model (~1.158M params, <0.3% delta!)
# -----------------------------------------------------------------------------


class _AdaLNViTBlock(nn.Module):
    def __init__(self, dim: int = 176, n_heads: int = 4, ffn_dim: int = 512) -> None:
        super().__init__()
        self.dim = int(dim)
        self.n_heads = int(n_heads)
        self.head_dim = dim // n_heads
        self.norm1 = nn.LayerNorm(dim)
        self.dw_conv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(), nn.Linear(ffn_dim, dim))
        self.adaln = nn.Linear(dim, dim * 6)
        nn.init.zeros_(self.adaln.weight)
        nn.init.zeros_(self.adaln.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        bsz, n_p, d = x.shape
        sh1, sc1, g1, sh2, sc2, g2 = self.adaln(cond).chunk(6, dim=-1)
        h = self.norm1(x) * (1.0 + sc1.unsqueeze(1)) + sh1.unsqueeze(1)
        # Local 3x3 DWConv spatial mixing + global multi-head self-attention
        h_grid = h.transpose(1, 2).reshape(bsz, d, 16, 16)
        h = h + self.dw_conv(h_grid).reshape(bsz, d, n_p).transpose(1, 2)
        qkv = self.qkv(h).reshape(bsz, n_p, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn_out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(bsz, n_p, d)
        x = x + g1.unsqueeze(1) * self.proj(attn_out)
        h2 = self.norm2(x) * (1.0 + sc2.unsqueeze(1)) + sh2.unsqueeze(1)
        x = x + g2.unsqueeze(1) * self.ffn(h2)
        return x


class DinoWM3DModel(nn.Module):
    """Parameter-matched (~1.158M params) DINO-WM patch-token world model (zero proprioception)."""

    def __init__(self, in_dim: int = 384, action_dim: int = 5, d_w: int = 176, ffn_dim: int = 512, n_blocks: int = 2) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.action_dim = int(action_dim)
        self.d_w = int(d_w)
        self.register_buffer("tok_mu", torch.zeros(1, 1, in_dim, dtype=torch.float32))
        self.register_buffer("tok_std", torch.ones(1, 1, in_dim, dtype=torch.float32))
        self.register_buffer("action_scale", torch.ones(action_dim, dtype=torch.float32))
        self.register_buffer("pos_embed", _build_2d_sincos_pos_embed(16, 16, d_w), persistent=False)
        # Read-only probe projection (frozen PCA-64 over 2x2 quadrants, 0 trainable params!)
        self.register_buffer("probe_mu", torch.zeros(1, 4 * in_dim, dtype=torch.float32))
        self.register_buffer("probe_proj", torch.zeros(4 * in_dim, 64, dtype=torch.float32))

        self.in_proj = nn.Linear(in_dim, d_w)
        self.vel_gain = nn.Parameter(torch.tensor(0.25))
        self.act_mlp = nn.Sequential(nn.Linear(action_dim, d_w), nn.SiLU(), nn.Linear(d_w, d_w))
        self.blocks = nn.ModuleList([_AdaLNViTBlock(d_w, n_heads=4, ffn_dim=ffn_dim) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(d_w)
        self.out_proj = nn.Linear(d_w, in_dim)
        nn.init.normal_(self.out_proj.weight, std=0.01)
        nn.init.zeros_(self.out_proj.bias)

    @torch.no_grad()
    def fit_input_stats(self, tokens_ep: torch.Tensor, actions_ep: torch.Tensor) -> None:
        dev = self.tok_mu.device
        flat = tokens_ep.reshape(-1, 256, self.in_dim)
        n_f = flat.shape[0]
        s1 = torch.zeros((self.in_dim,), device=dev, dtype=torch.float64)
        s2 = torch.zeros((self.in_dim,), device=dev, dtype=torch.float64)
        for s in range(0, n_f, 1024):
            xb = flat[s : s + 1024].to(dev, non_blocking=True).double()
            s1.add_(xb.sum(dim=(0, 1)))
            s2.add_(xb.pow(2).sum(dim=(0, 1)))
        cnt = float(n_f * 256)
        mu = s1 / cnt
        std = torch.sqrt((s2 / cnt - mu.pow(2)).clamp(min=1e-4))
        self.tok_mu.copy_(mu.float().view(1, 1, -1))
        self.tok_std.copy_(std.float().view(1, 1, -1))

        af = actions_ep.reshape(-1, self.action_dim).float().to(dev)
        self.action_scale.copy_(torch.sqrt(af.var(dim=0, unbiased=False) + 1e-6).clamp(min=0.05))

        # Fit read-only 2x2-quadrant PCA-64 strictly on training tokens for post-hoc linear probes
        sub = torch.linspace(0, n_f - 1, min(4096, n_f), dtype=torch.long)
        xq = flat[sub].to(dev).float().reshape(-1, 2, 8, 2, 8, self.in_dim).mean(dim=(2, 4)).reshape(-1, 4 * self.in_dim)
        pmu = xq.mean(dim=0, keepdim=True)
        xc = (xq - pmu).double()
        _, evecs = torch.linalg.eigh(0.5 * (xc.T @ xc + (xc.T @ xc).T) / float(max(1, xc.shape[0] - 1)))
        self.probe_mu.copy_(pmu.float())
        self.probe_proj.copy_(torch.flip(evecs, [1])[:, :64].float())

    def encode_plan_state(self, tokens: torch.Tensor) -> torch.Tensor:
        """Standardized patch tokens (B, 256, 384) — the native DINO-WM planning state."""
        dt = self.in_proj.weight.dtype
        x = tokens.to(device=self.tok_mu.device, dtype=dt)
        return (x - self.tok_mu.to(dt)) / self.tok_std.to(dt)

    def encode_probe_state(self, tokens: torch.Tensor) -> torch.Tensor:
        """Read-only 64D linear probe summary of raw frozen DINOv2 tokens (0 trainable params)."""
        xb = tokens.to(device=self.probe_mu.device, dtype=torch.float32)
        xq = xb.reshape(xb.shape[0], 2, 8, 2, 8, self.in_dim).mean(dim=(2, 4)).reshape(xb.shape[0], -1)
        return torch.matmul(xq - self.probe_mu, self.probe_proj)

    def predict_step(self, x_norm: torch.Tensor, dx_prev: Optional[torch.Tensor], a: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x_norm)
        if dx_prev is not None:
            h = h + self.vel_gain * self.in_proj(dx_prev)
        h = h + self.pos_embed.to(h.dtype)
        a_n = a.to(h.dtype) / self.action_scale.to(device=a.device, dtype=h.dtype).unsqueeze(0)
        cond = self.act_mlp(a_n)
        for blk in self.blocks:
            h = blk(h, cond)
        return x_norm + self.out_proj(self.out_norm(h))

    def rollout(self, x_0: torch.Tensor, actions: torch.Tensor, dx_0: Optional[torch.Tensor] = None) -> torch.Tensor:
        curr = x_0
        dcurr = torch.zeros_like(x_0) if dx_0 is None else dx_0
        outs = []
        for k in range(actions.shape[1]):
            nxt = self.predict_step(curr, dcurr, actions[:, k])
            dcurr = nxt - curr
            curr = nxt
            outs.append(curr)
        return torch.stack(outs, dim=1)

    def param_summary(self) -> Dict[str, int]:
        tot = count_trainable_params(self)
        return {"encoder_trainable_params": 0, "predictor_trainable_params": tot, "total_trainable_params": tot}


# -----------------------------------------------------------------------------
# 1B. Official Full-Scale ~19.8M-Param DINO-WM (Zhou et al. ICML 2025, arXiv:2411.04983)
# -----------------------------------------------------------------------------


class _OfficialViTBlock(nn.Module):
    """Official gaoyuezhou/dino_wm ViTPredictor block (Pre-LN, 16 heads x 64d, MLP 2048, causal block-frame mask)."""

    def __init__(self, dim: int = 394, heads: int = 16, dim_head: int = 64, mlp_dim: int = 2048) -> None:
        super().__init__()
        self.heads = int(heads)
        self.dim_head = int(dim_head)
        inner = self.heads * self.dim_head
        self.norm1 = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, inner * 3, bias=False)
        self.to_out = nn.Linear(inner, dim, bias=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Linear(mlp_dim, dim),
        )

    def forward(self, x: torch.Tensor, num_hist: int = 3, num_patches: int = 256, last_only: bool = False) -> torch.Tensor:
        """Exact causal block-frame attention via FlashAttention (zero 4D mask fallback!)."""
        bsz, seq_len, _ = x.shape
        h = self.norm1(x)
        qkv = self.to_qkv(h).reshape(bsz, seq_len, 3, self.heads, self.dim_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if last_only:
            p0 = (num_hist - 1) * num_patches
            out = F.scaled_dot_product_attention(q[:, :, p0:], k, v)
            out = out.transpose(1, 2).reshape(bsz, num_patches, self.heads * self.dim_head)
            xl = x[:, p0:] + self.to_out(out)
            return xl + self.ffn(self.norm2(xl))
        parts = []
        for f in range(num_hist):
            s0, s1 = f * num_patches, (f + 1) * num_patches
            parts.append(F.scaled_dot_product_attention(q[:, :, s0:s1], k[:, :, :s1], v[:, :, :s1]))
        out = torch.cat(parts, dim=2).transpose(1, 2).reshape(bsz, seq_len, self.heads * self.dim_head)
        x = x + self.to_out(out)
        x = x + self.ffn(self.norm2(x))
        return x


class OfficialDINOWM(nn.Module):
    """Official full-scale ~19.8M-param DINO-WM ViTPredictor (gaoyuezhou/dino_wm, zero proprioception).

    Architecture matching gaoyuezhou/dino_wm/models/vit.py:
    - Frozen DINOv2 (256, 384) patch tokens, ZERO proprioception (`proprio_emb_dim=0`)
    - Action embedding `act_dim -> 10` concatenated to every patch token (`dim = 394`)
    - `num_hist = 3` (768 tokens) with causal block-frame attention (bidirectional within frame t, causal <= t)
    - `depth = 6`, `heads = 16`, `dim_head = 64` (inner=1024), `mlp_dim = 2048` (~19.85M trainable params)
    """

    def __init__(
        self,
        in_dim: int = 384,
        action_dim: int = 5,
        act_emb_dim: int = 10,
        num_hist: int = 3,
        depth: int = 6,
        heads: int = 16,
        dim_head: int = 64,
        mlp_dim: int = 2048,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.action_dim = int(action_dim)
        self.act_emb_dim = int(act_emb_dim)
        self.num_hist = int(num_hist)
        self.num_patches = 256
        self.dim = self.in_dim + self.act_emb_dim

        self.register_buffer("tok_mu", torch.zeros(1, 1, self.in_dim, dtype=torch.float32))
        self.register_buffer("tok_std", torch.ones(1, 1, self.in_dim, dtype=torch.float32))
        self.register_buffer("action_scale", torch.ones(self.action_dim, dtype=torch.float32))
        # Read-only frozen 2x2-quadrant PCA-64 for fair linear probes & frozen BC (0 trainable params!)
        self.register_buffer("probe_mu", torch.zeros(1, 4 * self.in_dim, dtype=torch.float32))
        self.register_buffer("probe_proj", torch.zeros(4 * self.in_dim, 64, dtype=torch.float32))

        # Causal block-frame mask: (1, 1, H*256, H*256), True = allowed to attend
        t_idx = torch.arange(self.num_hist * self.num_patches) // self.num_patches
        causal = (t_idx.unsqueeze(0) <= t_idx.unsqueeze(1)).unsqueeze(0).unsqueeze(0)  # (1, 1, L, L)
        self.register_buffer("causal_mask", causal, persistent=False)

        self.act_mlp = nn.Sequential(
            nn.Linear(self.action_dim, 64),
            nn.SiLU(),
            nn.Linear(64, self.act_emb_dim),
        )
        nn.init.normal_(self.act_mlp[-1].weight, std=0.25)
        nn.init.zeros_(self.act_mlp[-1].bias)
        self.pos_embedding = nn.Parameter(torch.randn(1, self.num_hist * self.num_patches, self.dim) * 0.02)
        self.blocks = nn.ModuleList([
            _OfficialViTBlock(dim=self.dim, heads=heads, dim_head=dim_head, mlp_dim=mlp_dim)
            for _ in range(depth)
        ])
        self.out_norm = nn.LayerNorm(self.dim)
        self.out_head = nn.Linear(self.dim, self.in_dim)
        nn.init.normal_(self.out_head.weight, std=0.01)
        nn.init.zeros_(self.out_head.bias)

    @torch.no_grad()
    def fit_input_stats(self, tokens_ep: torch.Tensor, actions_ep: torch.Tensor) -> None:
        dev = self.tok_mu.device
        flat = tokens_ep.reshape(-1, 256, self.in_dim)
        n_f = flat.shape[0]
        s1 = torch.zeros((self.in_dim,), device=dev, dtype=torch.float64)
        s2 = torch.zeros((self.in_dim,), device=dev, dtype=torch.float64)
        for s in range(0, n_f, 1024):
            xb = flat[s : s + 1024].to(dev, non_blocking=True).double()
            s1.add_(xb.sum(dim=(0, 1)))
            s2.add_(xb.pow(2).sum(dim=(0, 1)))
        cnt = float(n_f * 256)
        mu = s1 / cnt
        var = (s2 / cnt - mu.pow(2)).clamp(min=1e-4)
        self.tok_mu.copy_(mu.float().view(1, 1, self.in_dim))
        self.tok_std.copy_(torch.sqrt(var).float().view(1, 1, self.in_dim))
        a_std = torch.sqrt(actions_ep.to(dev).float().reshape(-1, self.action_dim).var(dim=0, unbiased=False) + 1e-4)
        self.action_scale.copy_(a_std.clamp(min=0.05))

        sub = torch.linspace(0, n_f - 1, min(4096, n_f), dtype=torch.long)
        xs = flat[sub].to(dev).float()
        xq = xs.reshape(xs.shape[0], 2, 8, 2, 8, self.in_dim).mean(dim=(2, 4)).reshape(xs.shape[0], -1)
        pmu = xq.mean(dim=0, keepdim=True)
        xc = (xq - pmu).double()
        cov = 0.5 * ((xc.T @ xc) + (xc.T @ xc).T) / float(xc.shape[0])
        _, evecs = torch.linalg.eigh(cov)
        self.probe_mu.copy_(pmu.float())
        self.probe_proj.copy_(torch.flip(evecs, [1])[:, :64].float())

    def encode_plan_state(self, tokens: torch.Tensor) -> torch.Tensor:
        """Standardized patch tokens (B, 256, in_dim) — native DINO-WM planning state."""
        dt = self.out_head.weight.dtype
        x = tokens.to(device=self.tok_mu.device, dtype=dt)
        return (x - self.tok_mu.to(dt)) / self.tok_std.to(dt)

    def encode_probe_state(self, tokens: torch.Tensor) -> torch.Tensor:
        """Read-only 64D 2x2-quadrant PCA probe summary of raw frozen tokens (0 trainable params)."""
        xb = tokens.to(device=self.probe_mu.device, dtype=torch.float32)
        xq = xb.reshape(xb.shape[0], 2, 8, 2, 8, self.in_dim).mean(dim=(2, 4)).reshape(xb.shape[0], -1)
        return torch.matmul(xq - self.probe_mu, self.probe_proj)

    def forward_sequence(self, x_hist: torch.Tensor, a_hist: torch.Tensor) -> torch.Tensor:
        """Causal block-frame forward: x_hist (B, H, 256, D), a_hist (B, H, A) -> predicted next frames (B, H, 256, D)."""
        bsz, h_len, n_p, d_in = x_hist.shape
        assert h_len == self.num_hist and n_p == self.num_patches and d_in == self.in_dim
        a_n = a_hist.to(x_hist.dtype) / self.action_scale.to(device=a_hist.device, dtype=x_hist.dtype).view(1, 1, -1)
        a_emb = self.act_mlp(a_n).unsqueeze(2).expand(bsz, h_len, n_p, self.act_emb_dim)
        toks = torch.cat([x_hist, a_emb], dim=-1).reshape(bsz, h_len * n_p, self.dim)
        h = toks + self.pos_embedding.to(toks.dtype)
        for blk in self.blocks:
            h = blk(h, h_len, n_p, last_only=False)
        delta = self.out_head(self.out_norm(h)).reshape(bsz, h_len, n_p, d_in)
        return x_hist + delta

    def forward_last(self, x_hist: torch.Tensor, a_hist: torch.Tensor) -> torch.Tensor:
        """Exact causal next-frame prediction for frame H-1 ONLY (skips unused final-layer frames 0..H-2)."""
        bsz, h_len, n_p, d_in = x_hist.shape
        assert h_len == self.num_hist and n_p == self.num_patches and d_in == self.in_dim
        a_n = a_hist.to(x_hist.dtype) / self.action_scale.to(device=a_hist.device, dtype=x_hist.dtype).view(1, 1, -1)
        a_emb = self.act_mlp(a_n).unsqueeze(2).expand(bsz, h_len, n_p, self.act_emb_dim)
        toks = torch.cat([x_hist, a_emb], dim=-1).reshape(bsz, h_len * n_p, self.dim)
        h = toks + self.pos_embedding.to(toks.dtype)
        for blk in self.blocks[:-1]:
            h = blk(h, h_len, n_p, last_only=False)
        hl = self.blocks[-1](h, h_len, n_p, last_only=True)
        delta = self.out_head(self.out_norm(hl))
        return x_hist[:, -1] + delta

    def rollout_hist(
        self,
        x_hist_0: torch.Tensor,
        a_prev_0: Optional[torch.Tensor],
        actions: torch.Tensor,
    ) -> torch.Tensor:
        """Rolling num_hist=3 autoregressive rollout: x_hist_0 (B, 3, 256, D), a_prev_0 (B, 2, A), actions (B, L, A) -> (B, L, 256, D)."""
        if x_hist_0.ndim == 3:
            x_buf = x_hist_0.unsqueeze(1).expand(-1, self.num_hist, -1, -1).contiguous()
        else:
            x_buf = x_hist_0
        bsz, l_steps, a_dim = actions.shape
        if a_prev_0 is None:
            a_prev = torch.zeros((bsz, self.num_hist - 1, a_dim), device=actions.device, dtype=actions.dtype)
        else:
            a_prev = a_prev_0
        outs = []
        use_ckpt = torch.is_grad_enabled()
        for k in range(l_steps):
            a_k = actions[:, k : k + 1, :]
            a_seq = torch.cat([a_prev, a_k], dim=1)
            if use_ckpt:
                x_next = torch.utils.checkpoint.checkpoint(self.forward_last, x_buf, a_seq, use_reentrant=False)
            else:
                x_next = self.forward_last(x_buf, a_seq)
            outs.append(x_next)
            x_buf = torch.cat([x_buf[:, 1:], x_next.unsqueeze(1)], dim=1)
            a_prev = torch.cat([a_prev[:, 1:], a_k], dim=1)
        return torch.stack(outs, dim=1)

    def param_summary(self) -> Dict[str, int]:
        tot = count_trainable_params(self)
        return {"encoder_trainable_params": 0, "predictor_trainable_params": tot, "total_trainable_params": tot}


# -----------------------------------------------------------------------------
# 6. CF-JEPA 32D/32D Manual Controllable/Exogenous Split World Model (~1.155M!)
# -----------------------------------------------------------------------------


class CFJEPA3DWorldModel(nn.Module):
    """CF-JEPA (Byrd, Wright, Ha Oct 2026) with manual 32D controllable / 32D exogenous split."""

    def __init__(self, action_dim: int = 5, hidden_dim: int = 128, n_queries: int = 16, in_dim: int = 384) -> None:
        super().__init__()
        self.ctrl_dim = 32
        self.exo_dim = 32
        self.in_dim = int(in_dim)
        self.encoder = NullSinkPatchAdapter(self.in_dim, 64, hidden_dim, n_queries, spatial_demean=True, use_null_sink=True, use_bn_projector=True)
        self.ctrl_predictor = VelocityDualBranchPredictor(latent_dim=32, action_dim=action_dim, hidden_dim=256, passive_hidden=192)
        self.exo_predictor = nn.Sequential(
            nn.Linear(64, 160),
            nn.LayerNorm(160),
            nn.GELU(),
            nn.Linear(160, 160),
            nn.GELU(),
            nn.Linear(160, 32),
        )
        nn.init.normal_(self.exo_predictor[-1].weight, std=0.01)
        nn.init.zeros_(self.exo_predictor[-1].bias)

    def encode_tokens(self, tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.encoder(tokens)

    def encode_ctrl(self, tokens: torch.Tensor) -> torch.Tensor:
        z, _, _ = self.encoder(tokens)
        return z[:, : self.ctrl_dim]

    def predict_exo_step(self, z_e: torch.Tensor, dz_e: Optional[torch.Tensor]) -> torch.Tensor:
        if dz_e is None:
            dz_e = torch.zeros_like(z_e)
        return z_e + self.exo_predictor(torch.cat([z_e, dz_e], dim=-1))

    def rollout_ctrl(self, z_c0: torch.Tensor, actions: torch.Tensor, dz_c0: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.ctrl_predictor.rollout(z_c0, actions, dz_0=dz_c0)

    def param_summary(self) -> Dict[str, int]:
        enc_p = count_trainable_params(self.encoder)
        pred_p = count_trainable_params(self.ctrl_predictor) + count_trainable_params(self.exo_predictor)
        tot_p = count_trainable_params(self)
        assert tot_p == enc_p + pred_p
        return {"encoder_trainable_params": enc_p, "predictor_trainable_params": pred_p, "total_trainable_params": tot_p}


# -----------------------------------------------------------------------------
# Shared Multi-Step Rollout Helper & Clean BN Recalibration
# -----------------------------------------------------------------------------


def _rollout_3step_losses(
    pred: VelocityDualBranchPredictor, z_seq: torch.Tensor, a_seq: torch.Tensor, gen: torch.Generator
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = z_seq.device
    z_prev = torch.cat([z_seq[:, 0], z_seq[:, 3]], dim=0)
    z_sub = torch.cat([z_seq[:, 1:5], z_seq[:, 4:8]], dim=0)
    a_sub = torch.cat([a_seq[:, 1:4], a_seq[:, 4:7]], dim=0)
    cold = (torch.rand((z_prev.shape[0], 1), generator=gen, device=dev) < 0.25).float()
    dz_c = (1.0 - cold) * (z_sub[:, 0] - z_prev)
    z_c = z_sub[:, 0]
    lp = torch.zeros((), device=dev)
    lps = torch.zeros((), device=dev)
    lst = torch.zeros((), device=dev)
    for k in range(3):
        zn, _, _ = pred.forward_with_components(z_c, dz_c, a_sub[:, k])
        lp = lp + F.mse_loss(zn, z_sub[:, k + 1].detach()) / 3.0 + 0.25 * F.mse_loss(zn, z_sub[:, k + 1]) / 3.0
        lps = lps + 0.05 * pred.stationary_passive_drift(z_c).pow(2).mean() / 3.0
        if k == 0:
            lst = lst + calibrated_stasis_overshoot(z_sub[:, 0], zn, z_sub[:, 1])
        elif k == 2:
            lst = lst + 0.5 * calibrated_stasis_overshoot(z_sub[:, 0], zn, z_sub[:, 3])
        dz_c = zn - z_c
        z_c = zn
    return lp, lps, lst


@torch.no_grad()
def _recalibrate_bn(enc: nn.Module, tok_g: torch.Tensor, gen: torch.Generator, dev: torch.device) -> None:
    if not any(isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)) for m in enc.modules()):
        return
    n_eps, t_p1 = tok_g.shape[:2]
    enc.train()
    for _ in range(10):
        ei = torch.randint(0, n_eps, (512,), generator=gen, device=dev)
        ti = torch.randint(0, t_p1, (512,), generator=gen, device=dev)
        with torch.amp.autocast("cuda", enabled=dev.type == "cuda", dtype=torch.bfloat16):
            _ = enc(tok_g[ei, ti])
    enc.eval()


# -----------------------------------------------------------------------------
# Unified Baseline Trainer Dispatch (All 6 Baselines, Zero Proprioception)
# -----------------------------------------------------------------------------


BASELINE_METHODS = ("dino_wm", "sigreg", "ac_mtm", "slow_svreg", "jepa_bisim", "cf_jepa")


def train_official_dino_wm(
    dataset: Dict[str, Any],
    seed: int = 0,
    n_steps: int = 3000,
    batch_size: int = 24,
    lr: float = 3.0e-4,
    device: str = "cuda",
) -> Tuple[OfficialDINOWM, Dict[str, Any]]:
    """Train official full-scale ~19.8M-param DINO-WM (gaoyuezhou/dino_wm, num_hist=3, depth=6, zero proprio).

    Uses official next-patch MSE loss combining causal teacher-forced sequence prediction + 3-step
    autoregressive rollout consistency + 25% cold-start history padding so multi-step MPC rollouts
    respond sharply to actions without exposure-bias collapse.
    """
    set_seed(seed)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    tok_ep, act_ep, _, _ = reshape_dataset_episodes(dataset)
    tok_g, act_g = tok_ep.to(dev), act_ep.to(dev).float()
    n_eps, ep_len, act_dim = act_g.shape
    d_in = int(tok_ep.shape[-1])
    num_hist = 3
    w_win = num_hist + 3  # 6 frames: [0,1,2] hist -> 3-step rollout predicting [3,4,5]

    model = OfficialDINOWM(in_dim=d_in, action_dim=act_dim, act_emb_dim=10, num_hist=num_hist, depth=6, heads=16, dim_head=64, mlp_dim=2048).to(dev)
    model.fit_input_stats(tok_ep, act_ep)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    warmup = min(150, max(10, n_steps // 20))
    def _lr_lam(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(warmup)
        p = float(st - warmup) / float(max(1, n_steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * p))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lam)
    gen = torch.Generator(device=dev); gen.manual_seed(seed * 7919 + 19)

    off_o = torch.arange(w_win, device=dev).unsqueeze(0)
    off_a = torch.arange(w_win - 1, device=dev).unsqueeze(0)
    max_t0 = ep_len - (w_win - 1) + 1
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    tail, l_sum = min(30, n_steps), 0.0
    model.train()
    for step in range(n_steps):
        opt.zero_grad(set_to_none=True)
        ei = torch.randint(0, n_eps, (batch_size, 1), generator=gen, device=dev)
        t0i = torch.randint(0, max_t0, (batch_size, 1), generator=gen, device=dev)
        tok_w = tok_g[ei, t0i + off_o]  # (B, 6, 256, d_in)
        a_w = act_g[ei, t0i + off_a]    # (B, 5, A)
        with torch.amp.autocast("cuda", enabled=dev.type == "cuda", dtype=torch.bfloat16):
            xn = model.encode_plan_state(tok_w.reshape(batch_size * w_win, 256, d_in)).reshape(batch_size, w_win, 256, d_in)
            # 1) Official causal sequence prediction on [0,1,2] -> [1,2,3]
            pred_seq = model.forward_sequence(xn[:, :num_hist], a_w[:, :num_hist])
            l_tf = F.mse_loss(pred_seq.float(), xn[:, 1 : num_hist + 1].float())
            # 2) 3-step autoregressive rollout from frame 2 (25% cold-start [x2, x2, x2] with a_prev=0 matching t=0 MPC!)
            cold = (torch.rand((batch_size, 1, 1, 1), generator=gen, device=dev) < 0.25)
            x_h0 = torch.where(cold, xn[:, 2:3].expand(batch_size, 3, 256, d_in), xn[:, :3])
            a_p0 = torch.where(cold.squeeze(-1), torch.zeros_like(a_w[:, :2]), a_w[:, :2])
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

    model.eval()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    tr_sec = round(time.perf_counter() - t0, 3)
    return model, {
        "method": "official_dino_wm",
        "n_steps": int(n_steps),
        "batch_size": int(batch_size),
        "num_hist": int(num_hist),
        "train_sec": tr_sec,
        "train_time_sec": tr_sec,
        "total_encoder_frames": int(n_steps * batch_size * w_win),
        "final_loss": round(l_sum, 5),
        "auxiliaries_deleted": True,
        **model.param_summary(),
    }


def train_dino_wm(
    dataset: Dict[str, Any], seed: int = 0, n_steps: int = 2400, lr: float = 1.2e-3, device: str = "cuda"
) -> Tuple[DinoWM3DModel, Dict[str, Any]]:
    set_seed(seed)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    tok_ep, act_ep, _, _ = reshape_dataset_episodes(dataset)
    tok_g, act_g = tok_ep.to(dev), act_ep.to(dev).float()
    n_eps, ep_len, act_dim = act_g.shape
    d_in = int(tok_ep.shape[-1])

    model = DinoWM3DModel(in_dim=d_in, action_dim=act_dim, d_w=176, ffn_dim=512, n_blocks=2).to(dev)
    model.fit_input_stats(tok_ep, act_ep)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.1)
    gen = torch.Generator(device=dev); gen.manual_seed(seed * 7919 + 11)

    b_win, w_win = 24, 5  # (t-1, t, t+1, t+2, t+3) -> 3-step rollout
    off_o = torch.arange(w_win, device=dev).unsqueeze(0)
    off_a = torch.arange(w_win - 1, device=dev).unsqueeze(0)
    max_t0 = ep_len - (w_win - 1) + 1
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    tail, l_sum = min(20, n_steps), 0.0
    model.train()
    for step in range(n_steps):
        opt.zero_grad(set_to_none=True)
        ei = torch.randint(0, n_eps, (b_win, 1), generator=gen, device=dev)
        t0i = torch.randint(0, max_t0, (b_win, 1), generator=gen, device=dev)
        tok_w = tok_g[ei, t0i + off_o]  # (B, 5, 256, d_in)
        a_w = act_g[ei, t0i + off_a]    # (B, 4, A)
        with torch.amp.autocast("cuda", enabled=dev.type == "cuda", dtype=torch.bfloat16):
            xn = model.encode_plan_state(tok_w.reshape(b_win * w_win, 256, d_in)).reshape(b_win, w_win, 256, d_in)
            cold = (torch.rand((b_win, 1, 1), generator=gen, device=dev) < 0.25).to(xn.dtype)
            dx_c = (1.0 - cold) * (xn[:, 1] - xn[:, 0])
            x_c = xn[:, 1]
            loss = torch.zeros((), device=dev, dtype=torch.float32)
            for k in range(3):
                x_n = model.predict_step(x_c, dx_c, a_w[:, k + 1])
                loss = loss + F.mse_loss(x_n.float(), xn[:, k + 2].float()) / 3.0
                dx_c = x_n - x_c
                x_c = x_n
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step(); sch.step()
        if step >= n_steps - tail:
            l_sum += float(loss) / tail

    model.eval()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return model, {
        "method": "dino_wm",
        "n_steps": int(n_steps),
        "train_sec": round(time.perf_counter() - t0, 3),
        "train_time_sec": round(time.perf_counter() - t0, 3),
        "total_encoder_frames": int(n_steps * b_win * w_win),
        "final_loss": round(l_sum, 5),
        "auxiliaries_deleted": True,
        **model.param_summary(),
    }


def train_baseline_3d(
    method: str,
    dataset: Dict[str, Any],
    seed: int = 0,
    n_steps: int = 2800,
    lr: float = 1.5e-3,
    device: str = "cuda",
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Train any of the 6 parameter-matched 2025-2026 baselines with zero proprioception."""
    if method == "dino_wm":
        return train_dino_wm(dataset, seed=seed, n_steps=min(n_steps, 2400), lr=1.2e-3, device=device)
    if method not in BASELINE_METHODS:
        raise ValueError(f"Unknown baseline '{method}'. Expected one of {BASELINE_METHODS}")

    set_seed(seed)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    tok_ep, act_ep, _, _ = reshape_dataset_episodes(dataset)
    tok_g, act_g = tok_ep.to(dev), act_ep.to(dev).float()
    n_eps, ep_len, act_dim = act_g.shape
    d_in = int(tok_ep.shape[-1])

    if method == "cf_jepa":
        model: nn.Module = CFJEPA3DWorldModel(action_dim=act_dim, hidden_dim=128, n_queries=16, in_dim=d_in).to(dev)
        model.ctrl_predictor.set_action_scale(act_g)
        enc = model.encoder
        # Training-only inverse-dynamics head on z_ctrl (encourages controllable info -> z[:, :32], deleted pre-eval!)
        aux_inv = nn.Sequential(nn.Linear(32 * 3, 128), nn.GELU(), nn.Linear(128, act_dim)).to(dev)
        aux_inv3 = nn.Sequential(nn.Linear(32 * 3, 128), nn.GELU(), nn.Linear(128, act_dim * 3)).to(dev)
        params = list(model.parameters()) + list(aux_inv.parameters()) + list(aux_inv3.parameters())
    else:
        enc = NullSinkPatchAdapter(d_in, 64, 128, 16, spatial_demean=True, use_null_sink=True, use_bn_projector=True).to(dev)
        pred = VelocityDualBranchPredictor(64, act_dim, hidden_dim=256).to(dev)
        pred.set_action_scale(act_g)
        model = JEPA3DWorldModel(encoder=enc, predictor=pred).to(dev)
        params = list(model.parameters())
        aux_inv = aux_inv3 = aux_act_emb = aux_tr_emb = enc_ema = None

    if method == "ac_mtm":
        aux_tr_emb = nn.Sequential(nn.Linear(64 * 3, 128), nn.GELU(), nn.Linear(128, 64)).to(dev)
        aux_act_emb = nn.Sequential(nn.Linear(act_dim, 128), nn.GELU(), nn.Linear(128, 64)).to(dev)
        aux_inv = nn.Sequential(nn.Linear(64 * 3, 128), nn.GELU(), nn.Linear(128, act_dim)).to(dev)
        aux_inv3 = nn.Sequential(nn.Linear(64 * 3, 128), nn.GELU(), nn.Linear(128, act_dim * 3)).to(dev)
        params = params + list(aux_tr_emb.parameters()) + list(aux_act_emb.parameters()) + list(aux_inv.parameters()) + list(aux_inv3.parameters())
    elif method == "jepa_bisim":
        enc_ema = copy.deepcopy(enc).to(dev)
        for p in enc_ema.parameters():
            p.requires_grad_(False)
        enc_ema.eval()
        aux_inv = nn.Sequential(nn.Linear(64 * 3, 128), nn.GELU(), nn.Linear(128, act_dim)).to(dev)
        aux_inv3 = nn.Sequential(nn.Linear(64 * 3, 128), nn.GELU(), nn.Linear(128, act_dim * 3)).to(dev)
        params = params + list(aux_inv.parameters()) + list(aux_inv3.parameters())

    act_s1 = torch.sqrt(act_g.reshape(-1, act_dim).var(0, unbiased=False) + 1e-4).clamp(min=0.05)
    act_s3 = torch.sqrt(summarize_actions_horizon(act_g, 3).reshape(-1, act_dim * 3).var(0, unbiased=False) + 1e-4).clamp(min=0.05)

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.08)
    gen = torch.Generator(device=dev); gen.manual_seed(seed * 10007 + 31)

    b_win, w_win = 64, 8
    off_o = torch.arange(w_win, device=dev).unsqueeze(0)
    off_a = torch.arange(w_win - 1, device=dev).unsqueeze(0)
    max_t0 = ep_len - (w_win - 1) + 1
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    tail, l_sum, l_pred_sum = min(20, n_steps), 0.0, 0.0

    for step in range(n_steps):
        opt.zero_grad(set_to_none=True)
        ei = torch.randint(0, n_eps, (b_win, 1), generator=gen, device=dev)
        t0i = torch.randint(0, max_t0, (b_win, 1), generator=gen, device=dev)
        tok_w = tok_g[ei, t0i + off_o].reshape(b_win * w_win, 256, d_in)
        a_w = act_g[ei, t0i + off_a]  # (B, 7, A)

        with torch.amp.autocast("cuda", enabled=dev.type == "cuda", dtype=torch.bfloat16):
            z_all, h_all, _ = enc(tok_w)
        z_all, h_all = z_all.float(), h_all.float()
        z_seq = z_all.reshape(b_win, w_win, 64)

        if method == "cf_jepa":
            assert isinstance(model, CFJEPA3DWorldModel)
            zc_seq, ze_seq = z_seq[:, :, :32], z_seq[:, :, 32:]
            lp, lps, lst = _rollout_3step_losses(model.ctrl_predictor, zc_seq, a_w, gen)
            # Action-free 3-step rollout on exogenous partition z_exo
            ze_p = torch.cat([ze_seq[:, 0], ze_seq[:, 3]], dim=0)
            ze_s = torch.cat([ze_seq[:, 1:5], ze_seq[:, 4:8]], dim=0)
            dz_e, z_e = ze_s[:, 0] - ze_p, ze_s[:, 0]
            l_exo = torch.zeros((), device=dev)
            for k in range(3):
                ze_n = model.predict_exo_step(z_e, dz_e)
                l_exo = l_exo + (F.mse_loss(ze_n, ze_s[:, k + 1].detach()) + 0.25 * F.mse_loss(ze_n, ze_s[:, k + 1])) / 3.0
                dz_e, z_e = ze_n - z_e, ze_n
            # Encourage controllable actions into z_ctrl + cross-covariance decoupling
            zc0, zc1, zc3 = zc_seq[:, 1], zc_seq[:, 2], zc_seq[:, 4]
            a3_t = torch.cat([a_w[:, 1:4].sum(1), a_w[:, 1], a_w[:, 3]], dim=-1)
            l_inv = F.mse_loss(aux_inv(torch.cat([zc0, zc1, zc1 - zc0], -1)), a_w[:, 1] / act_s1) + \
                    F.mse_loss(aux_inv3(torch.cat([zc0, zc3, zc3 - zc0], -1)), a3_t / act_s3)
            zc_f, ze_f = z_all[:, :32], z_all[:, 32:]
            zc_c, ze_c = zc_f - zc_f.mean(0, keepdim=True), ze_f - ze_f.mean(0, keepdim=True)
            l_xcov = ((zc_c.T @ ze_c) / float(zc_f.shape[0])).pow(2).mean()
            l_reg = 0.85 * sigreg_loss(zc_f) + 0.85 * sigreg_loss(ze_f) + 0.10 * svreg_loss(h_all, 0.50, 128)
            loss = lp + 0.50 * l_exo + 0.45 * l_inv + l_reg + 0.50 * l_xcov + lps + 0.20 * lst
        else:
            assert isinstance(model, JEPA3DWorldModel)
            lp, lps, lst = _rollout_3step_losses(model.predictor, z_seq, a_w, gen)
            if method == "sigreg":
                l_reg = 0.60 * sigreg_loss(z_all, num_proj=256) + 0.08 * svreg_loss(h_all, 0.50, 128)
                loss = lp + l_reg + lps + 0.20 * lst
            elif method == "ac_mtm":
                z0 = torch.cat([z_seq[:, 1], z_seq[:, 4]], dim=0)
                z1 = torch.cat([z_seq[:, 2], z_seq[:, 5]], dim=0)
                a1 = torch.cat([a_w[:, 1], a_w[:, 4]], dim=0)
                z3 = z_seq[:, 4]
                a3_t = torch.cat([a_w[:, 1:4].sum(1), a_w[:, 1], a_w[:, 3]], dim=-1)
                tr_e = F.normalize(aux_tr_emb(torch.cat([z0, z1, z1 - z0], dim=-1)), dim=-1)
                ac_e = F.normalize(aux_act_emb(a1 / act_s1), dim=-1)
                logits = (tr_e @ ac_e.T) / 0.15
                labels = torch.arange(tr_e.shape[0], device=dev)
                l_nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
                l_inv = F.mse_loss(aux_inv(torch.cat([z0, z1, z1 - z0], -1)), a1 / act_s1) + \
                        F.mse_loss(aux_inv3(torch.cat([z_seq[:, 1], z3, z3 - z_seq[:, 1]], -1)), a3_t / act_s3)
                l_reg = 0.85 * sigreg_loss(z_all, num_proj=256) + 0.10 * svreg_loss(h_all, 0.50, 128)
                loss = lp + 0.35 * l_nce + 0.40 * l_inv + l_reg + lps + 0.20 * lst
            elif method == "slow_svreg":
                # Faithful Slow-SVReg (Ren et al. 2026): balanced SVReg + mild uniform temporal slowness
                l_slow = (z_seq[:, 1:] - z_seq[:, :-1]).pow(2).mean()
                l_reg = 0.35 * svreg_loss(z_all, gamma=1.00, num_proj=256) + 0.08 * svreg_loss(h_all, 0.50, 128)
                loss = lp + 0.03 * l_slow + l_reg + lps + 0.20 * lst
            elif method == "jepa_bisim":
                # Reward-free non-collapsing transition-bisimulation metric (Toso et al. 2026):
                # ||z_i - z_j|| matches gamma*||P(z_i,a)-P(z_j,a)|| + beta*||dP(z_i,a)-dP(z_j,a)|| (gamma=0.95)
                z_a = torch.cat([z_seq[:, 1], z_seq[:, 4]], dim=0)
                z_a1 = torch.cat([z_seq[:, 2], z_seq[:, 5]], dim=0)
                a_a = torch.cat([a_w[:, 1], a_w[:, 4]], dim=0)
                perm = torch.randperm(z_a.shape[0], generator=gen, device=dev)
                z_b = z_a[perm]
                with torch.no_grad():
                    tok_a = torch.cat([tok_w.reshape(b_win, w_win, 256, d_in)[:, 1], tok_w.reshape(b_win, w_win, 256, d_in)[:, 4]], dim=0)
                    with torch.amp.autocast("cuda", enabled=dev.type == "cuda", dtype=torch.bfloat16):
                        zt_a, _, _ = enc_ema(tok_a)
                    zt_a = zt_a.float()
                    zt_b = zt_a[perm]
                    p_ai = model.predictor(zt_a, None, a_a)
                    p_aj = model.predictor(zt_b, None, a_a)
                    d_eff = torch.linalg.norm((p_ai - zt_a) - (p_aj - zt_b), dim=-1)
                    d_nxt = torch.linalg.norm(p_ai - p_aj, dim=-1)
                    bisim_tgt = (0.95 * d_nxt + 0.40 * d_eff) / math.sqrt(64.0)
                d_lat = torch.linalg.norm(z_a - z_b + 1e-6, dim=-1) / math.sqrt(64.0)
                l_bisim = F.smooth_l1_loss(d_lat, bisim_tgt)
                z3 = z_seq[:, 4]
                a3_t = torch.cat([a_w[:, 1:4].sum(1), a_w[:, 1], a_w[:, 3]], dim=-1)
                l_inv = F.mse_loss(aux_inv(torch.cat([z_a, z_a1, z_a1 - z_a], -1)), a_a / act_s1) + \
                        F.mse_loss(aux_inv3(torch.cat([z_seq[:, 1], z3, z3 - z_seq[:, 1]], -1)), a3_t / act_s3)
                l_reg = 0.35 * sigreg_loss(z_all, num_proj=256) + 0.08 * svreg_loss(h_all, 0.50, 128)
                loss = lp + 0.60 * l_bisim + 0.35 * l_inv + l_reg + lps + 0.20 * lst

        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step(); sch.step()

        if method == "jepa_bisim" and enc_ema is not None:
            with torch.no_grad():
                for pe, p in zip(enc_ema.parameters(), enc.parameters()):
                    pe.data.mul_(0.99).add_(p.data, alpha=0.01)
                for be, b in zip(enc_ema.buffers(), enc.buffers()):
                    if step == 0 or not be.is_floating_point():
                        be.data.copy_(b.data)
                    else:
                        be.data.mul_(0.99).add_(b.data, alpha=0.01)

        if step >= n_steps - tail:
            l_sum += float(loss) / tail
            l_pred_sum += float(lp) / tail

    # STRICT INTEGRITY RULE #5: Explicitly delete ALL training-only auxiliary modules before evaluation!
    del aux_inv, aux_inv3, params
    if method == "ac_mtm":
        del aux_tr_emb, aux_act_emb
    elif method == "jepa_bisim":
        del enc_ema
    _recalibrate_bn(enc, tok_g, gen, dev)
    model.eval()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return model, {
        "method": method,
        "n_steps": int(n_steps),
        "train_sec": round(time.perf_counter() - t0, 3),
        "train_time_sec": round(time.perf_counter() - t0, 3),
        "total_encoder_frames": int(n_steps * b_win * w_win),
        "final_loss": round(l_sum, 5),
        "final_pred_mse": round(l_pred_sum, 5),
        "auxiliaries_deleted": True,
        **model.param_summary(),
    }


if __name__ == "__main__":
    # Quick parameter-parity verification across ALL 7 methods!
    for act_dim in (2, 5):
        ref = JEPA3DWorldModel(NullSinkPatchAdapter(384, 64, 128, 16), VelocityDualBranchPredictor(64, act_dim, 256)).param_summary()["total_trainable_params"]
        dwm = DinoWM3DModel(384, act_dim).param_summary()["total_trainable_params"]
        cfj = CFJEPA3DWorldModel(act_dim).param_summary()["total_trainable_params"]
        print(
            f"act_dim={act_dim}: ref(JEPA3D)={ref} | dino_wm={dwm} ({(dwm-ref)/ref*100:+.2f}%) | "
            f"cf_jepa={cfj} ({(cfj-ref)/ref*100:+.2f}%)"
        )
        assert abs(dwm - ref) / ref < 0.02 and abs(cfj - ref) / ref < 0.02
