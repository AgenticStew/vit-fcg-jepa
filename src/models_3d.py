"""Shared 3D ViT-token World Model primitives (`NullSinkPatchAdapter`, `VelocityDualBranchPredictor`, `JEPA3DWorldModel`).

Strict Parameter Parity Contract (<2% delta across all compact latent methods):
- `NullSinkPatchAdapter(in_dim=384, latent_dim=64, hidden_dim=128, n_queries=16)`: ~0.93M trainable params.
- `VelocityDualBranchPredictor(latent_dim=64, action_dim=..., hidden_dim=256)`:    ~0.22M trainable params.
- Shared identically across `ViT-FCG-JEPA` and all baselines (`SIGReg`, `AC-MTM`, `Slow SVReg`, `JEPA-Bisim`, `CF-JEPA`).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _build_2d_sincos_pos_embed(grid_h: int, grid_w: int, dim: int) -> torch.Tensor:
    """Fixed 2D sin/cos positional embeddings of shape (1, grid_h * grid_w, dim)."""
    assert dim % 4 == 0, f"2D sin/cos pos embed dim must be divisible by 4, got {dim}"
    half = dim // 2
    quarter = dim // 4

    y = torch.linspace(-1.0, 1.0, grid_h, dtype=torch.float32)
    x = torch.linspace(-1.0, 1.0, grid_w, dtype=torch.float32)
    gy, gx = torch.meshgrid(y, x, indexing="ij")
    gy = gy.reshape(-1, 1)  # (P, 1)
    gx = gx.reshape(-1, 1)  # (P, 1)

    omega = torch.exp(
        torch.arange(quarter, dtype=torch.float32) * (-math.log(10000.0) / max(quarter - 1, 1))
    ).unsqueeze(0)  # (1, quarter)
    # Scale coordinates by pi so lowest freq spans [-pi, pi] across the 16x16 grid.
    ang_y = (gy * math.pi) * omega
    ang_x = (gx * math.pi) * omega

    pe_y = torch.cat([torch.sin(ang_y), torch.cos(ang_y)], dim=-1)  # (P, half)
    pe_x = torch.cat([torch.sin(ang_x), torch.cos(ang_x)], dim=-1)  # (P, half)
    pe = torch.cat([pe_y, pe_x], dim=-1).unsqueeze(0)  # (1, P, dim)
    assert pe.shape == (1, grid_h * grid_w, dim)
    return pe


class NullSinkPatchAdapter(nn.Module):
    """Spatial-attention ViT patch adapter with learned null-sink token and explicit 2D centroids.

    Inputs:
        tokens: (B, 256, 384) frozen DINOv2 patch tokens (bf16/fp16/fp32).
    Returns:
        (z, h_pool, attn_weights):
            z:            (B, latent_dim) compact world-model latent (default 64)
            h_pool:       (B, pool_dim)   pre-projector pooled representation (default 256)
            attn_weights: (B, n_queries, 256) spatial patch attention weights EXCLUDING the null sink
                          (each row sums to `1 - attn_sink in [0, 1]`).
    """

    def __init__(
        self,
        in_dim: int = 384,
        latent_dim: int = 64,
        hidden_dim: int = 128,
        n_queries: int = 16,
        n_heads: int = 4,
        grid_size: int = 16,
        spatial_demean: bool = True,
        use_null_sink: bool = True,
        use_bn_projector: bool = True,
    ) -> None:
        super().__init__()
        assert hidden_dim % n_heads == 0, f"hidden_dim={hidden_dim} must be divisible by n_heads={n_heads}"
        self.in_dim = int(in_dim)
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.n_queries = int(n_queries)
        self.n_heads = int(n_heads)
        self.head_dim = self.hidden_dim // self.n_heads
        self.grid_size = int(grid_size)
        self.num_patches = self.grid_size * self.grid_size
        self.spatial_demean = bool(spatial_demean)
        self.use_null_sink = bool(use_null_sink)
        self.pool_dim = hidden_dim * 2  # 256

        # 1. Patch MLP (384 -> 256 -> 128) with LayerNorm + GELU
        mid_dim = hidden_dim * 2
        self.patch_mlp = nn.Sequential(
            nn.Linear(in_dim, mid_dim),
            nn.LayerNorm(mid_dim),
            nn.GELU(),
            nn.Linear(mid_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        # 2. 3x3 DepthwiseConv2d (+ 1x1 pointwise mix) on 16x16 patch grid with residual
        self.dw_conv = nn.Conv2d(
            hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim, bias=True
        )
        self.pw_conv = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1, bias=True)
        self.conv_norm = nn.LayerNorm(hidden_dim)

        # Fixed 2D sin/cos positional embeddings & normalized 2D patch coordinates in [-1, 1]
        self.register_buffer(
            "pos_embed", _build_2d_sincos_pos_embed(grid_size, grid_size, hidden_dim), persistent=False
        )
        coords = torch.linspace(-1.0, 1.0, grid_size, dtype=torch.float32)
        gv, gu = torch.meshgrid(coords, coords, indexing="ij")  # v=row(y), u=col(x)
        self.register_buffer("coord_u", gu.reshape(1, 1, self.num_patches), persistent=False)
        self.register_buffer("coord_v", gv.reshape(1, 1, self.num_patches), persistent=False)

        # 3. Q learned cross-attention queries + 1 learned null-sink (k_null, v_null)
        self.queries = nn.Parameter(torch.randn(1, n_queries, hidden_dim) * 0.02)
        self.q_norm = nn.LayerNorm(hidden_dim)
        self.kv_norm = nn.LayerNorm(hidden_dim)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.o_proj = nn.Linear(hidden_dim, hidden_dim)

        if self.use_null_sink:
            self.k_null = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
            self.v_null = nn.Parameter(torch.zeros(1, 1, hidden_dim))
            # Counteracts the log(256)=5.55 softmax disadvantage of 1 null-sink key vs 256 spatial keys
            self.null_logit_bias = nn.Parameter(torch.full((1, n_heads, n_queries, 1), 2.5))
        else:
            self.register_parameter("k_null", None)
            self.register_parameter("v_null", None)
            self.register_parameter("null_logit_bias", None)

        self.attn_norm = nn.LayerNorm(hidden_dim)
        self.query_ffn = nn.Sequential(
            nn.Linear(hidden_dim, mid_dim),
            nn.GELU(),
            nn.Linear(mid_dim, hidden_dim),
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim)

        # 4. Pool BOTH semantic attended values (128) + explicit 2D spatial centroids (e_u, e_v) + fg mass (1)
        flat_dim = n_queries * (hidden_dim + 3)
        self.head_mlp = nn.Sequential(
            nn.Linear(flat_dim, self.pool_dim),
            nn.LayerNorm(self.pool_dim),
            nn.GELU(),
            nn.Linear(self.pool_dim, self.pool_dim),
            nn.LayerNorm(self.pool_dim),
            nn.GELU(),
        )

        # 5. Projector h_pool (256) -> z (64)
        if use_bn_projector:
            self.projector = nn.Sequential(
                nn.Linear(self.pool_dim, hidden_dim, bias=False),
                nn.BatchNorm1d(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, latent_dim),
            )
        else:
            self.projector = nn.Sequential(
                nn.Linear(self.pool_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, latent_dim),
            )

    def forward(self, tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert tokens.ndim == 3 and tokens.shape[1:] == (self.num_patches, self.in_dim), (
            f"Expected (B, {self.num_patches}, {self.in_dim}), got {tuple(tokens.shape)}"
        )
        bsz = tokens.shape[0]
        target_dtype = self.patch_mlp[0].weight.dtype
        x = tokens if tokens.dtype == target_dtype else tokens.to(target_dtype)

        # Parameter-free per-frame spatial demeaning: strips global clip/illumination shifts
        if self.spatial_demean:
            x = x - x.mean(dim=1, keepdim=True)

        # Patch MLP -> (B, 256, 128)
        p = self.patch_mlp(x)

        # 3x3 DepthwiseConv2d + 1x1 mix on 16x16 grid with residual
        p_grid = p.transpose(1, 2).reshape(bsz, self.hidden_dim, self.grid_size, self.grid_size)
        p_conv = self.pw_conv(F.gelu(self.dw_conv(p_grid)))
        p_conv = p_conv.reshape(bsz, self.hidden_dim, self.num_patches).transpose(1, 2)
        p = self.conv_norm(p + p_conv)

        # Add fixed 2D sin/cos positional embeddings
        p_pos = p + self.pos_embed.to(p.dtype)

        # Multi-head cross-attention over 256 spatial patches + 1 learned null-sink (k_null, v_null)
        q_in = self.q_norm(self.queries.expand(bsz, -1, -1))
        kv_in = self.kv_norm(p_pos)

        q = self.q_proj(q_in).reshape(bsz, self.n_queries, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv_in).reshape(bsz, self.num_patches, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).reshape(bsz, self.num_patches, self.n_heads, self.head_dim).transpose(1, 2)

        if self.use_null_sink:
            assert self.k_null is not None and self.v_null is not None
            k_sink = self.k_null.expand(bsz, 1, -1).reshape(bsz, 1, self.n_heads, self.head_dim).transpose(1, 2)
            v_sink = self.v_null.expand(bsz, 1, -1).reshape(bsz, 1, self.n_heads, self.head_dim).transpose(1, 2)
            k_all = torch.cat([k, k_sink], dim=2)  # (B, H, 257, d_h)
            v_all = torch.cat([v, v_sink], dim=2)  # (B, H, 257, d_h)
        else:
            k_all = k
            v_all = v

        scale = 1.0 / math.sqrt(float(self.head_dim))
        logits = torch.matmul(q, k_all.transpose(-2, -1)) * scale  # (B, H, Q, 256 or 257)
        if self.use_null_sink and self.null_logit_bias is not None:
            logits = torch.cat(
                [logits[:, :, :, : self.num_patches], logits[:, :, :, -1:] + self.null_logit_bias.to(logits.dtype)],
                dim=-1,
            )
        attn_full = F.softmax(logits.float(), dim=-1).to(q.dtype)

        out = torch.matmul(attn_full, v_all)  # (B, H, Q, d_h)
        out = out.transpose(1, 2).reshape(bsz, self.n_queries, self.hidden_dim)
        out = self.attn_norm(q_in + self.o_proj(out))
        out = self.ffn_norm(out + self.query_ffn(out))  # (B, Q, 128)

        # Spatial patch attention weights EXCLUDING the null-sink token: (B, Q, 256)
        attn_spatial = attn_full[:, :, :, : self.num_patches].mean(dim=1)  # (B, Q, 256)

        # Explicit 2D spatial centroids (e_u, e_v) + foreground attention mass per query
        fg_mass = attn_spatial.sum(dim=-1, keepdim=True)  # (B, Q, 1), in [0, 1]
        denom = fg_mass + 0.05
        e_u = (attn_spatial * self.coord_u.to(attn_spatial.dtype)).sum(dim=-1, keepdim=True) / denom
        e_v = (attn_spatial * self.coord_v.to(attn_spatial.dtype)).sum(dim=-1, keepdim=True) / denom

        q_feat = torch.cat([out, e_u, e_v, fg_mass], dim=-1)  # (B, Q, 131)
        h_pool = self.head_mlp(q_feat.reshape(bsz, -1))  # (B, 256)
        z = self.projector(h_pool)  # (B, 64)
        return z, h_pool, attn_spatial


class VelocityDualBranchPredictor(nn.Module):
    """2-step velocity-aware dual-branch residual predictor (~0.22M params).

    Predicts:
        z_{t+1} = z_t + f_passive(z_t, dz_prev) + (Phi(z_t, dz_prev, a_t) - Phi(z_t, dz_prev, 0))
    where `dz_prev = z_t - z_{t-1}` (`0` on `t=0`), with empirical per-dim `action_scale` buffer
    and stationary-only passive regularization helper `stationary_passive_drift(z_t) = f_passive(z_t, 0)`.
    """

    def __init__(
        self,
        latent_dim: int = 64,
        action_dim: int = 5,
        hidden_dim: int = 256,
        passive_hidden: int = 192,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)

        # Empirical per-dim action scale buffer (fitted strictly on training actions, NOT hardcoded!)
        self.register_buffer("action_scale", torch.ones(action_dim, dtype=torch.float32))

        self.passive_net = nn.Sequential(
            nn.Linear(latent_dim * 2, passive_hidden),
            nn.LayerNorm(passive_hidden),
            nn.GELU(),
            nn.Linear(passive_hidden, passive_hidden),
            nn.GELU(),
            nn.Linear(passive_hidden, latent_dim),
        )
        # Initialize passive drift near zero so resting objects stay stationary unless physics requires motion
        nn.init.zeros_(self.passive_net[-1].bias)
        nn.init.normal_(self.passive_net[-1].weight, std=0.01)

        act_emb_dim = 128
        self.act_embed = nn.Sequential(
            nn.Linear(action_dim, act_emb_dim),
            nn.GELU(),
        )
        self.phi_net = nn.Sequential(
            nn.Linear(latent_dim * 2 + act_emb_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    @torch.no_grad()
    def set_action_scale(self, actions: torch.Tensor, min_scale: float = 0.05) -> torch.Tensor:
        """Set empirical per-dim action std scale strictly from offline training actions."""
        flat = actions.reshape(-1, self.action_dim).float()
        std = torch.sqrt(flat.var(dim=0, unbiased=False) + 1e-6).clamp(min=min_scale)
        self.action_scale.copy_(std.to(self.action_scale.device))
        return self.action_scale

    def _phi(self, z: torch.Tensor, dz_prev: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        scale = self.action_scale.to(device=a.device, dtype=a.dtype).unsqueeze(0)
        a_emb = self.act_embed(a / scale)
        return self.phi_net(torch.cat([z, dz_prev, a_emb], dim=-1))

    def stationary_passive_drift(self, z: torch.Tensor) -> torch.Tensor:
        """Compute `f_passive(z_t, 0)` for stationary-only passive regularization."""
        return self.passive_net(torch.cat([z, torch.zeros_like(z)], dim=-1))

    def forward_with_components(
        self,
        z: torch.Tensor,
        dz_prev: Optional[torch.Tensor],
        a: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if dz_prev is None:
            dz_prev = torch.zeros_like(z)
        f_pass = self.passive_net(torch.cat([z, dz_prev], dim=-1))
        zero_a = torch.zeros_like(a)
        phi_a = self._phi(z, dz_prev, a)
        phi_0 = self._phi(z, dz_prev, zero_a)
        act_delta = phi_a - phi_0
        return z + f_pass + act_delta, f_pass, act_delta

    def forward(
        self,
        z: torch.Tensor,
        dz_prev: Optional[torch.Tensor],
        a: torch.Tensor,
    ) -> torch.Tensor:
        z_next, _, _ = self.forward_with_components(z, dz_prev, a)
        return z_next

    def rollout(
        self,
        z_0: torch.Tensor,
        actions: torch.Tensor,
        dz_0: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Autoregressive velocity-aware rollout: actions `(B, H, A)` -> `(B, H, D)`."""
        bsz, horizon, _ = actions.shape
        z_curr = z_0
        dz_curr = torch.zeros_like(z_0) if dz_0 is None else dz_0
        outs = []
        for k in range(horizon):
            z_next = self.forward(z_curr, dz_curr, actions[:, k])
            dz_curr = z_next - z_curr
            z_curr = z_next
            outs.append(z_curr)
        return torch.stack(outs, dim=1)


class JEPA3DWorldModel(nn.Module):
    """Test-time compact latent 3D World Model container (ZERO training auxiliaries kept)."""

    def __init__(
        self,
        encoder: NullSinkPatchAdapter,
        predictor: VelocityDualBranchPredictor,
        obj_dim: int = 0,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.predictor = predictor
        self.obj_dim = int(obj_dim)

    def encode_tokens(self, tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.encoder(tokens)

    def predict_step(
        self, z: torch.Tensor, dz_prev: Optional[torch.Tensor], a: torch.Tensor
    ) -> torch.Tensor:
        return self.predictor(z, dz_prev, a)

    def rollout(
        self, z_0: torch.Tensor, actions: torch.Tensor, dz_0: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        return self.predictor.rollout(z_0, actions, dz_0=dz_0)

    def param_summary(self) -> Dict[str, int]:
        enc_p = sum(p.numel() for p in self.encoder.parameters() if p.requires_grad)
        pred_p = sum(p.numel() for p in self.predictor.parameters() if p.requires_grad)
        tot_p = sum(p.numel() for p in self.parameters() if p.requires_grad)
        assert tot_p == enc_p + pred_p, (
            f"Unexpected auxiliary parameters present in JEPA3DWorldModel: total={tot_p} vs enc+pred={enc_p+pred_p}"
        )
        return {
            "encoder_trainable_params": enc_p,
            "predictor_trainable_params": pred_p,
            "total_trainable_params": tot_p,
        }


def count_trainable_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


if __name__ == "__main__":
    for act_dim in (2, 5):
        enc = NullSinkPatchAdapter(in_dim=384, latent_dim=64, hidden_dim=128, n_queries=16)
        pred = VelocityDualBranchPredictor(latent_dim=64, action_dim=act_dim, hidden_dim=256)
        wm = JEPA3DWorldModel(enc, pred)
        summary = wm.param_summary()
        x = torch.randn(4, 256, 384, dtype=torch.bfloat16)
        z, h, attn = wm.encode_tokens(x)
        a = torch.randn(4, 3, act_dim)
        traj = wm.rollout(z, a)
        print(
            f"action_dim={act_dim}: {summary} | z={tuple(z.shape)}, h={tuple(h.shape)}, "
            f"attn={tuple(attn.shape)} (sum_range=[{attn.sum(-1).min():.3f}, {attn.sum(-1).max():.3f}]), "
            f"traj={tuple(traj.shape)}"
        )
