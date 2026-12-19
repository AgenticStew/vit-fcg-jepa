"""Frozen DINOv2-ViT-S/14+reg4 patch token extractor.

Model: `vit_small_patch14_reg4_dinov2.lvd142m` at 224x224 -> exact 16x16 = 256
spatial patch tokens x 384 channels in bfloat16 (stripping 1 CLS + 4 register
prefix tokens).
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Optional, Union

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

DINOV2_MODEL_NAME = "vit_small_patch14_reg4_dinov2.lvd142m"
VJEPA2_LOCAL_PATH = os.environ.get("VJEPA2_LOCAL_PATH", "/tmp/vit_fcg_cache/vjepa2_vitl")
VJEPA2_HF_REPO = "facebook/vjepa2-vitl-fpc64-256"
NUM_PATCH_TOKENS = 256
PATCH_GRID_SIZE = (16, 16)
EMBED_DIM = 384
VJEPA2_EMBED_DIM = 1024
NUM_PREFIX_TOKENS = 5  # 1 CLS + 4 registers


def _resolve_local_only(local_files_only: Optional[bool]) -> bool:
    if local_files_only is not None:
        return bool(local_files_only)
    return os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes")


@contextmanager
def _hf_offline_guard(local_files_only: bool):
    if not local_files_only:
        yield
        return
    prev = os.environ.get("HF_HUB_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = prev


class FrozenDINOv2(nn.Module):
    """Strict frozen wrapper returning exact (B, 256, 384) bf16 spatial patch tokens."""

    def __init__(
        self,
        model_name: str = DINOV2_MODEL_NAME,
        device: Union[str, torch.device] = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        local_files_only: Optional[bool] = None,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.embed_dim = EMBED_DIM
        self.num_patches = NUM_PATCH_TOKENS
        self.device = torch.device(device)
        self.dtype = dtype

        strict_offline = _resolve_local_only(local_files_only)
        if strict_offline:
            with _hf_offline_guard(True):
                self.model = timm.create_model(
                    model_name,
                    pretrained=True,
                    num_classes=0,
                    img_size=224,
                )
        else:
            # Prefer local cache first (zero network latency), falling back to HuggingFace download on fresh installs
            try:
                with _hf_offline_guard(True):
                    self.model = timm.create_model(
                        model_name,
                        pretrained=True,
                        num_classes=0,
                        img_size=224,
                    )
            except Exception:
                self.model = timm.create_model(
                    model_name,
                    pretrained=True,
                    num_classes=0,
                    img_size=224,
                )

        assert self.model.num_prefix_tokens == NUM_PREFIX_TOKENS, (
            f"Expected {NUM_PREFIX_TOKENS} prefix tokens (1 CLS + 4 reg), "
            f"got {self.model.num_prefix_tokens}"
        )
        assert tuple(self.model.patch_embed.grid_size) == PATCH_GRID_SIZE, (
            f"Expected {PATCH_GRID_SIZE} patch grid, got {self.model.patch_embed.grid_size}"
        )
        assert self.model.patch_embed.num_patches == NUM_PATCH_TOKENS, (
            f"Expected {NUM_PATCH_TOKENS} spatial patches, got {self.model.patch_embed.num_patches}"
        )
        assert self.model.embed_dim == EMBED_DIM, (
            f"Expected embed_dim={EMBED_DIM}, got {self.model.embed_dim}"
        )

        self.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        assert not self.training and not self.model.training, "FrozenDINOv2 must be in eval mode after init!"
        assert all(not m.training for m in self.modules()), "All FrozenDINOv2 submodules must be in eval mode!"

        mean = self.model.default_cfg.get("mean", (0.485, 0.456, 0.406))
        std = self.model.default_cfg.get("std", (0.229, 0.224, 0.225))
        self.register_buffer(
            "mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1), persistent=False
        )
        self.to(self.device)

    def train(self, mode: bool = True):
        # Always stay strictly frozen in eval mode.
        return super().train(False)

    @torch.no_grad()
    def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
        """Encode ImageNet-normalized (B, 3, 224, 224) float tensor -> (B, 256, 384) bf16."""
        assert x_norm.ndim == 4 and x_norm.shape[1:] == (3, 224, 224), (
            f"Expected (B, 3, 224, 224), got {tuple(x_norm.shape)}"
        )
        dev = self.mean.device
        x_norm = x_norm.to(dev, non_blocking=True)
        use_amp = dev.type == "cuda" and self.dtype in (torch.bfloat16, torch.float16)
        with torch.amp.autocast(device_type=dev.type, dtype=self.dtype, enabled=use_amp):
            feats = self.model.forward_features(x_norm)
            patches = feats[:, NUM_PREFIX_TOKENS:, :]
        if patches.dtype != self.dtype:
            patches = patches.to(self.dtype)
        assert patches.shape == (x_norm.shape[0], NUM_PATCH_TOKENS, EMBED_DIM), (
            f"Unexpected patch token shape: {tuple(patches.shape)}"
        )
        return patches

    @torch.no_grad()
    def encode_images(
        self,
        images: Union[np.ndarray, torch.Tensor],
        batch_size: int = 128,
        to_cpu: bool = False,
    ) -> torch.Tensor:
        """Encode uint8 RGB image(s) of shape (224,224,3) or (N,224,224,3) -> (N,256,384) bf16.

        If a single (224, 224, 3) image is passed, returns (1, 256, 384).
        """
        if isinstance(images, np.ndarray):
            arr = images
            if arr.ndim == 3:
                arr = arr[None, ...]
            assert arr.ndim == 4 and arr.shape[1:] == (224, 224, 3), (
                f"Expected (N, 224, 224, 3) uint8 RGB, got {arr.shape}"
            )
            assert arr.dtype == np.uint8, f"Expected uint8 RGB images, got {arr.dtype}"
            tensor_hwc = torch.from_numpy(np.ascontiguousarray(arr))
        else:
            tensor_hwc = images
            if tensor_hwc.ndim == 3:
                tensor_hwc = tensor_hwc.unsqueeze(0)
            assert tensor_hwc.ndim == 4 and tensor_hwc.shape[1:] == (224, 224, 3), (
                f"Expected (N, 224, 224, 3) uint8 RGB, got {tuple(tensor_hwc.shape)}"
            )
            assert tensor_hwc.dtype == torch.uint8, f"Expected uint8 RGB tensor, got {tensor_hwc.dtype}"

        dev = self.mean.device
        n = tensor_hwc.shape[0]
        chunks = []
        for start in range(0, n, batch_size):
            batch_u8 = tensor_hwc[start : start + batch_size].to(dev, non_blocking=True)
            # (B, H, W, 3) -> contiguous NCHW (B, 3, H, W) normalized float32 (exact timm parity)
            x = batch_u8.permute(0, 3, 1, 2).contiguous().float().div_(255.0)
            x.sub_(self.mean).div_(self.std)
            toks = self.forward(x)
            chunks.append(toks.cpu() if to_cpu else toks)

        out = torch.cat(chunks, dim=0)
        assert out.shape == (n, NUM_PATCH_TOKENS, EMBED_DIM)
        assert out.dtype == self.dtype
        return out


class FrozenVJEPA2(nn.Module):
    """Strict frozen wrapper for V-JEPA 2 ViT-L/16 returning exact (B, 256, 1024) bf16 tokens.

    Strictly causal, zero-future-leak single-frame encoding: resizes each RGB frame to 256x256
    matching `AutoVideoProcessor` (0.00e+00 feature parity), normalizes, duplicates to a static
    2-frame tubelet `[o_t, o_t]` of shape `(B, 2, 3, 256, 256)`, and runs `get_vision_features`.
    """

    def __init__(
        self,
        model_path: str = VJEPA2_LOCAL_PATH,
        device: Union[str, torch.device] = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        local_files_only: Optional[bool] = None,
    ) -> None:
        super().__init__()
        from pathlib import Path
        from transformers import AutoModel

        strict_offline = _resolve_local_only(local_files_only)
        resolved_path = str(model_path)
        if resolved_path == VJEPA2_LOCAL_PATH and not Path(resolved_path).exists() and not strict_offline:
            resolved_path = VJEPA2_HF_REPO

        self.model_name = resolved_path
        self.embed_dim = VJEPA2_EMBED_DIM
        self.num_patches = NUM_PATCH_TOKENS
        self.device = torch.device(device)
        self.dtype = dtype

        if strict_offline:
            with _hf_offline_guard(True):
                self.model = AutoModel.from_pretrained(
                    resolved_path,
                    local_files_only=True,
                    dtype=dtype,
                )
        else:
            try:
                with _hf_offline_guard(True):
                    self.model = AutoModel.from_pretrained(
                        resolved_path,
                        local_files_only=True,
                        dtype=dtype,
                    )
            except Exception:
                self.model = AutoModel.from_pretrained(
                    resolved_path,
                    local_files_only=False,
                    dtype=dtype,
                )

        assert int(self.model.config.hidden_size) == VJEPA2_EMBED_DIM, (
            f"Expected hidden_size={VJEPA2_EMBED_DIM}, got {self.model.config.hidden_size}"
        )
        assert int(self.model.config.patch_size) == 16 and int(self.model.config.crop_size) == 256
        assert int(self.model.config.tubelet_size) == 2

        self.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        assert not self.training and not self.model.training
        assert all(not m.training for m in self.modules())
        assert sum(p.numel() for p in self.parameters() if p.requires_grad) == 0

        self.register_buffer(
            "mean", torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "std", torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32).view(1, 3, 1, 1), persistent=False
        )
        self.to(self.device)

    def train(self, mode: bool = True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, x_norm_256: torch.Tensor) -> torch.Tensor:
        """Encode ImageNet-normalized (B, 3, 256, 256) float tensor -> (B, 256, 1024) bf16."""
        assert x_norm_256.ndim == 4 and x_norm_256.shape[1:] == (3, 256, 256), (
            f"Expected (B, 3, 256, 256), got {tuple(x_norm_256.shape)}"
        )
        dev = self.mean.device
        x_norm_256 = x_norm_256.to(dev, non_blocking=True)
        # Strictly causal static 2-frame tubelet [o_t, o_t] -> (B, 2, 3, 256, 256)
        pv = x_norm_256.unsqueeze(1).expand(-1, 2, -1, -1, -1).contiguous()
        use_amp = dev.type == "cuda" and self.dtype in (torch.bfloat16, torch.float16)
        with torch.amp.autocast(device_type=dev.type, dtype=self.dtype, enabled=use_amp):
            feats = self.model.get_vision_features(pixel_values_videos=pv.to(self.dtype if use_amp else torch.float32))
        if feats.dtype != self.dtype:
            feats = feats.to(self.dtype)
        feats = feats.contiguous()
        assert feats.shape == (x_norm_256.shape[0], NUM_PATCH_TOKENS, VJEPA2_EMBED_DIM), (
            f"Unexpected V-JEPA 2 feature shape: {tuple(feats.shape)}"
        )
        return feats

    @torch.no_grad()
    def encode_images(
        self,
        images: Union[np.ndarray, torch.Tensor],
        batch_size: int = 64,
        to_cpu: bool = False,
    ) -> torch.Tensor:
        """Encode uint8 RGB image(s) of shape (H,W,3) or (N,H,W,3) -> (N, 256, 1024) bf16."""
        if isinstance(images, np.ndarray):
            arr = images[None, ...] if images.ndim == 3 else images
            assert arr.ndim == 4 and arr.shape[-1] == 3 and arr.dtype == np.uint8
            tensor_hwc = torch.from_numpy(np.ascontiguousarray(arr))
        else:
            tensor_hwc = images.unsqueeze(0) if images.ndim == 3 else images
            assert tensor_hwc.ndim == 4 and tensor_hwc.shape[-1] == 3 and tensor_hwc.dtype == torch.uint8

        dev = self.mean.device
        n = tensor_hwc.shape[0]
        eff_bs = min(int(batch_size), 64)
        chunks = []
        for start in range(0, n, eff_bs):
            batch_u8 = tensor_hwc[start : start + eff_bs].to(dev, non_blocking=True)
            x = batch_u8.permute(0, 3, 1, 2).contiguous().float()
            # Exact AutoVideoProcessor parity (bilinear antialias uint8 round -> rescale -> ImageNet norm)
            if x.shape[-2:] != (256, 256):
                x = F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False, antialias=True).round().clamp_(0.0, 255.0)
            x = x.div_(255.0).sub_(self.mean).div_(self.std)
            toks = self.forward(x)
            chunks.append(toks.cpu() if to_cpu else toks)

        out = torch.cat(chunks, dim=0).contiguous()
        assert out.shape == (n, NUM_PATCH_TOKENS, VJEPA2_EMBED_DIM) and out.dtype == self.dtype
        return out


if __name__ == "__main__":
    import time

    backbone = FrozenDINOv2(device="cuda", dtype=torch.bfloat16)
    dummy = np.random.randint(0, 256, size=(64, 224, 224, 3), dtype=np.uint8)
    # Warmup
    out = backbone.encode_images(dummy, batch_size=64)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        out = backbone.encode_images(dummy, batch_size=64)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    print(
        f"FrozenDINOv2 OK: shape={tuple(out.shape)}, dtype={out.dtype}, "
        f"throughput={20 * 64 / dt:.1f} img/s"
    )
