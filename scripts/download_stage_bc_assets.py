#!/usr/bin/env python3
"""Download Stage B (V-JEPA 2 ViT-L/16) and Stage C (lerobot/droid_100) assets cleanly."""

import argparse
import os
import shutil
import sys
from pathlib import Path

from huggingface_hub import snapshot_download


def _existing_mount_parent(path: Path) -> Path:
    cur = path.resolve()
    while not cur.exists() and cur.parent != cur:
        cur = cur.parent
    return cur


def check_free_gb(path: Path) -> float:
    usage = shutil.disk_usage(_existing_mount_parent(path))
    return usage.free / (1024 ** 3)


def dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return total / (1024 ** 2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Stage B (V-JEPA 2 ViT-L/16) and Stage C (lerobot/droid_100) assets.")
    parser.add_argument("target", nargs="?", choices=["all", "vjepa2", "droid"], default="all")
    args = parser.parse_args()
    target = args.target

    if target in ("all", "vjepa2"):
        vjepa_dir = Path(os.environ.get("VJEPA2_LOCAL_PATH", "/tmp/vit_fcg_cache/vjepa2_vitl"))
        free_gb = check_free_gb(vjepa_dir)
        print(f"Free disk on target mount for {vjepa_dir}: {free_gb:.2f} GB", flush=True)
        if free_gb < 2.2:
            raise RuntimeError(f"Insufficient disk space ({free_gb:.2f} GB) at {_existing_mount_parent(vjepa_dir)} for V-JEPA 2")
        vjepa_dir.mkdir(parents=True, exist_ok=True)
        print("Downloading facebook/vjepa2-vitl-fpc64-256...", flush=True)
        snapshot_download(
            repo_id="facebook/vjepa2-vitl-fpc64-256",
            repo_type="model",
            local_dir=str(vjepa_dir),
            allow_patterns=["*.json", "model.safetensors"],
        )
        print(
            f"V-JEPA 2 ready at {vjepa_dir} ({dir_size_mb(vjepa_dir):.1f} MB). "
            f"Free: {check_free_gb(vjepa_dir):.2f} GB",
            flush=True,
        )

    if target in ("all", "droid"):
        droid_dir = Path(os.environ.get("DROID_ROOT", "/tmp/vit_fcg_cache/droid_100"))
        free_gb = check_free_gb(droid_dir)
        print(f"Free disk on target mount for {droid_dir}: {free_gb:.2f} GB", flush=True)
        if free_gb < 1.5:
            raise RuntimeError(f"Insufficient disk space ({free_gb:.2f} GB) at {_existing_mount_parent(droid_dir)} for droid_100")
        droid_dir.mkdir(parents=True, exist_ok=True)
        print("Downloading lerobot/droid_100 (meta + parquet + exterior_image_1_left)...", flush=True)
        snapshot_download(
            repo_id="lerobot/droid_100",
            repo_type="dataset",
            local_dir=str(droid_dir),
            allow_patterns=[
                "meta/**",
                "data/chunk-000/*.parquet",
                "videos/observation.images.exterior_image_1_left/chunk-000/*.mp4",
            ],
        )
        mp4s = list((droid_dir / "videos").rglob("*.mp4"))
        parqs = list((droid_dir / "data").rglob("*.parquet"))
        print(
            f"DROID-100 ready at {droid_dir} ({dir_size_mb(droid_dir):.1f} MB, "
            f"{len(parqs)} parquets, {len(mp4s)} mp4s). Free: {check_free_gb(droid_dir):.2f} GB",
            flush=True,
        )


if __name__ == "__main__":
    main()
