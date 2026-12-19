"""Collect all 6 standardized Phase-3A offline play datasets persistently into /tmp/vit_fcg_cache/datasets/.

NOTE ON STORAGE:
Because each sandboxed command mounts an isolated ephemeral tmpfs at `/dev/shm`, datasets written
to `/dev/shm` cannot persist across separate commands. Storing compact `libx264rgb -crf 8`
(DINOv2 cosine similarity >= 0.998) episodes in persistent `/tmp/vit_fcg_cache/datasets/` keeps
all 6 standardized datasets (~86,160 frames) under ~2.3 GB total (leaving >5 GB free on /dev/sdd)
and transparently decodes+encodes to exact `(N, 256, 384)` bf16 FrozenDINOv2 tokens in ~6s via
`src.data_collect.load_offline_dataset(...)`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("MUJOCO_GL", "egl")

import torch

from src.data_collect import DEFAULT_DATASET_DIR, collect_offline_dataset, load_offline_dataset
from src.davis_loader import DEFAULT_DAVIS_ROOT, DAVISVideoBank

OUT_DIR = Path(DEFAULT_DATASET_DIR)

SPECS = [
    ("pointmaze_medium", "none", 80, 160, "pointmaze_medium_clean.pt"),
    ("pointmaze_medium", "train", 100, 160, "pointmaze_medium_davis.pt"),
    ("cube_single", "none", 80, 160, "cube_single_clean.pt"),
    ("cube_single", "train", 100, 160, "cube_single_davis.pt"),
    ("cube_double", "train", 100, 160, "cube_double_davis.pt"),
    ("scene", "train", 100, 180, "scene_davis.pt"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect all 6 standardized offline MuJoCo play datasets.")
    parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bank = DAVISVideoBank(root=DEFAULT_DAVIS_ROOT)
    train_clip_ids = {bank.get_clip_id(c) for c in bank.get_split_clips("train")}
    val_clip_ids = {bank.get_clip_id(c) for c in bank.get_split_clips("val")}
    test_clip_ids = {bank.get_clip_id(c) for c in bank.get_split_clips("test")}

    summary = {}
    t_all = time.perf_counter()

    for env_name, distractor, n_eps, ep_len, fname in SPECS:
        out_path = OUT_DIR / fname
        usage = shutil.disk_usage(str(OUT_DIR))
        print(
            f"\n>>> Collecting {fname}: env={env_name}, distractor={distractor}, "
            f"eps={n_eps}x{ep_len} | /tmp free={usage.free / 1e9:.2f} GB",
            flush=True,
        )
        ds = collect_offline_dataset(
            env_name=env_name,
            distractor=distractor,
            num_episodes=n_eps,
            episode_len=ep_len,
            seed=0,
            davis_root=DEFAULT_DAVIS_ROOT,
            out_path=str(out_path),
            num_workers=8,
            compact_video=True,
            video_crf=8,
            verbose=True,
        )
        # Strict anti-leakage clip_id verification
        unique_clips = set(int(x) for x in torch.unique(ds["clip_ids"]).tolist())
        if distractor == "none":
            assert unique_clips == {-1}, f"Clean dataset had unexpected clip_ids: {unique_clips}"
        else:
            assert unique_clips.issubset(train_clip_ids), (
                f"LEAKAGE: {fname} clip_ids not subset of train! extra={unique_clips - train_clip_ids}"
            )
            assert len(unique_clips & val_clip_ids) == 0, f"Val clip leak in {fname}!"
            assert len(unique_clips & test_clip_ids) == 0, f"Test clip leak in {fname}!"

        size_gb = out_path.stat().st_size / 1e9
        usage_after = shutil.disk_usage(str(OUT_DIR))
        summary[fname] = {
            "path": str(out_path),
            "env_name": env_name,
            "distractor": distractor,
            "num_episodes": n_eps,
            "episode_len": ep_len,
            "num_frames": int(ds["meta"]["num_frames"]),
            "action_dim": int(ds["actions"].shape[-1]),
            "unique_train_clips": len(unique_clips) if distractor != "none" else 0,
            "file_size_gb": round(size_gb, 3),
            "storage_format": ds["meta"]["storage_format"],
            "elapsed_sec": ds["meta"]["elapsed_sec"],
            "fps": ds["meta"]["fps"],
            "retries": ds["meta"]["retries"],
            "contact_stats": ds["contact_stats"],
        }
        print(
            f"[OK] {fname}: {size_gb:.3f} GB, unique_clips={summary[fname]['unique_train_clips']}, "
            f"/tmp free={usage_after.free / 1e9:.2f} GB",
            flush=True,
        )
        del ds

    # Quick roundtrip loader verification on the smallest dataset
    test_ds = load_offline_dataset(OUT_DIR / "pointmaze_medium_clean.pt", verbose=True)
    assert test_ds["tokens"].shape == (12880, 256, 384) and test_ds["tokens"].dtype == torch.bfloat16
    del test_ds
    torch.cuda.empty_cache()

    total_sec = round(time.perf_counter() - t_all, 2)
    total_gb = round(sum(v["file_size_gb"] for k, v in summary.items() if not k.startswith("_")), 3)
    summary["_total_elapsed_sec"] = total_sec
    summary["_total_size_gb"] = total_gb
    summary["_tmp_free_gb"] = round(shutil.disk_usage(str(OUT_DIR)).free / 1e9, 3)

    manifest_path = OUT_DIR / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(
        f"\nALL 6 DATASETS COLLECTED persistently in {total_sec:.1f}s "
        f"(total={total_gb:.3f} GB, /tmp free={summary['_tmp_free_gb']:.2f} GB) -> {manifest_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
