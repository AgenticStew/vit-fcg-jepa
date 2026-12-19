"""DAVIS-2017 224x224 extraction and strict train/val/test disjoint video loader.

Split contract (zero overlap enforced at extraction and runtime):
- Official DAVIS-2017 `ImageSets/2017/train.txt` (60 clips, sorted):
    - `train`: first 48 clips
    - `val`:   last 12 clips (hyperparameter validation only)
- Official DAVIS-2017 `ImageSets/2017/val.txt` (30 clips, sorted):
    - `test`:  all 30 clips (strictly held-out unseen test videos)
"""

from __future__ import annotations

import json
import os
import zipfile
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

DEFAULT_DAVIS_ZIP = os.environ.get("DAVIS_ZIP", "/tmp/DAVIS-2017-trainval-480p.zip")
DEFAULT_DAVIS_ROOT = os.environ.get("DAVIS_ROOT", "/tmp/vit_fcg_cache/davis224")
TARGET_SIZE = 224
JPEG_QUALITY = 92


def _center_crop_resize_rgb(img_bgr: np.ndarray, size: int = TARGET_SIZE) -> np.ndarray:
    """Center-crop BGR image to square and resize to (size, size) BGR."""
    h, w = img_bgr.shape[:2]
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    crop = img_bgr[y0 : y0 + side, x0 : x0 + side]
    if side != size:
        interp = cv2.INTER_AREA if side > size else cv2.INTER_LINEAR
        crop = cv2.resize(crop, (size, size), interpolation=interp)
    return crop


def assert_strict_split_disjointness(
    train_clips: List[str], val_clips: List[str], test_clips: List[str]
) -> None:
    """Hard runtime check enforcing zero clip leakage across splits."""
    s_tr = set(train_clips)
    s_va = set(val_clips)
    s_te = set(test_clips)
    assert len(train_clips) == 48 and len(s_tr) == 48, f"Expected 48 unique train clips, got {len(s_tr)}"
    assert len(val_clips) == 12 and len(s_va) == 12, f"Expected 12 unique val clips, got {len(s_va)}"
    assert len(test_clips) == 30 and len(s_te) == 30, f"Expected 30 unique test clips, got {len(s_te)}"
    assert len(s_tr & s_va) == 0, f"Leakage between train & val: {s_tr & s_va}"
    assert len(s_tr & s_te) == 0, f"Leakage between train & test: {s_tr & s_te}"
    assert len(s_va & s_te) == 0, f"Leakage between val & test: {s_va & s_te}"


def extract_davis_224(
    zip_path: str = DEFAULT_DAVIS_ZIP,
    out_dir: str = DEFAULT_DAVIS_ROOT,
    size: int = TARGET_SIZE,
    jpeg_quality: int = JPEG_QUALITY,
    delete_zip: bool = False,
) -> Dict:
    """Extract official DAVIS-2017 480p clips into compact 224x224 JPEGs."""
    out_path = Path(out_dir)
    frames_root = out_path / "frames"
    splits_file = out_path / "splits.json"

    if splits_file.exists():
        with open(splits_file, "r") as f:
            meta = json.load(f)
        assert_strict_split_disjointness(meta["train"], meta["val"], meta["test"])
        if delete_zip and os.path.exists(zip_path):
            os.remove(zip_path)
        return meta

    if not os.path.exists(zip_path):
        raise FileNotFoundError(
            f"Neither extracted cache ({splits_file}) nor zip archive ({zip_path}) exists."
        )

    frames_root.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        raw_train = sorted(
            line.strip()
            for line in zf.read("DAVIS/ImageSets/2017/train.txt").decode("utf-8").splitlines()
            if line.strip()
        )
        raw_val = sorted(
            line.strip()
            for line in zf.read("DAVIS/ImageSets/2017/val.txt").decode("utf-8").splitlines()
            if line.strip()
        )
        assert len(raw_train) == 60, f"Expected 60 official DAVIS train clips, got {len(raw_train)}"
        assert len(raw_val) == 30, f"Expected 30 official DAVIS val clips, got {len(raw_val)}"

        train_clips = raw_train[:48]
        val_clips = raw_train[48:]
        test_clips = raw_val
        assert_strict_split_disjointness(train_clips, val_clips, test_clips)

        # Index JPEG members by clip name.
        prefix = "DAVIS/JPEGImages/480p/"
        clip_members: Dict[str, List[str]] = {}
        for name in zf.namelist():
            if name.startswith(prefix) and name.endswith(".jpg"):
                rel = name[len(prefix) :]
                parts = rel.split("/")
                if len(parts) == 2:
                    clip_members.setdefault(parts[0], []).append(name)

        all_clips = train_clips + val_clips + test_clips
        clip_lengths: Dict[str, int] = {}
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]

        for clip in all_clips:
            members = sorted(clip_members.get(clip, []))
            assert len(members) > 0, f"No frames found in zip for clip '{clip}'"
            cdir = frames_root / clip
            cdir.mkdir(parents=True, exist_ok=True)
            for idx, mname in enumerate(members):
                raw_bytes = zf.read(mname)
                buf = np.frombuffer(raw_bytes, dtype=np.uint8)
                img_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                if img_bgr is None:
                    raise RuntimeError(f"Failed to decode {mname}")
                resized_bgr = _center_crop_resize_rgb(img_bgr, size=size)
                ok = cv2.imwrite(str(cdir / f"{idx:05d}.jpg"), resized_bgr, encode_params)
                if not ok:
                    raise RuntimeError(f"Failed to write frame {idx} for clip {clip}")
            clip_lengths[clip] = len(members)

    # Verify extracted frames before writing manifest or deleting archive.
    total_frames = 0
    for clip in all_clips:
        cdir = frames_root / clip
        n = clip_lengths[clip]
        assert n >= 20, f"Clip {clip} unexpectedly short: {n}"
        sample = cv2.imread(str(cdir / "00000.jpg"), cv2.IMREAD_COLOR)
        assert sample is not None and sample.shape == (size, size, 3), (
            f"Verification failed for {clip}: shape={None if sample is None else sample.shape}"
        )
        total_frames += n

    clip_to_id = {clip: i for i, clip in enumerate(sorted(all_clips))}
    meta = {
        "train": train_clips,
        "val": val_clips,
        "test": test_clips,
        "clip_lengths": clip_lengths,
        "clip_to_id": clip_to_id,
        "total_frames": total_frames,
        "size": size,
        "jpeg_quality": jpeg_quality,
    }
    tmp_manifest = out_path / "splits.json.tmp"
    with open(tmp_manifest, "w") as f:
        json.dump(meta, f, indent=2)
    os.replace(tmp_manifest, splits_file)

    if delete_zip and os.path.exists(zip_path):
        os.remove(zip_path)

    return meta


@dataclass(frozen=True)
class ClipPlaybackSpec:
    """Parameters governing a single DAVIS video playback stream."""

    split: str
    clip_name: str
    clip_id: int
    start_frame: int
    hflip: bool
    brightness: float  # additive offset in [-255, 255]
    contrast: float    # multiplicative scale around 127.5
    stride: int = 1


class DAVISVideoBank:
    """Fast, strictly split-disjoint 224x224 DAVIS-2017 video bank."""

    def __init__(
        self,
        root: str = DEFAULT_DAVIS_ROOT,
        max_cached_clips: int = 90,
        auto_extract_zip: Optional[str] = DEFAULT_DAVIS_ZIP,
    ) -> None:
        self.root = Path(root)
        splits_file = self.root / "splits.json"
        if not splits_file.exists():
            if auto_extract_zip and os.path.exists(auto_extract_zip):
                extract_davis_224(zip_path=auto_extract_zip, out_dir=str(self.root), delete_zip=False)
            else:
                raise FileNotFoundError(f"DAVIS-2017 cache not found at {splits_file}")

        with open(splits_file, "r") as f:
            self.meta = json.load(f)

        self.splits: Dict[str, List[str]] = {
            "train": list(self.meta["train"]),
            "val": list(self.meta["val"]),
            "test": list(self.meta["test"]),
        }
        assert_strict_split_disjointness(
            self.splits["train"], self.splits["val"], self.splits["test"]
        )
        self.clip_lengths: Dict[str, int] = dict(self.meta["clip_lengths"])
        self.clip_to_id: Dict[str, int] = dict(self.meta["clip_to_id"])
        self.size: int = int(self.meta["size"])
        self._frames_dir = self.root / "frames"
        self._max_cached_clips = int(max_cached_clips)
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()

    def get_split_clips(self, split: str) -> List[str]:
        if split not in self.splits:
            raise ValueError(f"Unknown DAVIS split '{split}'. Expected one of {list(self.splits.keys())}.")
        return list(self.splits[split])

    def get_clip_id(self, clip_name: str) -> int:
        return self.clip_to_id[clip_name]

    def _load_clip_frames(self, clip_name: str) -> np.ndarray:
        """Load all RGB uint8 frames of a clip into an LRU cache: shape (T, H, W, 3)."""
        if clip_name in self._cache:
            self._cache.move_to_end(clip_name)
            return self._cache[clip_name]

        n_frames = self.clip_lengths[clip_name]
        cdir = self._frames_dir / clip_name
        frames = np.empty((n_frames, self.size, self.size, 3), dtype=np.uint8)
        for i in range(n_frames):
            bgr = cv2.imread(str(cdir / f"{i:05d}.jpg"), cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError(f"Missing or corrupt DAVIS frame: {cdir / f'{i:05d}.jpg'}")
            frames[i] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        self._cache[clip_name] = frames
        while len(self._cache) > self._max_cached_clips:
            self._cache.popitem(last=False)
        return frames

    def sample_playback(
        self,
        split: str,
        rng: np.random.Generator,
        exclude_clip: Optional[str] = None,
        jitter: bool = True,
    ) -> ClipPlaybackSpec:
        """Sample a clip playback specification from a strictly isolated split."""
        candidates = self.get_split_clips(split)
        if exclude_clip is not None:
            candidates = [c for c in candidates if c != exclude_clip]
            assert len(candidates) > 0, f"No remaining clips in split '{split}' after excluding '{exclude_clip}'"
        clip_name = candidates[int(rng.integers(0, len(candidates)))]
        assert exclude_clip is None or clip_name != exclude_clip, "Excluded clip was unexpectedly selected!"

        n_frames = self.clip_lengths[clip_name]
        start_frame = int(rng.integers(0, n_frames))
        hflip = bool(rng.integers(0, 2)) if jitter else False
        if jitter:
            brightness = float(rng.uniform(-20.0, 20.0))
            contrast = float(rng.uniform(0.90, 1.10))
        else:
            brightness = 0.0
            contrast = 1.0

        return ClipPlaybackSpec(
            split=split,
            clip_name=clip_name,
            clip_id=self.clip_to_id[clip_name],
            start_frame=start_frame,
            hflip=hflip,
            brightness=brightness,
            contrast=contrast,
            stride=1,
        )

    @staticmethod
    def _ping_pong_index(t: int, length: int) -> int:
        """Smooth ping-pong frame indexing (avoids artificial wrap-around jump cuts)."""
        if length <= 1:
            return 0
        period = 2 * (length - 1)
        pos = t % period
        return pos if pos < length else period - pos

    def get_frame(self, spec: ClipPlaybackSpec, step: int) -> np.ndarray:
        """Fetch an RGB uint8 (224, 224, 3) frame for the given playback spec and step."""
        frames = self._load_clip_frames(spec.clip_name)
        idx = self._ping_pong_index(spec.start_frame + step * spec.stride, frames.shape[0])
        img = frames[idx]
        if spec.hflip:
            img = img[:, ::-1, :]
        if spec.brightness != 0.0 or spec.contrast != 1.0:
            # Fast uint8 LUT (256 entries) avoids float conversion of 224*224*3 pixels.
            lut = np.clip((np.arange(256, dtype=np.float32) - 127.5) * spec.contrast + 127.5 + spec.brightness, 0, 255).astype(np.uint8)
            img = lut[img]
        else:
            img = img.copy()
        return img


_GLOBAL_BANK: Optional[DAVISVideoBank] = None


def get_davis_bank(root: str = DEFAULT_DAVIS_ROOT) -> DAVISVideoBank:
    """Process-wide singleton DAVISVideoBank to share decoded frames across envs."""
    global _GLOBAL_BANK
    if _GLOBAL_BANK is None or str(_GLOBAL_BANK.root) != str(Path(root)):
        _GLOBAL_BANK = DAVISVideoBank(root=root)
    return _GLOBAL_BANK


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Extract DAVIS-2017 into compact 224x224 JPEGs.")
    parser.add_argument("--zip-path", default=DEFAULT_DAVIS_ZIP)
    parser.add_argument("--out-dir", default=DEFAULT_DAVIS_ROOT)
    parser.add_argument("--delete-zip", action="store_true")
    args = parser.parse_args()

    meta = extract_davis_224(
        zip_path=args.zip_path,
        out_dir=args.out_dir,
        delete_zip=args.delete_zip,
    )
    bank = DAVISVideoBank(root=args.out_dir)
    print(
        f"DAVIS-2017 extracted & verified: train={len(bank.splits['train'])}, "
        f"val={len(bank.splits['val'])}, test={len(bank.splits['test'])}, "
        f"total_frames={meta['total_frames']}"
    )
