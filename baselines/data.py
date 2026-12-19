"""Input pairs and pixel-weighted metrics, independent of torch and upstream code."""

from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np
from PIL import Image


def read_map(path):
    if path.suffix.lower() == ".npy":
        value = np.load(path, allow_pickle=False)
    elif path.suffix.lower() == ".pfm":
        with path.open("rb") as stream:
            if stream.readline().strip() != b"Pf":
                raise ValueError(f"{path}: expected a single-channel Pf disparity")
            # Also accept split W and H lines written by core.utils.frame_utils.savePFM.
            dims = stream.readline().split()
            if len(dims) == 1:
                dims += stream.readline().split()
            w, h = map(int, dims)
            scale = float(stream.readline())
            if min(w, h) < 1 or not np.isfinite(scale) or scale == 0:
                raise ValueError(f"{path}: invalid PFM header")
            data = np.fromfile(stream, dtype="<f4" if scale < 0 else ">f4")
            value = np.flipud(data.reshape(h, w)) * abs(scale)
    else:
        with Image.open(path) as image:
            value = np.array(image)
    if value.ndim != 2:
        raise ValueError(f"{path}: expected H x W disparity or mask, got {value.shape}")
    return value.astype(np.float32, copy=False)


def read_rgb(path):
    with Image.open(path) as image:
        if image.mode.startswith(("I", "F")):
            raise ValueError(f"{path}: convert high-bit-depth images to 8-bit first")
        return np.array(image.convert("RGB"))


def records(args):
    if args.manifest:
        with args.manifest.open(encoding="utf-8-sig") as stream:
            for line_no, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict) or not row.get("left") or not row.get("right"):
                        raise ValueError("each row needs left and right")
                    yield {key: args.manifest.parent / row[key]
                           for key in ("left", "right", "disparity", "mask") if row.get(key)}
                except (ValueError, TypeError) as exc:
                    raise ValueError(f"{args.manifest}:{line_no}: {exc}") from exc
    else:
        yield {"left": args.left, "right": args.right, "disparity": args.gt}


def load_pair(row, gt_scale, include_zero):
    left, right = (read_rgb(row[k]) for k in ("left", "right"))
    if left.shape != right.shape:
        raise ValueError(f"Left and right shapes differ for {row['left']}")
    gt = valid = None
    if row.get("disparity"):
        gt = read_map(row["disparity"]) / gt_scale
        if gt.shape != left.shape[:2]:
            raise ValueError(f"GT and input shapes differ for {row['left']}")
        valid = np.isfinite(gt)
        if not include_zero:
            valid &= gt != 0
        if row.get("mask"):
            mask = read_map(row["mask"])
            if mask.shape != gt.shape:
                raise ValueError(f"Mask and GT shapes differ for {row['left']}")
            valid &= np.isfinite(mask) & (mask > 0)
        if not valid.any():
            raise ValueError(f"No valid GT pixels for {row['left']}")
    return left, right, gt, valid


def synthetic_pair(shift=8):
    # Non-multiple of 32 to exercise neural-network padding and restoration.
    rng = np.random.default_rng(42)
    gray = rng.integers(0, 256, (91, 287), dtype=np.uint8)
    left = np.repeat(gray[..., None], 3, axis=2)
    right = np.zeros_like(left)
    if not 0 < abs(shift) < gray.shape[1]:
        raise ValueError("Synthetic shift must be nonzero and smaller than the image width")
    gt = np.full(gray.shape, shift, np.float32)
    if shift > 0:
        right[:, :-shift] = left[:, shift:]
        gt[:, :shift] = 0
    else:
        right[:, -shift:] = left[:, :shift]
        gt[:, shift:] = 0
    return left, right, gt, gt != 0


@dataclass
class Metrics:
    pixels: int = 0
    matched: int = 0
    error_sum: float = 0.0
    bad: list = field(default_factory=lambda: [0, 0, 0])

    def add(self, prediction, gt, valid):
        if prediction.shape != gt.shape or valid.shape != gt.shape:
            raise ValueError("Prediction, GT and mask shapes must match")
        errors = np.abs(prediction[valid].astype(np.float64) - gt[valid])
        finite = np.isfinite(errors)
        self.pixels += errors.size
        self.matched += int(finite.sum())
        self.error_sum += float(errors[finite].sum())
        for index in range(3):
            self.bad[index] += int(np.count_nonzero(~finite | (errors > index + 1)))

    def merge(self, other):
        self.pixels += other.pixels
        self.matched += other.matched
        self.error_sum += other.error_sum
        self.bad = [a + b for a, b in zip(self.bad, other.bad)]

    def summary(self):
        return {
            "gt_pixels": self.pixels,
            "coverage_pct": 100 * self.matched / self.pixels if self.pixels else None,
            "epe_px": self.error_sum / self.matched if self.matched else None,
            **{f"bad{i+1}_pct": 100 * n / self.pixels if self.pixels else None
               for i, n in enumerate(self.bad)},
        }
