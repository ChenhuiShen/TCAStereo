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


def reference_map(path, mask_path=None, gt_scale=1.0, include_zero=False, gt_convention="left-right"):
    """Convert GT once to the left-minus-right pixel grid used by the networks."""
    if gt_convention not in ("left-right", "right-left"):
        raise ValueError("gt_convention must be left-right or right-left")
    if not np.isfinite(gt_scale) or gt_scale <= 0:
        raise ValueError("gt-scale must be finite and positive")
    gt = read_map(path) / gt_scale
    if gt_convention == "right-left":
        gt = -gt
    valid = np.isfinite(gt)
    if not include_zero:
        valid &= gt != 0
    if mask_path is not None:
        mask = read_map(mask_path)
        if mask.shape != gt.shape:
            raise ValueError(f"Mask and GT shapes differ for {path}")
        valid &= np.isfinite(mask) & (mask > 0)
    return gt, valid


def boundary_mask(gt, valid):
    """Mark both endpoints once for each finite, valid 4-neighbor jump > 3 px."""
    if gt.ndim != 2 or gt.shape != valid.shape:
        raise ValueError("Expected a reference disparity and mask on the same H x W grid")
    keep = np.isfinite(gt) & valid.astype(bool)
    boundary = np.zeros_like(keep)
    for a, b in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
        with np.errstate(invalid="ignore"):
            edges = keep[a] & keep[b] & (np.abs(gt[a] - gt[b]) > 3.0)
        boundary[a] |= edges
        boundary[b] |= edges
    return boundary


def load_pair(row, gt_scale, include_zero, gt_convention="left-right"):
    left, right = (read_rgb(row[k]) for k in ("left", "right"))
    if left.shape != right.shape:
        raise ValueError(f"Left and right shapes differ for {row['left']}")
    gt = valid = None
    if row.get("disparity"):
        gt, valid = reference_map(row["disparity"], row.get("mask"), gt_scale, include_zero, gt_convention)
        if gt.shape != left.shape[:2]:
            raise ValueError(f"GT and input shapes differ for {row['left']}")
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


@dataclass
class StereoMetrics:
    """Pool error sums and counts independently on the full and boundary domains."""

    overall: Metrics = field(default_factory=Metrics)
    boundary: Metrics = field(default_factory=Metrics)
    empty_boundary_frames: int = 0

    def add(self, prediction, gt, valid, boundary=None):
        valid = valid.astype(bool) & np.isfinite(gt)
        if boundary is None:
            boundary = boundary_mask(gt, valid)
        elif boundary.shape != gt.shape:
            raise ValueError("Boundary mask must share the reference grid")
        boundary = boundary & valid
        self.overall.add(prediction, gt, valid)
        self.boundary.add(prediction, gt, boundary)
        self.empty_boundary_frames += int(not boundary.any())

    def merge(self, other):
        self.overall.merge(other.overall)
        self.boundary.merge(other.boundary)
        self.empty_boundary_frames += other.empty_boundary_frames

    def summary(self):
        all_pixels, edge = self.overall, self.boundary
        return dict(
            **all_pixels.summary(),
            error_sum_px=all_pixels.error_sum,
            finite_predictions=all_pixels.matched,
            invalid_predictions=all_pixels.pixels - all_pixels.matched,
            boundary_pixels=edge.pixels,
            boundary_finite_predictions=edge.matched,
            boundary_invalid_predictions=edge.pixels - edge.matched,
            boundary_error_sum_px=edge.error_sum,
            boundary_coverage_pct=edge.summary()["coverage_pct"],
            b_epe_px=edge.summary()["epe_px"],
            empty_boundary_frames=self.empty_boundary_frames,
        )
