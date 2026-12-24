"""Score one local KITTI validation run on an explicit list of labeled image pairs."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.evaluate import check_prediction_paths, predictions, read_jsonl
from scripts.verify_r7 import DATA


def load_map(path, foreground=False):
    """Read disparities in pixels and object labels as a foreground indicator."""
    if path.suffix.lower() == ".npy":
        data = np.load(path, allow_pickle=False)
        if not foreground and data.dtype.kind != "f":
            raise ValueError(f"{path}: NPY disparity must be floating point in pixels")
    elif path.suffix.lower() == ".png":
        with Image.open(path) as image:
            if not foreground and image.mode not in ("I", "I;16", "I;16L", "I;16B"):
                raise ValueError(f"{path}: expected a 16-bit KITTI disparity PNG")
            data = np.array(image)
        if not foreground:
            data = data.astype(np.float64) / 256
    else:
        raise ValueError(f"{path}: expected PNG or NPY")
    if data.ndim != 2 or data.dtype.kind not in "buif":
        raise ValueError(f"{path}: expected one numeric H x W channel")
    if foreground:
        if not np.isfinite(data).all() or (data < 0).any():
            raise ValueError(f"{path}: expected finite, nonnegative foreground labels")
        return data > 0
    return data.astype(np.float64, copy=False)


def frame_counts(pred, noc, all_gt, foreground=None):
    if any(m.shape != pred.shape for m in (noc, all_gt, foreground) if m is not None):
        raise ValueError("All maps must share the original image shape")
    n_valid = np.isfinite(noc) & (noc > 0)
    valid = np.isfinite(all_gt) & (all_gt > 0)
    if not valid.any() or (n_valid & ~valid).any():
        raise ValueError("Expected valid GT and a non-occluded subset")
    # A PNG and a floating point export can differ by one quantization step.
    if np.any(np.abs(noc[n_valid] - all_gt[n_valid]) > 1.0 / 256):
        raise ValueError("Non-occluded and all GT values disagree on the shared domain")
    if not np.isfinite(pred[valid]).all():
        raise ValueError("Expected finite predictions at every valid GT pixel")

    counts = Counter()
    for name, gt, mask in (("noc", noc, n_valid), ("all", all_gt, valid)):
        err = np.abs(pred[mask] - gt[mask])
        counts[name + "_pixels"] = err.size
        if foreground is None:
            counts[name + "_bad3"] = int((err > 3).sum())
            counts[name + "_error_sum_px"] = float(err.sum())
        else:
            bad = (err > 3) & (err > 0.05 * gt[mask])
            fg = foreground[mask]
            counts[name + "_d1"] = int(bad.sum())
            counts[name + "_fg_pixels"] = int(fg.sum())
            counts[name + "_fg_d1"] = int((bad & fg).sum())
    return counts


def evaluate_kitti(year, manifest, prediction_dir=None, paper_counts=False):
    rows = read_jsonl(manifest)
    if year not in (2012, 2015) or not rows:
        raise ValueError("Choose 2012 or 2015 and a nonempty validation manifest")
    if paper_counts:
        protocol = json.loads((DATA / "protocol.json").read_text(encoding="utf-8"))
        count = protocol["public_benchmarks"][f"kitti{year}"]["val"]
        if len(rows) != count:
            raise ValueError(f"KITTI-{year}: expected {count} validation pairs")
    fields = ["id", "gt_noc", "gt_all"]
    if year == 2015:
        fields.append("foreground")
    fields.extend(["left", "right"] if prediction_dir else ["prediction"])
    for row in rows:
        if row.get("split") != "val" or not all(isinstance(row.get(k), str) and row[k].strip() for k in fields):
            raise ValueError(f"Each validation row requires split=val and {', '.join(fields)}")
        if row.get("demo_only"):
            raise ValueError("Select labeled KITTI validation pairs for evaluation")
        if prediction_dir and "prediction" in row:
            raise ValueError("Choose either --predictions or per-row prediction paths")
    root = manifest.parent
    paths = (list(predictions(prediction_dir, rows, manifest, allow_demo=False)) if prediction_dir
             else [root / r["prediction"] for r in rows])
    if len({r["id"].strip() for r in rows}) != len(rows):
        raise ValueError("Duplicate id in validation list")
    for key in ("gt_all", "gt_noc"):
        if len({(root / r[key]).resolve() for r in rows}) != len(rows):
            raise ValueError(f"Duplicate {key} in validation list")
    labels = ("gt_all", "gt_noc", "foreground") if year == 2015 else ("gt_all", "gt_noc")
    check_prediction_paths({f"KITTI-{year}": paths}, (root / r[k] for r in rows for k in labels))

    totals = Counter()
    frames = []
    for row, path in zip(rows, paths):
        foreground = load_map(root / row["foreground"], True) if year == 2015 else None
        counts = frame_counts(load_map(path), load_map(root / row["gt_noc"]),
                              load_map(root / row["gt_all"]), foreground)
        totals.update(counts)
        frames.append(dict(id=row["id"], prediction=str(path), **counts))

    metrics = {}
    for area in ("noc", "all"):
        n = totals[area + "_pixels"]
        if year == 2012:
            metrics[f"k12_{area}_bad3_pct"] = 100 * totals[area + "_bad3"] / n if n else None
            metrics[f"k12_{area}_avgerr_px"] = totals[area + "_error_sum_px"] / n if n else None
        else:
            nf = totals[area + "_fg_pixels"]
            metrics[f"k15_{area}_d1_fg_pct"] = 100 * totals[area + "_fg_d1"] / nf if nf else None
            metrics[f"k15_{area}_d1_all_pct"] = 100 * totals[area + "_d1"] / n if n else None
    return dict(year=year, split="val", pairs=len(rows), manifest_sha256=sha256(manifest.read_bytes()).hexdigest(),
                metrics=metrics, counts=dict(totals), frames=frames)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, choices=(2012, 2015), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, help="TCAStereo or baseline output directory")
    parser.add_argument("--paper-counts", action="store_true", help="Require the Table 5 validation count")
    parser.add_argument("--output", type=Path, help="New JSON file with metrics and per-frame counts")
    args = parser.parse_args()
    report = evaluate_kitti(args.year, args.manifest, args.predictions, args.paper_counts)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            print(json.dumps(report, indent=2, allow_nan=False), file=stream)
    print(json.dumps(report["metrics"], indent=2, allow_nan=False))
