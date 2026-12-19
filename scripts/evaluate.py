"""Score saved TCAStereo and baseline disparities against the same ordered manifest."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from baselines.data import Metrics, read_map


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def predictions(directory, rows, manifest, allow_demo):
    """Check input provenance to catch reordered or stale output directories."""
    report = directory / "frames.jsonl"
    if report.is_file():
        entries = read_jsonl(report)
        if len(entries) != len(rows):
            raise ValueError(f"{directory}: prediction count differs from manifest")
    else:
        if len(list(directory.glob("*_alignment.json"))) != len(rows):
            raise ValueError(f"{directory}: expected one TCAStereo report per frame")
        entries = None
    for i, row in enumerate(rows):
        if entries is None:
            stem = f"{i:06d}_{Path(row['left']).stem}"
            entry = json.loads((directory / f"{stem}_alignment.json").read_text(encoding="utf-8"))
            if entry.get("demo_only") and not allow_demo:
                raise ValueError("Synthetic weights detected. Use --allow-demo only for pipeline checks")
            path = directory / f"{stem}_disparity.npy"
        else:
            entry = entries[i]
            path = directory / entry["output"]
        for key in ("left", "right"):
            if Path(entry[key]).resolve() != (manifest.parent / row[key]).resolve():
                raise ValueError(f"{directory}: frame {i} {key} path/order mismatch")
        yield path


def evaluate(manifest, methods, output, gt_scale=1.0, include_zero=False, allow_demo=False):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    if not np.isfinite(gt_scale) or gt_scale <= 0:
        raise ValueError("gt-scale must be finite and positive")
    rows = read_jsonl(manifest)
    if not rows or not methods:
        raise ValueError("Need a nonempty validation manifest and at least one method")
    for i, row in enumerate(rows):
        if not all(row.get(key) for key in ("left", "right", "disparity")):
            raise ValueError(f"Row {i} needs left, right and disparity")
        if row.get("split", "val") != "val":
            raise ValueError("Expected a validation-only manifest. Do not combine train and val")
    methods = {name: directory.resolve() for name, directory in methods.items()}
    if len(set(methods.values())) != len(methods):
        raise ValueError("Duplicate prediction directory")
    files = {key: list(predictions(folder, rows, manifest, allow_demo)) for key, folder in methods.items()}
    totals = {key: Metrics() for key in methods}
    scenes = defaultdict(Metrics)
    frames = []
    for index, row in enumerate(rows):
        gt = read_map(manifest.parent / row["disparity"]) / gt_scale
        valid = np.isfinite(gt)
        if not include_zero:
            valid &= gt != 0
        if row.get("mask"):
            mask = read_map(manifest.parent / row["mask"])
            if mask.shape != gt.shape:
                raise ValueError(f"Mask size mismatch at frame {index}")
            valid &= np.isfinite(mask) & (mask > 0)
        if not valid.any():
            raise ValueError(f"No valid pixels at frame {index}")
        scene = row.get("scene_id", "unassigned")
        for key, paths in files.items():
            disp = read_map(paths[index])
            frame = Metrics()
            frame.add(disp, gt, valid)
            totals[key].merge(frame)
            scenes[key, scene].merge(frame)
            frames.append(dict(method=key, scene_id=scene, index=index, left=row["left"],
                               prediction=str(paths[index]), **frame.summary()))
    summary = [dict(method=k, frames=len(rows), **metric.summary()) for k, metric in totals.items()]
    by_scene = [dict(method=k, scene_id=s, **metric.summary()) for (k, s), metric in scenes.items()]
    metadata = dict(manifest=str(manifest), manifest_sha256=sha256(manifest.read_bytes()).hexdigest(),
                    gt_scale=gt_scale, include_zero=include_zero, allow_demo=allow_demo,
                    predictions={k: str(v) for k, v in methods.items()})
    output.mkdir(parents=True, exist_ok=False)
    write_table(output / "summary.csv", summary)
    write_table(output / "scenes.csv", by_scene)
    write_table(output / "frames.csv", frames)
    (output / "evaluation.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2, allow_nan=False))
    return summary


def aggregate(folders, output):
    """Combine per-run scalars only after checking the dataset and scoring settings."""
    if len(folders) < 2 or len({p.resolve() for p in folders}) != len(folders):
        raise ValueError("Supply at least two distinct evaluation directories")
    settings = None
    scores = defaultdict(list)
    sources = set()
    for folder in folders:
        config = json.loads((folder / "evaluation.json").read_text(encoding="utf-8"))
        current = (config["manifest_sha256"], config["gt_scale"], config["include_zero"],
                   config["allow_demo"], sorted(config["predictions"]))
        if settings is not None and current != settings:
            raise ValueError("Inconsistent manifest, method names or evaluation settings across runs")
        settings = current
        for path in config["predictions"].values():
            if path in sources:
                raise ValueError(f"Cannot count the same predictions twice: {path}")
            sources.add(path)
        with (folder / "summary.csv").open(encoding="utf-8", newline="") as stream:
            results = list(csv.DictReader(stream))
        if sorted(row["method"] for row in results) != sorted(config["predictions"]):
            raise ValueError(f"Missing or repeated method in {folder}")
        for row in results:
            scores[row["method"]].append(row)
    summaries = []
    for key, results in scores.items():
        if len(results) != len(folders):
            raise ValueError(f"Incomplete results for {key}")
        result = dict(method=key, runs=len(results))
        for field in ("coverage_pct", "epe_px", "bad1_pct", "bad2_pct", "bad3_pct"):
            if any(not r[field] for r in results):
                # EPE is undefined if one run has no finite predictions.
                result[field + "_mean"] = result[field + "_sd"] = None
                continue
            values = [float(r[field]) for r in results]
            result[field + "_mean"] = mean(values)
            result[field + "_sd"] = stdev(values)
        summaries.append(result)
    output.mkdir(parents=True, exist_ok=False)
    write_table(output / "mean_std.csv", summaries)
    (output / "runs.json").write_text(json.dumps([str(p) for p in folders], indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--manifest", type=Path, help="Validation JSONL in inference order")
    mode.add_argument("--runs", type=Path, nargs="+", help="Aggregate independent scored runs")
    parser.add_argument("--predictions", nargs="+", metavar="NAME=DIR")
    parser.add_argument("--gt-scale", type=float, default=1.0)
    parser.add_argument("--include-zero", action="store_true")
    parser.add_argument("--allow-demo", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.runs:
        if args.predictions or args.gt_scale != 1 or args.include_zero or args.allow_demo:
            parser.error("--runs uses settings from each evaluation directory")
        aggregate(args.runs, args.output)
        return
    if not args.predictions:
        parser.error("--manifest requires --predictions NAME=DIR ...")
    methods = {}
    for pair in args.predictions:
        name, _, path = pair.partition("=")
        if not name or not path or name in methods:
            parser.error("Use unique NAME=DIR entries")
        methods[name] = Path(path).resolve()
    evaluate(args.manifest, methods, args.output, args.gt_scale, args.include_zero, args.allow_demo)


if __name__ == "__main__":
    main()
