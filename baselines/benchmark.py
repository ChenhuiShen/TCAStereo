"""Run a fixed-resolution comparison on one ordered validation manifest."""

import argparse
import csv
import json
from pathlib import Path

from scripts.evaluate import evaluate, read_jsonl
from scripts.evaluate_kitti import evaluate_kitti
from scripts.verify_r7 import DATA
from .run import parse_args, run
from .weights import CLASSICAL, SUBMODULES


# Methods in the corresponding R7 tables that have local inference adapters.
PRESETS = {
    "sceneflow": ("dlnr", "mcstereo", "selective", "mocha", "igevpp"),
    "speck3d": ("mocha", "selective", "dlnr", "igevpp"),
    "kitti2012": ("mocha", "mcstereo", "igevpp", "selective"),
    "kitti2015": ("mocha", "mcstereo", "igevpp", "selective"),
}


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=PRESETS, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory")
    parser.add_argument("--methods", nargs="+", choices=[*CLASSICAL, *SUBMODULES])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--iters", type=int, default=32)
    parser.add_argument("--weights-dir", type=Path)
    parser.add_argument("--custom-weights", action="store_true")
    parser.add_argument("--paper-counts", action="store_true", help="Check the R7 KITTI validation count")
    parser.add_argument("--gt-convention", choices=("right-left", "left-right"))
    parser.add_argument("--gt-scale", type=float, default=1)
    parser.add_argument("--include-zero", action="store_true", help="Enable only with valid zero labels")
    args = parser.parse_args(argv)
    methods = args.methods or PRESETS[args.dataset]
    if args.dataset.startswith("kitti"):
        if args.gt_convention or args.include_zero or args.gt_scale != 1:
            parser.error("KITTI uses fixed left-right labels and 16-bit PNG / 256 or float NPY")
        if any(m in CLASSICAL for m in methods):
            parser.error("KITTI scoring requires dense finite predictions. Use baselines.run for sparse output.")
    elif args.paper_counts:
        parser.error("--paper-counts applies to KITTI only")
    signed = args.dataset == "speck3d"
    if signed and any(m in ("bm", "sgbm") for m in methods):
        parser.error("For BM/SGBM on 640 px images use baselines.run with a smaller signed range")
    settings = ["--methods", *methods, "--manifest", str(args.manifest), "--device", args.device,
                "--iters", str(args.iters), "--warmup", "1", "--output", str(args.output / "predictions"),
                "--gt-scale", str(args.gt_scale), "--gt-convention",
                args.gt_convention or ("right-left" if signed else "left-right")]
    if signed:
        settings += ["--bidirectional", "--max-disp", "512"]
    else:
        settings += ["--max-disp", "192", "--num-disp", "192"]
    if args.include_zero:
        settings.append("--include-zero")
    if args.weights_dir:
        settings += ["--weights-dir", str(args.weights_dir)]
    if args.custom_weights:
        if not args.weights_dir:
            parser.error("Pass --weights-dir with --custom-weights")
        settings.append("--custom-weights")
    return args, parse_args(settings)


def benchmark(args, inference):
    rows = read_jsonl(args.manifest)
    kitti = args.dataset.startswith("kitti")
    required = ["left", "right", "id", "gt_noc", "gt_all"] if kitti else ["left", "right", "disparity"]
    if args.dataset == "kitti2015":
        required.append("foreground")
    if not rows:
        raise ValueError("Empty manifest")
    if args.paper_counts:
        protocol = json.loads((DATA / "protocol.json").read_text(encoding="utf-8"))
        expected = protocol["public_benchmarks"][args.dataset]["val"]
        if len(rows) != expected:
            raise ValueError(f"{args.dataset} expects {expected} validation pairs")
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"Row {index}: expected a JSON object")
        if row.get("demo_only") or row.get("split", "val") not in ("val", "test"):
            raise ValueError(f"Row {index}: expected held-out samples")
        if kitti and (row.get("split") != "val" or "prediction" in row):
            raise ValueError(f"Row {index}: KITTI requires split=val with image paths")
        if not all(row.get(field) for field in required):
            raise ValueError(f"Row {index} requires {', '.join(required)}")

    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "benchmark.json").write_text(
        json.dumps(dict(vars(args), methods=inference.methods), indent=2, default=str), encoding="utf-8")
    run(inference)
    folders = {m: inference.output / m for m in inference.methods}
    scores = args.output / "scores"
    if not kitti:
        evaluate(args.manifest, folders, scores, gt_scale=inference.gt_scale,
                 gt_convention=inference.gt_convention, include_zero=inference.include_zero,
                 strict=all(m in SUBMODULES for m in folders))
    else:
        scores.mkdir()
        summary = []
        for method, folder in folders.items():
            report = evaluate_kitti(int(args.dataset[-4:]), args.manifest, folder, args.paper_counts)
            (scores / f"{method}.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
            summary.append(dict(method=method, pairs=report["pairs"], **report["metrics"]))
        with (scores / "summary.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=summary[0])
            writer.writeheader()
            writer.writerows(summary)
    print(f"Scores: {scores / 'summary.csv'}")


if __name__ == "__main__":
    benchmark(*options())
