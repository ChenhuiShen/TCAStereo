"""Evaluate rectified pairs. Examples and environment instructions are in baselines/README.md."""

import argparse
import csv
from datetime import datetime
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np
from PIL import Image

from scripts.run_record import git_revision, record_run
from .data import StereoMetrics, load_pair, records, synthetic_pair
from .models import NETWORKS, deep_predictor, opencv_predictor
from .weights import CLASSICAL, DEFAULT_DIR, ROOT, SUBMODULES, WEIGHTS, verify


def predict_pair(predict, left, right, max_width):
    """Reduce memory on large images and restore the original pixel units."""
    height, width = left.shape[:2]
    if max_width is None or width <= max_width:
        return predict(left, right)
    size = (max_width, max(1, round(height * max_width / width)))
    pair = [np.array(Image.fromarray(image).resize(size, Image.Resampling.LANCZOS))
            for image in (left, right)]
    disp = predict(*pair)
    # Nearest preserves the invalid mask without spreading NaNs across edges.
    restored = Image.fromarray(disp).resize((width, height), Image.Resampling.NEAREST)
    return np.asarray(restored) * (width / max_width)


def run_one(method, args):
    target = args.output / method
    target.mkdir(parents=True)
    if method in NETWORKS:
        name, _, digest = WEIGHTS[method]
        path = args.weights_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run python -m baselines.weights --methods {method}")
        if not args.custom_weights:
            verify(path, digest)
        predict = deep_predictor(method, args.weights_dir, args.device, args.iters, args.max_disp,
                                 args.bidirectional)
    elif method in ("census", "zncc"):
        from .classical import predictor
        predict = predictor(method, args.min_disp, args.num_disp, args.block_size)
    else:
        predict = opencv_predictor(method, args.min_disp, args.num_disp, args.block_size)

    baseline = {"method": method}
    if method in NETWORKS:
        upstream = ROOT / "third_party" / SUBMODULES[method]
        baseline.update(submodule=SUBMODULES[method], revision=git_revision(upstream))
    record_run(target, args, None, {"checkpoint": path} if method in NETWORKS else {}, baseline=baseline)
    metrics = StereoMetrics()
    seconds = 0.0
    scored = count = 0
    rows = ([8, -8] if args.bidirectional else [8]) if args.synthetic else records(args)
    with (target / "frames.jsonl").open("w", encoding="utf-8") as report:
        for index, row in enumerate(rows):
            if args.synthetic:
                left, right, gt, valid = synthetic_pair(row)
                source = {"left": "synthetic", "right": "synthetic", "shift_px": row}
            else:
                left, right, gt, valid = load_pair(row, args.gt_scale, args.include_zero, args.gt_convention)
                source = {k: str(v.resolve()) for k, v in row.items() if v is not None}
            if index == 0:
                for _ in range(args.warmup):
                    predict_pair(predict, left, right, args.max_width)
            start = time.perf_counter()
            disp = predict_pair(predict, left, right, args.max_width)
            # predict() returns a CPU array, so CUDA copies have finished here.
            elapsed = time.perf_counter() - start
            if disp.shape != left.shape[:2]:
                raise ValueError(f"{method} returned {disp.shape} for {left.shape}")
            finite = np.isfinite(disp)
            if method in NETWORKS and not finite.all():
                raise ValueError(f"Non-finite network output for {source['left']}")
            frame = StereoMetrics()
            if gt is not None:
                frame.add(disp, gt, valid)
                metrics.merge(frame)
                scored += 1
            stem = f"{index:06d}"
            np.save(target / f"{stem}.npy", disp)
            # One fixed display scale per run. Reserve black for invalid matches.
            ratio = max(1, left.shape[1] / args.max_width) if args.max_width else 1
            scaled = (disp / ratio - args.min_disp) / args.num_disp
            preview = np.where(finite, 1 + 254 * np.clip(scaled, 0, 1), 0)
            Image.fromarray(preview.astype(np.uint8)).save(target / f"{stem}.png")
            entry = dict(source, output=f"{stem}.npy", ms=elapsed * 1000, **frame.summary())
            print(json.dumps(entry, ensure_ascii=False, allow_nan=False), file=report)
            count += 1
            seconds += elapsed
    if not count:
        raise ValueError("Empty input manifest")
    summary = dict(method=method, frames=count, gt_frames=scored,
                   mean_ms=1000 * seconds / count, **metrics.summary())
    (target / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary, allow_nan=False), flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=[*CLASSICAL, *NETWORKS], default=["bm", "sgbm"])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true", help="8 px shift, also -8 with --bidirectional")
    source.add_argument("--manifest", type=Path, help="JSONL with left, right and optional disparity, mask")
    source.add_argument("--left", type=Path)
    parser.add_argument("--right", type=Path)
    parser.add_argument("--gt", type=Path, help="Single-pair disparity in NPY, PFM or PNG")
    parser.add_argument("--gt-scale", type=float, default=1, help="Divide stored GT by this value, e.g. 256")
    parser.add_argument("--gt-convention", choices=("left-right", "right-left"), default="left-right")
    parser.add_argument("--include-zero", action="store_true", help="Treat zero disparity as valid GT")
    parser.add_argument("--output", type=Path, help="New run directory, defaults to out/baselines/<timestamp>")
    parser.add_argument("--warmup", type=int, default=0, help="Untimed repeats of the first pair")
    parser.add_argument("--max-width", type=int, help="Limit inference width and restore full-resolution disparity")
    parser.add_argument("--bidirectional", "--signed", action="store_true",
                        help="Signed d=x_left-x_right. Set --max-disp D for [-D,D) search")
    parser.add_argument("--min-disp", type=int, help="Classical search and display minimum (default 0)")
    parser.add_argument("--num-disp", type=int, help="Classical search and display width (default 128)")
    parser.add_argument("--block-size", type=int, default=9, help="Odd classical matching window size")
    parser.add_argument("--weights-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--custom-weights", action="store_true", help="Allow non-release weights with strict key checks")
    parser.add_argument("--device", default="cpu", help="Deep models only, e.g. cpu or cuda:0")
    parser.add_argument("--iters", type=int, default=32, help="Deep model iterations")
    parser.add_argument("--max-disp", type=int, help="D in pixels (default 192, signed synthetic test 32)")
    args = parser.parse_args(argv)
    if args.max_disp is None:
        args.max_disp = 32 if args.bidirectional and args.synthetic else 192
    if args.bidirectional:
        if args.min_disp is not None or args.num_disp is not None:
            parser.error("--bidirectional uses --max-disp alone to set the range")
        args.min_disp, args.num_disp = -args.max_disp, 2 * args.max_disp
    else:
        args.min_disp = 0 if args.min_disp is None else args.min_disp
        args.num_disp = 128 if args.num_disp is None else args.num_disp
    if bool(args.left) != bool(args.right) or (args.gt and not args.left):
        parser.error("use --left and --right together, optionally with --gt")
    if not np.isfinite(args.gt_scale) or args.gt_scale <= 0:
        parser.error("--gt-scale must be finite and positive")
    if len(args.methods) != len(set(args.methods)):
        parser.error("duplicate methods")
    if args.num_disp <= 0 or args.num_disp % 16 or args.max_disp <= 0 or args.max_disp % 32:
        parser.error("--num-disp and --max-disp must be positive multiples of 16 and 32 respectively")
    if args.block_size % 2 == 0 or not 5 <= args.block_size <= 255:
        parser.error("--block-size must be odd and in [5, 255]")
    if args.iters < 1 or args.warmup < 0:
        parser.error("--iters must be positive and --warmup nonnegative")
    if args.max_width is not None and args.max_width < 64:
        parser.error("--max-width must be at least 64")
    if args.output is None:
        args.output = ROOT / "out" / "baselines" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    return args


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    print(f"Run directory: {args.output.resolve()}", flush=True)
    (args.output / "config.json").write_text(json.dumps(vars(args), default=str, indent=2), encoding="utf-8")
    summaries = []
    for method in args.methods:
        if method in NETWORKS and len(args.methods) > 1:
            worker = multiprocessing.get_context("spawn").Process(target=run_one, args=(method, args))
            worker.start()
            worker.join()
            if worker.exitcode:
                raise SystemExit(f"{method} failed (exit {worker.exitcode}). See the error above.")
        else:
            run_one(method, args)
        summary = args.output / method / "summary.json"
        summaries.append(json.loads(summary.read_text(encoding="utf-8")))
    with (args.output / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=summaries[0].keys())
        writer.writeheader()
        writer.writerows(summaries)


def main():
    run(parse_args())


if __name__ == "__main__":
    main()
