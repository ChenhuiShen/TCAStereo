"""Check both disparity signs on deterministic rectified pairs with known shifts."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .data import synthetic_pair
from .run import parse_args, run
from .weights import CLASSICAL, SUBMODULES


def check(output, methods):
    """Fail per direction. An accurate positive shift cannot mask a wrong sign."""
    records = []
    failures = []
    for method in methods:
        folder = output / method
        lines = (folder / "frames.jsonl").read_text(encoding="utf-8").splitlines()
        if len(lines) != 2:
            raise ValueError(f"{method}: expected two shifts")
        for line, shift in zip(lines, (8, -8)):
            frame = json.loads(line)
            if frame["shift_px"] != shift:
                raise ValueError(f"{method}: unexpected shift order")
            pred = np.load(folder / frame["output"], allow_pickle=False)
            _, _, gt, valid = synthetic_pair(shift)
            if pred.shape != gt.shape or pred.dtype != np.float32:
                raise ValueError(f"{method}: expected {gt.shape} float32, got {pred.shape} {pred.dtype}")
            finite = valid & np.isfinite(pred)
            coverage = 100 * finite.sum() / valid.sum()
            median = float(np.median(pred[finite])) if finite.any() else None
            epe = float(np.mean(np.abs(pred[finite] - gt[finite]), dtype=np.float64)) if finite.any() else None
            # Synthetic geometry sanity bounds, independent of any paper scores.
            passed = (coverage >= 60 and median is not None and abs(median - shift) <= 2
                      and epe <= (1 if shift == 8 else 2))
            if not passed:
                failures.append(f"{method} ({shift:+d} px)")
            records.append(dict(method=method, shift_px=shift,
                                median_px=round(median, 5) if median is not None else None,
                                epe_px=round(epe, 5) if epe is not None else None,
                                coverage_pct=round(coverage, 4), passed=passed))

    path = output / "signed_check.csv"
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    if failures:
        raise RuntimeError(f"Failed {', '.join(failures)}. See {path}")
    print(f"Verified {len(records)} signed shifts. See {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choices = [*CLASSICAL, *SUBMODULES]
    parser.add_argument("--methods", nargs="+", choices=choices, default=choices)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--iters", type=int, default=6)
    parser.add_argument("--max-disp", type=int, default=32)
    opts = parser.parse_args()
    args = parse_args(["--synthetic", "--methods", *opts.methods, "--device", opts.device,
                       "--bidirectional", "--max-disp", str(opts.max_disp), "--iters", str(opts.iters)])
    if opts.output is not None:
        args.output = opts.output
    run(args)
    check(args.output, args.methods)


if __name__ == "__main__":
    main()
