"""Check the SPECK3D scores in R7 Tables R4.1a/b against the paired results in Table 7."""

import argparse
import csv
from decimal import Decimal
from itertools import product
import json
from pathlib import Path
import re
from statistics import mean


DATA = Path(__file__).resolve().parents[1] / "results" / "r7"
SCENES = tuple(f"S{i:02d}" for i in range(1, 22))
METHODS = ("Selective-IGEV", "TCAStereo")
SEEDS = tuple(f"seed_{i}" for i in range(5))
# The Mean rows of R4.1a and R4.1b, in method order. These also check seed order.
FOOTERS = {
    "epe_px": ("0.5558 0.5632 0.5569 0.5624 0.5617", "0.4761 0.4835 0.4949 0.5029 0.4926"),
    "b_epe_px": ("1.2869 1.2916 1.2276 1.3067 1.2872", "1.0726 1.0389 1.0801 1.0824 1.1260"),
}


def _read(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, []) != list(fields):
            raise ValueError(f"{path.name}: unexpected columns")
        return list(reader)


def _check_pdf(page, metric, rows):
    """Match pairs in printed order, including the footer, signs and four decimals."""
    compact = "".join(page.split()).replace("−", "-")
    for scene, (s, t) in rows.items():
        delta = Decimal(t[-1]) - Decimal(s[-1])
        printed = f"{scene}S{''.join(s)}{delta:+.4f}T{''.join(t)}"
        if compact.count(printed) != 1:
            raise ValueError(f"R4.1 {metric} {scene}: PDF differs from scene scores")


def verify_scene_seeds(directory=DATA, pages=None):
    """Recalculate 84 five-seed means and compare 42 signed differences exactly.

    Optional pages maps physical pages 22 and 23 of the R7 submission to extracted text.
    """
    directory = Path(directory)
    records = _read(directory / "scene_seed_scores.csv", ("scene_id", "metric", "method", *SEEDS, "mean"))
    scores = {}
    for scene, metric, method, *values in records:
        key = scene, metric, method
        if key in scores:
            raise ValueError(f"Duplicate scene score {key}")
        if len(values) != 6 or not all(re.fullmatch(r"\d+\.\d{4}", v) for v in values):
            raise ValueError(f"Expected five scores and a mean at four decimals for {key}")
        if mean(map(Decimal, values[:-1])) != Decimal(values[-1]):
            raise ValueError(f"Five-seed mean differs for {key}")
        scores[key] = values
    if set(scores) != set(product(SCENES, FOOTERS, METHODS)):
        raise ValueError("Expected both methods and both metrics for every scene S01–S21")

    paired = _read(directory / "07_scene_deltas.csv", ("scene_id", "delta_epe_px", "delta_b_epe_px"))
    if [r[0] for r in paired] != list(SCENES) or any(len(r) != 3 for r in paired):
        raise ValueError("Expected two signed differences per scene in Table 7 order")

    means = {}
    for column, (metric, footers) in enumerate(FOOTERS.items(), start=1):
        rows = {}
        for row in paired:
            scene = row[0]
            s, t = rows[scene] = [scores[scene, metric, m] for m in METHODS]
            delta = Decimal(t[-1]) - Decimal(s[-1])
            if f"{delta:+.4f}" != row[column]:
                raise ValueError(f"Table 7 difference disagrees for {scene} {metric}")

        means[metric] = {}
        rows["Mean"] = []
        for method, footer in zip(METHODS, footers):
            by_seed = [mean(Decimal(scores[scene, metric, method][i]) for scene in SCENES)
                       for i in range(len(SEEDS))]
            if by_seed != list(map(Decimal, footer.split())):
                raise ValueError(f"Per-seed scene means differ for {method} {metric}")
            means[metric][method] = [float(x) for x in by_seed]
            rows["Mean"].append([f"{x:.4f}" for x in (*by_seed, mean(by_seed))])
        if pages is not None:
            _check_pdf(pages[21 + column], metric, rows)

    report = dict(seed_scores=len(scores) * len(SEEDS), five_seed_means=len(scores),
                  paired_differences=len(paired) * len(FOOTERS), equal_scene_means_by_seed=means)
    if pages is not None:
        report["pdf_verified"] = True
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", type=Path, help="R7 submission PDF including the response tables")
    args = parser.parse_args()
    pages = None
    if args.paper:
        from pypdf import PdfReader
        pdf = PdfReader(args.paper)
        pages = {n: pdf.pages[n - 1].extract_text() for n in (22, 23)}
    print(json.dumps(verify_scene_seeds(pages=pages), indent=2))
