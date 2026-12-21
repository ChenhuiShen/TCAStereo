"""Rescore exported reference maps, fixed predictions and SGM screening on the left grid."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import tempfile

import numpy as np

from baselines.data import boundary_mask, read_map, reference_map, StereoMetrics
from scripts.evaluate import read_jsonl, write_table
from scripts.verify_r7 import DATA, perturbations

PROTOCOL = json.loads((DATA / "protocol.json").read_text(encoding="utf-8"))
GRID = perturbations(PROTOCOL)


def screen(gt, valid, sgm):
    common = valid & np.isfinite(sgm)
    total = int(common.sum())
    if not total:
        raise ValueError("SGM screening requires a common valid pixel")
    bad = int((np.abs(sgm[common].astype(np.float64) - gt[common]) > 3).sum())
    return dict(evaluated_pixels=total, bad3_pixels=bad, bad3_pct=100 * bad / total,
                rejected=100 * bad > 5 * total)


def sensitivity(gt, valid, maps):
    """Return the all-map intersection and per-pixel RMS over all perturbations."""
    domain = valid.copy()
    squared = np.zeros(gt.shape, dtype=np.float64)
    n = 0
    for disp, mask in maps:
        domain &= mask
        d = disp[domain].astype(np.float64) - gt[domain]
        squared[domain] += d * d
        n += 1
    if n != len(GRID):
        raise ValueError(f"Expected {len(GRID)} perturbed references")
    rms = np.full_like(squared, np.nan)
    rms[domain] = np.sqrt(squared[domain] / n)
    return domain, rms


class Residuals:
    """Spool absolute errors to disk for a pooled linear percentile."""

    def __init__(self, path):
        self.path = path
        self.count = 0
        self.abs_sum = self.square_sum = 0.0

    def add(self, values):
        if values.size:
            values = np.abs(values.astype(np.float64))
            self.count += values.size
            self.abs_sum += float(values.sum())
            self.square_sum += float(np.square(values).sum())
            with self.path.open("ab") as f:
                values.tofile(f)

    def summary(self):
        p95 = None
        if self.count:
            data = np.memmap(self.path, dtype=np.float64, mode="r+")
            p95 = float(np.percentile(data, 95, overwrite_input=True))
            del data
        return dict(pixels=self.count, abs_sum_px=self.abs_sum, square_sum_px2=self.square_sum,
                    mae_px=self.abs_sum / self.count if self.count else None,
                    rmse_px=(self.square_sum / self.count) ** 0.5 if self.count else None, p95_px=p95)


def analyze(manifest, output, convention="right-left", include_zero=False):
    if output.exists():
        raise FileExistsError(output)
    rows = read_jsonl(manifest)
    if not rows:
        raise ValueError("Provide a nonempty manifest")
    root = manifest.parent
    scores = defaultdict(StereoMetrics)
    domains = defaultdict(lambda: [0, 0])
    screening = []
    coverage = []
    method_sets = {}
    with tempfile.TemporaryDirectory() as tmp:
        errors = defaultdict(lambda: Residuals(Path(tmp) / str(len(errors))))
        for index, row in enumerate(rows):
            def ref(item):
                if isinstance(item, str):
                    item = {"disparity": item}
                d, ok = reference_map(root / item["disparity"], root / item["mask"] if item.get("mask") else None,
                                      item.get("scale", 1.0), include_zero, item.get("convention", convention))
                if d.shape != gt.shape:
                    raise ValueError(f"Reference size mismatch at {index}")
                return d, ok

            gt, valid = reference_map(root / row["disparity"], root / row["mask"] if row.get("mask") else None,
                                      row.get("scale", 1.0), include_zero, row.get("convention", convention))
            boundary = boundary_mask(gt, valid)
            predictions = {k: read_map(root / path) for k, path in row.get("predictions", {}).items()}

            def score(setting, target, domain):
                if method_sets.setdefault(setting, set(predictions)) != set(predictions):
                    raise ValueError(f"Use the same method set across {setting} frames")
                domains[setting][0] += int(domain.sum())
                domains[setting][1] += int((domain & boundary).sum())
                for name, pred in predictions.items():
                    if pred.shape != gt.shape or not np.isfinite(pred[domain]).all():
                        raise ValueError(f"{name} requires finite predictions on the shared grid")
                    scores[setting, name].add(pred, target, domain, boundary)

            def compare(protocol, other, other_valid):
                common = valid & other_valid
                diff = other[common].astype(np.float64) - gt[common]
                is_edge = boundary[common]
                for label, values in (("overall", diff), ("boundary", diff[is_edge]),
                                      ("non_boundary", diff[~is_edge])):
                    errors[protocol, label].add(values)
                return common

            def iter_maps(items):
                for item in items:
                    other, ok = ref(item)
                    compare("joint_perturbation", other, ok)
                    yield other, ok

            scene = row.get("scene_id", "")
            independent = ref(row["independent"]) if row.get("independent") else None
            rejected = row.get("subset") == "rejected"
            if row.get("sgm"):
                sgm, sgm_ok = ref(row["sgm"])
                counts = screen(gt, valid & sgm_ok, sgm)
                rejected = counts["rejected"]
                screening.append(dict(index=index, scene_id=scene, **counts))
            if rejected:
                if predictions and independent is None:
                    raise ValueError("Rejected-pair scoring uses an independent reference")
                if independent is not None:
                    target, ok = independent
                    boundary = boundary_mask(target, ok)
                    score("rejected_independent", target, ok)
                continue
            score("retained_projected", gt, valid)
            if independent is not None:
                target, ok = independent
                common = compare("independent_reconstruction", target, ok)
                score("replacement_projected", gt, common)
                score("replacement_independent", target, common)
            if row.get("perturbations") is not None:
                domain, rms = sensitivity(gt, valid, iter_maps(row["perturbations"]))
                score("joint", gt, domain)
                coverage.append(dict(index=index, scene_id=scene, valid=int(valid.sum()),
                                     joint=int(domain.sum()), joint_boundary=int((domain & boundary).sum())))
                for name, band in (("low", rms <= 0.25), ("medium", (rms > 0.25) & (rms <= 0.35)),
                                   ("high", rms > 0.35)):
                    score(name, gt, domain & band)

        output.mkdir(parents=True)
        if errors:
            write_table(output / "agreement.csv", [
                dict(protocol=p, region=r, **values.summary()) for (p, r), values in errors.items()])
    if coverage:
        write_table(output / "joint_coverage.csv", coverage)
    if screening:
        write_table(output / "screening.csv", screening)
    if scores:
        write_table(output / "scores.csv", [
            dict(setting=k, method=m, **values.summary()) for (k, m), values in scores.items()])
    if domains:
        report = []
        for name, (n, b) in domains.items():
            base, base_edge = domains["joint"] if name in ("low", "medium", "high") else (0, 0)
            report.append(dict(setting=name, pixels=n, boundary_pixels=b,
                               band_coverage_pct=100 * n / base if base else None,
                               band_boundary_coverage_pct=100 * b / base_edge if base_edge else None))
        write_table(output / "domains.csv", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--manifest", type=Path)
    mode.add_argument("--grid", action="store_true", help="Print the 36 perturbation settings in input order")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--gt-convention", choices=("left-right", "right-left"), default="right-left")
    parser.add_argument("--include-zero", action="store_true")
    args = parser.parse_args()
    if args.grid:
        print("index,normal_mm,axis,translation_mm,right_cx_px")
        for i, row in enumerate(GRID):
            print(i, *row, sep=",")
    elif args.output:
        analyze(args.manifest, args.output, args.gt_convention, args.include_zero)
    else:
        parser.error("Supply --output for a manifest")
