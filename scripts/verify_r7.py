"""Recompute R7 arithmetic from the numeric tables or paired scene deltas."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "results" / "r7"
METRICS = ("epe_px", "b_epe_px")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def bootstrap(rows, seed=2026, draws=10000):
    """Equal scene weights. Each draw preserves the pairing of the two metrics."""
    if not rows or len({r["scene_id"] for r in rows}) != len(rows):
        raise ValueError("Expected one row per scene")
    delta = np.array([[float(r["delta_" + m]) for m in METRICS] for r in rows])
    if not np.isfinite(delta).all():
        raise ValueError("Scene differences must be finite")
    indices = np.random.default_rng(seed).integers(len(rows), size=(draws, len(rows)))
    ci = np.percentile(delta[indices].mean(axis=1), [2.5, 97.5], axis=0)
    result = dict(scenes=len(rows), seed=seed, draws=draws,
                  lower_on_both=int((delta < 0).all(axis=1).sum()))
    for j, m in enumerate(METRICS):
        result[m] = dict(mean=round(float(delta[:, j].mean()), 10),
                         lower=int((delta[:, j] < 0).sum()),
                         ci95=np.round(ci[:, j], 10).tolist())
    return result


def perturbations(protocol):
    p = protocol["speck3d"]["perturbations"]
    return list(itertools.product(p["normal_offsets_mm"], p["rectified_translation_axes"],
                                  p["translations_mm"], p["right_cx_shifts_px"]))


def check(actual, expected, label, decimals=8):
    if not np.allclose(actual, expected, rtol=0, atol=0.5 * 10 ** -decimals):
        raise ValueError(f"{label}: got {actual}, expected {expected}")


def verify(directory=DATA):
    protocol = json.loads((directory / "protocol.json").read_text(encoding="utf-8"))
    data = protocol["speck3d"]
    counts = {"01": 6, "02": 6, "03": 3, "04": 9, "05": 9, "06": 7, "07": 21,
              "08": 7, "09a": 4, "09bc": 22, "10": 6, "11": 3, "12": 5, "fig12": 8}
    tables = {}
    for name, count in counts.items():
        path, = directory.glob(name + "_*.csv")
        rows = read_csv(path)
        check(len(rows), count, name)
        for row in rows:
            for key, value in row.items():
                if key.endswith(("_px", "_pct", "_sd", "_s", "_m", "_g", "_gb")) and value != "":
                    if not np.isfinite(float(value)) or (key.endswith("_sd") and float(value) < 0):
                        raise ValueError(f"{path}: invalid {key} in {row}")
        tables[name] = rows
    n_train, n_test = (data[k]["pairs"] for k in ("train", "test"))
    check(n_train + n_test, data["retained_pairs"], "Retained pairs")
    check(len(set(perturbations(protocol))), 36, "Perturbation count")
    bands = tables["02"]
    check(sum(float(row["coverage_pct"]) for row in bands[:3]), 100, "Band coverage")
    for row in bands:
        for m in METRICS:
            check(float(row["tca_" + m]) - float(row["selective_igev_" + m]),
                  float(row["delta_" + m]), row["setting"])
    retained, rejected, mixed = tables["03"]
    n_rej, n_total = data["rejected_pairs"], data["candidate_test_pairs"]
    check(n_test + n_rej, n_total, "Candidates")
    check([int(r["pairs"]) for r in tables["03"]], [n_test, n_rej, n_total], "Table 3 pairs")
    check(100 * n_rej / n_total, float(mixed["rejection_pct"]), "Rejection rate", 2)
    pooled = {r["method"]: r for r in tables["06"]}
    composite = {}
    for prefix, model in (("selective_igev_", "Selective-IGEV"), ("tca_", "TCAStereo")):
        for m in METRICS:
            key = prefix + m
            a, b = float(retained[key]), float(rejected[key])
            value = (n_test * a + n_rej * b) / n_total
            check(value, float(mixed[key]), "Pair-weighted " + key, 3)
            check(a, float(pooled[model][m]), "Retained " + key)
            check(a, float(bands[3][key]), "Full test " + key)
            composite[key] = round(value, 8)

    scenes = tables["07"]
    if [r["scene_id"] for r in scenes] != [f"S{i:02d}" for i in range(1, data["test"]["scenes"] + 1)]:
        raise ValueError("Expected Table 7 scene order S01 through S21")
    setup = protocol["evaluation"]["scene_bootstrap"]
    paired = bootstrap(scenes, setup["seed"], setup["draws"])
    for m, interval, n in (("epe_px", [-0.0926, -0.0481], 19), ("b_epe_px", [-0.2601, -0.1401], 20)):
        check(paired[m]["ci95"], interval, "Scene interval " + m, 4)
        check(paired[m]["lower"], n, "Lower count " + m)
    check(paired["lower_on_both"], 18, "Both lower")
    check([paired[m]["mean"] for m in METRICS], [-0.0700, -0.2000], "Scene means", 4)

    panels = {r["id"]: r for r in tables["09a"]}
    for m in (*METRICS, "bad1_pct", "bad2_pct", "bad3_pct"):
        for field in (m, m + "_sd"):
            check(float(panels["E"][field]), float(pooled["TCAStereo"][field]), field)
    contrasts = {}
    for panel, prior in itertools.product(("b", "c"), ("ViT-S", "ViT-L")):
        scores = {r["id"]: np.array([float(r[m]) for m in METRICS])
                  for r in tables["09bc"] if r["panel"] == panel and r["prior"] == prior}
        pairs = ["ED", "CB", "HE"] if panel == "b" else ["EG", "CF", "GD"]
        values = {a + "-" + b: scores[a] - scores[b] for a, b in pairs}
        first, second = list(values)[:2]
        values["interaction"] = values[first] - values[second]
        expected = {("b", "ViT-S"): [-0.01, -0.02], ("b", "ViT-L"): [-0.01, -0.04],
                    ("c", "ViT-S"): [0.01, 0.0], ("c", "ViT-L"): [0.0, -0.01]}
        check(values["interaction"], expected[panel, prior], "Interaction")
        contrasts[f"{panel}_{prior}"] = {k: v.round(2).tolist() for k, v in values.items()}

    full, = (r for r in tables["10"] if r["configuration"] == "Full model")
    vit_l, = (r for r in tables["11"] if r["prior"] == "ViT-L")
    sf, = (r for r in tables["04"] if r["method"] == "TCAStereo")
    for key in ("params_m", "epe_px", "bad1_pct", "time_s", "flops_g"):
        check(float(full[key]), float(vit_l[key]), "Table 11 " + key)
        if key in sf:
            check(float(full[key]), float(sf[key]), "SceneFlow " + key)
    for row in tables["12"]:
        check(float(row["epe_px"]) - float(panels["A"]["epe_px"]),
              float(row["delta_vs_stereo_px"]), "Attenuation")
    point, = (r for r in tables["fig12"] if int(r["inference_iterations"]) == 32)
    for key in ("epe_px", "time_s"):
        check(float(point[key]), float(sf[key]), "Figure 12 " + key)
    return dict(table_rows=sum(counts.values()), retained_pairs=n_train + n_test,
                mixed_reference_pair_weighted=composite, scene_bootstrap=paired,
                contrast_fields=list(METRICS), controls=contrasts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deltas", type=Path, help="Use a custom paired scene CSV")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = bootstrap(read_csv(args.deltas)) if args.deltas else verify()
    result = json.dumps(report, indent=2, allow_nan=False)
    print(result)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            print(result, file=stream)
