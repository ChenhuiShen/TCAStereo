"""Recompute R7 arithmetic from the numeric tables or paired scene deltas."""

import argparse
import csv
import itertools
import json
import re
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


def verify_splits(rows, protocol):
    """Check the paper's partitions and the scoring subset of each benchmark."""
    public = protocol["public_benchmarks"]
    sf, speck = public["SceneFlow"], protocol["speck3d"]
    expected = [
        ("SceneFlow", *sf["size_wh"], sf["train_pairs"], "", sf["test_pairs"], "", "", "", "test", 4),
    ]
    for year in (2012, 2015):
        k = public[f"kitti{year}"]
        check(k["train"] + k["val"], k["labeled"], f"KITTI-{year} labeled training pairs")
        expected.append((f"KITTI-{year}", *k["size_wh"], k["train"], k["val"], k["test"],
                         "", "", k["split_seed"], "val", 5))
    train, test = speck["train"], speck["test"]
    expected.append(("SPECK3D", speck["width"], speck["height"], train["pairs"], "", test["pairs"],
                     train["scenes"], test["scenes"], "", "test", 6))
    fields = ("dataset", "width_px", "height_px", "train_pairs", "val_pairs", "test_pairs",
              "train_scenes", "test_scenes", "split_seed", "evaluation_split", "results_table")
    check(len(rows), len(expected), "Dataset count")
    for row, values in zip(rows, expected):
        if row != dict(zip(fields, map(str, values))):
            raise ValueError(f"Split differs from R7 protocol for {values[0]}: {row}")


def check_printed_results(page, rows, metrics, table):
    """Match complete printed rows, preserving dashes, zero SDs and decimal places."""
    lines = ["".join(line.split()) for line in page.splitlines()]
    if len({row["method"] for row in rows}) != len(rows):
        raise ValueError(f"Table {table}: duplicate method")
    for row in rows:
        cells = []
        for metric in metrics:
            mean, sd = row[metric], row[metric + "_sd"]
            if bool(mean) != bool(sd):
                raise ValueError(f"Table {table}: incomplete {metric} for {row['method']}")
            cells.append(f"{mean}±{sd}" if mean else "–")
        cells.append(row["time_s"] or "–")
        method = re.escape(row["method"])
        pattern = method + r"(?:\[\d+\]|\(Ours\))" + re.escape("".join(cells))
        if not any(re.fullmatch(pattern, line) for line in lines):
            raise ValueError(f"Table {table}: PDF and CSV differ for {row['method']}")
    return len(rows) * (len(metrics) + 1)


def verify_paper(path, directory=DATA):
    """Compare the R7 split counts and Tables 5–7 with the supplied manuscript."""
    from pypdf import PdfReader

    pdf = PdfReader(path)
    pages = {n: pdf.pages[n - 1].extract_text() for n in (14, 17, 20, 21, 22)}
    splits = read_csv(directory / "dataset_splits.csv")
    sf, k12, k15, speck = splits
    protocol = json.loads((directory / "protocol.json").read_text(encoding="utf-8"))
    verify_splits(splits, protocol)

    def require(page, phrase):
        text = re.sub(r"(?<=[a-z])-\s*\n(?=[a-z])", "", pages[page])
        if "".join(phrase.split()) not in "".join(text.split()):
            raise ValueError(f"PDF page {page} differs from the split data: {phrase}")

    def size(row):
        return f"{row['width_px']}×{row['height_px']}"

    def labeled(row):
        return int(row["train_pairs"]) + int(row["val_pairs"])

    require(14, f"{int(sf['train_pairs']):,} training image pairs and {int(sf['test_pairs']):,} "
                f"test pairs with an original resolution of {sf['height_px']}×{sf['width_px']}")
    require(14, f"{labeled(k12)}/{k12['test_pairs']} and {labeled(k15)}/{k15['test_pairs']} "
                f"training/test pairs at {size(k12)} and {size(k15)}")
    for row in (k12, k15):
        require(14, f"(seed {row['split_seed']})")
        require(14, f"{row['train_pairs']}/{row['val_pairs']} {row['dataset']}")
    require(17, f"SPECK3D uses {size(speck)} images")
    require(17, f"{protocol['speck3d']['retained_pairs']:,} retained pairs comprise "
                f"{int(speck['train_pairs']):,} training pairs from {speck['train_scenes']} scenes "
                f"and {int(speck['test_pairs']):,} test pairs from {speck['test_scenes']} scenes")
    screening = read_csv(directory / "03_screening.csv")
    require(17, "Stereo pairs " + " ".join(f"{int(r['pairs']):,}" for r in screening))
    require(17, "Rejection rate (%) – – " + screening[-1]["rejection_pct"])

    kitti = [f"k{year}_{area}_{metric}" for year, metrics in
             ((12, ("bad3_pct", "avgerr_px")), (15, ("d1_fg_pct", "d1_all_pct")))
             for area in ("noc", "all") for metric in metrics]
    errors = ("epe_px", "bad1_pct", "bad2_pct", "bad3_pct", "b_epe_px")
    n5 = check_printed_results(pages[20], read_csv(directory / "05_kitti.csv"), kitti, 5)
    n6 = check_printed_results(pages[21], read_csv(directory / "06_speck3d.csv"), errors, 6)
    printed = re.findall(r"(S\d\d)([+-]\d\.\d{4})([+-]\d\.\d{4})",
                         "".join(pages[22].split()).replace("−", "-"))
    scenes = read_csv(directory / "07_scene_deltas.csv")
    if sorted(printed) != [(r["scene_id"], r["delta_epe_px"], r["delta_b_epe_px"]) for r in scenes]:
        raise ValueError("Table 7: PDF and CSV scene differences do not match")
    return {"datasets": len(splits), "table_5_cells": n5, "table_6_cells": n6,
            "table_7_cells": 2 * len(printed)}


def verify(directory=DATA):
    protocol = json.loads((directory / "protocol.json").read_text(encoding="utf-8"))
    verify_splits(read_csv(directory / "dataset_splits.csv"), protocol)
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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--paper", type=Path, help="Check R7 splits and Tables 5–7 against the PDF")
    mode.add_argument("--deltas", type=Path, help="Use a custom paired scene CSV")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = bootstrap(read_csv(args.deltas)) if args.deltas else verify()
    if args.paper:
        report["paper"] = verify_paper(args.paper)
    result = json.dumps(report, indent=2, allow_nan=False)
    print(result)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            print(result, file=stream)
