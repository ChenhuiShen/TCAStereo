"""Match the numerical tables in the standalone or combined R7 PDF to the CSVs."""

import itertools
import re

if __package__:
    from .verify_scene_seeds import verify_scene_seeds
else:
    from verify_scene_seeds import verify_scene_seeds


def printed_metrics(row, metrics):
    cells = []
    for metric in metrics:
        mean, sd = row[metric], row[metric + "_sd"]
        if bool(mean) != bool(sd):
            raise ValueError(f"incomplete {metric} for {row.get('method', row.get('id'))}")
        cells.append(f"{mean}±{sd}" if mean else "–")
    return cells


def check_printed_results(page, rows, metrics, table, extra=("time_s",)):
    """Match complete printed rows, preserving dashes, zero SDs and decimal places."""
    lines = ["".join(line.split()) for line in page.splitlines()]
    if len({row["method"] for row in rows}) != len(rows):
        raise ValueError(f"Table {table}: duplicate method")
    for row in rows:
        try:
            cells = printed_metrics(row, metrics)
        except ValueError as exc:
            raise ValueError(f"Table {table}: {exc}") from exc
        cells.extend(row[key] or "–" for key in extra)
        method = re.escape(row["method"])
        pattern = method + r"(?:\[\d+\]|\(Ours\))" + re.escape("".join(cells))
        if not any(re.fullmatch(pattern, line) for line in lines):
            raise ValueError(f"Table {table}: PDF and CSV differ for {row['method']}")
    return len(rows) * (len(metrics) + len(extra))


def compare_tables(pages, splits, tables, protocol):
    """Use logical manuscript pages for the two published layouts."""
    sf, k12, k15, speck = splits

    def require(page, phrase):
        text = re.sub(r"(?<=[a-z])-\s*\n(?=[a-z])", "", pages[page])
        if "".join(phrase.split()) not in "".join(text.split()).replace("−", "-"):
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
    for row in tables["01"]:
        require(16, row["protocol"].replace("_", " ").capitalize() + row["region"]
                + row["mae_px"] + row["rmse_px"] + row["p95_px"])
    settings = {"full_test": "Full test set", "200_projected": "200 frames,D Proj",
                "200_independent": "200 frames,D ind"}
    for row in tables["02"]:
        label = settings.get(row["setting"], row["setting"].replace("<=", "≤"))
        values = [row[method + "_" + metric + "_px"]
                  for metric in ("epe", "b_epe") for method in ("selective_igev", "tca", "delta")]
        coverage = row["coverage_pct"] + "%" if row["coverage_pct"] else "–"
        require(16, label + coverage + "".join(values))
    screening = tables["03"]
    require(17, "Stereo pairs " + " ".join(f"{int(r['pairs']):,}" for r in screening))
    require(17, "Rejection rate (%) – – " + screening[-1]["rejection_pct"])

    require(17, "SGM Bad3.0 (%)" + "".join(r["sgm_bad3_pct"] or "–" for r in screening))
    for label, prefix in (("Selective-IGEV", "selective_igev"), ("TCAStereo", "tca")):
        for name, field in (("EPE", "epe_px"), ("B-EPE", "b_epe_px")):
            require(17, label + name + "".join(r[prefix + "_" + field] for r in screening))

    kitti = [f"k{year}_{area}_{metric}" for year, metrics in
             ((12, ("bad3_pct", "avgerr_px")), (15, ("d1_fg_pct", "d1_all_pct")))
             for area in ("noc", "all") for metric in metrics]
    errors = ("epe_px", "bad1_pct", "bad2_pct", "bad3_pct", "b_epe_px")
    table4 = 19 if "Table 4:" in pages[19] else 18
    n4 = check_printed_results(pages[table4], tables["04"], errors[:4], 4, ("time_s", "params_m"))
    n5 = check_printed_results(pages[20], tables["05"], kitti, 5)
    n6 = check_printed_results(pages[21], tables["06"], errors, 6)
    printed = re.findall(r"(S\d\d)([+-]\d\.\d{4})([+-]\d\.\d{4})",
                         "".join(pages[22].split()).replace("−", "-"))
    scenes = tables["07"]
    if sorted(printed) != [(r["scene_id"], r["delta_epe_px"], r["delta_b_epe_px"]) for r in scenes]:
        raise ValueError("Table 7: PDF and CSV scene differences do not match")
    transfer = [f"{dataset}_{area}_{metric}" for dataset, bad in (("mb", 2), ("eth", 1))
                for area in ("all", "noc") for metric in ("avgerr_px", f"bad{bad}_pct")]
    check_printed_results(pages[22], tables["08"], transfer, 8, ())
    names = {"A": "Stereo only", "B": "Left-IR prior+fixed", "C": "RGB prior+fixed",
             "E": "RGB prior+GAM (full)"}
    for row in tables["09a"]:
        require(25, row["id"] + names[row["id"]] + "".join(printed_metrics(row, errors)))
    labels = {"left_ir": "Left IR", "left_rgb": "Left RGB", "third_rgb": "Third RGB"}
    fits = {"fixed": "Fixed", "gam": "GAM", "gam_gate_1": "GAM,a t =1"}
    panels = pages[25].split("(b) Matched controls")[-1].split("(c) Synchronized captures")
    if len(panels) != 2:
        raise ValueError("Expected both matched camera panels in Table 9")
    for (panel, key), pair in itertools.groupby(tables["09bc"], lambda r: (r["panel"], r["id"])):
        small, large = pair
        if ([small["prior"], large["prior"]] != ["ViT-S", "ViT-L"]
                or any(small[k] != large[k] for k in ("input", "alignment"))):
            raise ValueError(f"Table 9({panel}): invalid pair {key}")
        label = key + labels[small["input"]] + fits[small["alignment"]]
        values = "".join(v for r in (small, large) for v in printed_metrics(r, ("epe_px", "b_epe_px")))
        if "".join(label.split()) + values not in "".join(panels["bc".index(panel)].split()):
            raise ValueError(f"Table 9({panel}): PDF differs for {key}")

    for key in ("10", "11"):
        for row in tables[key]:
            if key == "10":
                flags = [int(row[name]) for name in ("prior", "gem", "gam", "fiu")]
                label = row["configuration"]
                enabled = set(("GEM", "GAM", "FIU")) if label == "Full model" else set(label.split("+"))
                if flags != [int(m in enabled) for m in ("GAM", "GEM", "GAM", "FIU")]:
                    raise ValueError(f"Table 10: inconsistent modules for {label}")
                label += "✓" * sum(flags)
            else:
                label = "TCAStereo+" + row["prior"]
            require(26, label + "".join(printed_metrics(row, errors[:2])) + row["params_m"]
                    + row["flops_g"] + row.get("memory_gb", "") + row["time_s"])
    levels = tables["12"]
    require(27, "RGB Brightness" + "".join(row["rgb_pct"] + "%" for row in levels))
    require(27, "EPE (px)" + "".join(printed_metrics(r, ("epe_px",))[0] for r in levels))
    require(27, "∆EPE (px)" + "".join(row["delta_vs_stereo_px"] for row in levels))
    return dict(datasets=len(splits), tables=list(range(1, 13)), table_4_cells=n4, table_5_cells=n5,
                table_6_cells=n6, table_7_cells=2 * len(printed))


def compare_parameter_scope(pages, rows, model):
    """Check the counting convention in the submitted response independently of Table 4."""
    text = {"".join(re.sub(r"-\s*\n", "", pages[n]).split()) for n in (5, 6)}
    entries = {r["method"]: r["params_m"] for r in rows}
    expected = [
        "activelayers,i.e.,thelayersretainedandexecutedduringinference",
        f"Ofthe{entries['TCAStereo']}Mparameters,{model['vit_l_trainable_params_m']:.2f}Maretrainable"
        f"and{model['vit_l_frozen_params_m']:.2f}Marefrozen",
        f"({entries['DEFOM-Stereo']}Mand{entries['MonSter']}M)matchthetrainablecounts",
    ]
    for phrase in expected:
        if not any(phrase in page for page in text):
            raise ValueError("Parameter scope differs from the R7 response on pp. 2–3")


def compare_pdf(path, splits, tables, protocol, directory):
    """Read the 35-page manuscript or both copies inside the 125-page submission."""
    from pypdf import PdfReader

    pdf = PdfReader(path)
    offsets = {35: (0,), 125: (52, 87)}.get(len(pdf.pages))
    if offsets is None:
        raise ValueError("Use the 35-page manuscript or the 125-page R7 submission")
    for offset in offsets:
        pages = {n: pdf.pages[n + offset - 1].extract_text()
                 for n in (14, 16, 17, 18, 19, 20, 21, 22, 25, 26, 27)}
        result = compare_tables(pages, splits, tables, protocol)
    result["manuscript_copies"] = len(offsets)
    if len(offsets) == 2:
        response = {n: pdf.pages[n - 1].extract_text() for n in (5, 6, 22, 23)}
        compare_parameter_scope(response, tables["04"], protocol["model"])
        result["response"] = verify_scene_seeds(directory, response)
        result["response"]["parameter_scope_verified"] = True
    return result
