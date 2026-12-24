"""Score saved TCAStereo and baseline disparities against the same ordered manifest."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from baselines.data import StereoMetrics, boundary_mask, read_map, reference_map
from scripts.verify_r7 import METRICS, bootstrap, read_csv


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
    alignments = list(directory.glob("*_alignment.json"))
    run_file = directory / "run.json"
    run = json.loads(run_file.read_text(encoding="utf-8")) if run_file.is_file() else {}
    inference_id = run.get("inference_run_id")
    demo = run.get("demo_only") or run.get("config", {}).get("demo_only")
    if report.is_file():
        if alignments or inference_id:
            raise ValueError(f"{directory}: ambiguous baseline and TCAStereo records")
        entries = read_jsonl(report)
        if len(entries) != len(rows):
            raise ValueError(f"{directory}: prediction count differs from manifest")
    else:
        if len(alignments) != len(rows):
            raise ValueError(f"{directory}: expected one TCAStereo report per frame")
        entries = None
    for i, row in enumerate(rows):
        if entries is None:
            name = Path(row["left"]).stem
            stem = f"{i:06d}_{name}"
            # A single --left/--right inference skips the manifest index.
            if len(rows) == 1 and alignments[0].name == f"{name}_alignment.json":
                stem = name
            entry = json.loads((directory / f"{stem}_alignment.json").read_text(encoding="utf-8"))
            if entry.get("inference_run_id") != inference_id:
                raise ValueError(f"{directory}: frame {i} inference run ID mismatch")
            path = directory / f"{stem}_disparity.npy"
        else:
            entry = entries[i]
            path = directory / entry["output"]
        if (demo or entry.get("demo_only") or row.get("demo_only")) and not allow_demo:
            raise ValueError("Synthetic input or weights detected. Use --allow-demo only for pipeline checks")
        for key in ("left", "right"):
            if Path(entry[key]).resolve() != (manifest.parent / row[key]).resolve():
                raise ValueError(f"{directory}: frame {i} {key} path/order mismatch")
        yield path


def check_prediction_paths(files, references):
    """One distinct prediction per method and frame, separate from the labels."""
    labels = {p.resolve() for p in references}
    outputs = set()
    for method, paths in files.items():
        for path in paths:
            resolved = path.resolve()
            if resolved in labels:
                raise ValueError(f"{method}: prediction path is a reference file: {path}")
            if resolved in outputs:
                raise ValueError(f"{method}: duplicate prediction file: {path}")
            outputs.add(resolved)


def evaluate(manifest, methods, output, gt_scale=1.0, include_zero=False, allow_demo=False,
             gt_convention="left-right", seed=None, strict=False):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    if not np.isfinite(gt_scale) or gt_scale <= 0:
        raise ValueError("gt-scale must be finite and positive")
    rows = read_jsonl(manifest)
    if not rows or not methods:
        raise ValueError("Need a nonempty validation manifest and at least one method")
    splits = {row.get("split", "val") for row in rows}
    if len(splits) != 1 or not splits <= {"val", "test"}:
        raise ValueError("Expected a single held-out split")
    for i, row in enumerate(rows):
        if not all(row.get(key) for key in ("left", "right", "disparity")):
            raise ValueError(f"Row {i} needs left, right and disparity")
    methods = {name: directory.resolve() for name, directory in methods.items()}
    if len(set(methods.values())) != len(methods):
        raise ValueError("Duplicate prediction directory")
    files = {key: list(predictions(folder, rows, manifest, allow_demo)) for key, folder in methods.items()}
    check_prediction_paths(files, (manifest.parent / r[k] for r in rows
                                   for k in ("disparity", "mask") if r.get(k)))
    totals = {key: StereoMetrics() for key in methods}
    scenes = defaultdict(StereoMetrics)
    reference_hash = sha256()
    run_info = {}
    for key, path in methods.items():
        run = path / "run.json"
        config = run if run.exists() else path.parent / "config.json"
        if config.is_file():
            run_info[key] = dict(path=str(config), sha256=sha256(config.read_bytes()).hexdigest())
            if run.exists():
                details = json.loads(run.read_text(encoding="utf-8"))
                training_seed = (details.get("training") or {}).get("seed")
                if training_seed is not None and seed is not None and seed != training_seed:
                    raise ValueError(f"Training seed mismatch for {key}")
                run_info[key]["details"] = details
    run_ids = {key: sha256(json.dumps(
        [key, seed, str(path), run_info.get(key, {}).get("sha256")], ensure_ascii=False
    ).encode()).hexdigest()[:20] for key, path in methods.items()}
    frames = []
    for index, row in enumerate(rows):
        gt, valid = reference_map(
            manifest.parent / row["disparity"], manifest.parent / row["mask"] if row.get("mask") else None,
            gt_scale, include_zero, gt_convention,
        )
        reference_hash.update(np.asarray(gt.shape, dtype="<i8").tobytes())
        reference_hash.update(valid.tobytes())
        reference_hash.update(gt[valid].astype("<f4").tobytes())
        boundary = boundary_mask(gt, valid)
        if not valid.any():
            raise ValueError(f"No valid pixels at frame {index}")
        scene = row.get("scene_id", "unassigned")
        for key, paths in files.items():
            disp = read_map(paths[index])
            frame = StereoMetrics()
            frame.add(disp, gt, valid, boundary)
            if strict and frame.overall.matched != frame.overall.pixels:
                raise ValueError(f"Frame {index}, {key}: strict evaluation requires finite predictions on all GT")
            totals[key].merge(frame)
            scenes[key, scene].merge(frame)
            frames.append(dict(method=key, run_id=run_ids[key], scene_id=scene, index=index, left=row["left"],
                               right=row["right"], reference=row["disparity"], mask=row.get("mask"),
                               pattern_id=row.get("pattern_id"), seed=seed, prediction=str(paths[index]),
                               prediction_sha256=sha256(paths[index].read_bytes()).hexdigest(), **frame.summary()))
    summary = [dict(method=k, frames=len(rows), **metric.summary()) for k, metric in totals.items()]
    by_scene = [dict(method=k, run_id=run_ids[k], scene_id=s, seed=seed, **metric.summary()) for (k, s), metric in scenes.items()]
    metadata = dict(manifest=str(manifest), manifest_sha256=sha256(manifest.read_bytes()).hexdigest(),
                    gt_scale=gt_scale, include_zero=include_zero, allow_demo=allow_demo, strict=strict,
                    reference_sha256=reference_hash.hexdigest(), gt_convention=gt_convention,
                    boundary="both endpoints, finite valid 4-neighbors, abs jump > 3 px",
                    seed=seed, run_info=run_info, run_ids=run_ids,
                    predictions={k: str(v) for k, v in methods.items()})
    output.mkdir(parents=True, exist_ok=False)
    write_table(output / "summary.csv", summary)
    write_table(output / "scenes.csv", by_scene)
    write_table(output / "frames.csv", frames)
    (output / "evaluation.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2, allow_nan=False))
    return summary


def paired_scenes(folders, pair):
    """Pair within run and scene, average run differences, then bootstrap whole scenes."""
    if len(set(pair)) != 2:
        raise ValueError("Specify two different methods for paired analysis")
    by_scene = defaultdict(list)
    expected = None
    for folder in folders:
        values = {}
        for row in read_csv(folder / "scenes.csv"):
            scene, method = row["scene_id"], row["method"]
            if method not in pair:
                continue
            if not scene or scene == "unassigned" or (scene, method) in values:
                raise ValueError(f"Require unique scene IDs per method in {folder}")
            if any(not row[m] for m in METRICS):
                raise ValueError(f"Paired analysis requires EPE and B-EPE for {scene}, {method}")
            if int(row["invalid_predictions"]):
                raise ValueError("Paired analysis requires complete coverage on the common reference")
            values[scene, method] = np.array([float(row[m]) for m in METRICS])
        scenes = {s for s, _ in values}
        if not scenes or len(values) != 2 * len(scenes) or (expected is not None and scenes != expected):
            raise ValueError("Both methods must share all the same scenes and runs")
        expected = scenes
        for scene in scenes:
            by_scene[scene].append(values[scene, pair[0]] - values[scene, pair[1]])
    return [dict(scene_id=s, delta_epe_px=float(delta[0]), delta_b_epe_px=float(delta[1]))
            for s in sorted(by_scene) for delta in [np.mean(by_scene[s], axis=0)]]


def model_settings(run_info):
    """Compare model settings within a method across seeds, allowing different trained weights."""
    details = run_info.get("details")
    if not details:
        return None
    config = details.get("config", {})
    # The architecture record stores the resolved defaults, including the actual prior taps.
    fields = ("architecture", "use_gem", "use_gam", "use_fiu", "prior_view",
              "fixed_alignment", "rgb_factor", "valid_iters", "max_disp", "shining",
              "gam_ransac_iterations", "gam_ransac_threshold", "gam_min_points",
              "depth_anything_encoder", "depth_anything_input_size", "mixed_precision",
              "corr_levels", "corr_radius", "n_downsample", "slow_fast_gru", "n_gru_layers")
    fields += ("iters", "max_width", "bidirectional", "min_disp", "num_disp", "block_size",
               "demo_only", "cache_settings", "bypass_gate", "gem_weights")
    if not details.get("architecture"):
        fields += ("gam_output", "prior_blocks")
    return ((details.get("training") or {}).get("step"),
            details.get("architecture"), details.get("sha256", {}).get("prior"),
            details.get("parameters"), {k: config[k] for k in fields if k in config})


def aggregate(folders, output, pair=None):
    """Combine per-run scalars only after checking the dataset and scoring settings."""
    if len(folders) < 2 or len({p.resolve() for p in folders}) != len(folders):
        raise ValueError("Supply at least two distinct evaluation directories")
    settings = None
    scores = defaultdict(list)
    sources = set()
    seed_ids = set()
    scene_runs = []
    used_weights = set()
    settings_by_method = {}
    for folder in folders:
        config = json.loads((folder / "evaluation.json").read_text(encoding="utf-8"))
        seed = config.get("seed")
        if seed is not None:
            if seed in seed_ids:
                raise ValueError(f"Duplicate run seed {seed}")
            seed_ids.add(seed)
        for key in config["predictions"]:
            signature = model_settings(config.get("run_info", {}).get(key, {}))
            if key in settings_by_method and signature != settings_by_method[key]:
                raise ValueError(f"Inconsistent model configuration across runs for {key}")
            settings_by_method[key] = signature
        if pair:
            for key in pair:
                details = config.get("run_info", {}).get(key, {}).get("details", {})
                digest = details.get("sha256", {}).get("checkpoint")
                if digest and (key, digest) in used_weights:
                    raise ValueError(f"Repeated checkpoint for paired method {key}")
                if digest:
                    used_weights.add((key, digest))
        scene_rows = read_csv(folder / "scenes.csv")
        if not scene_rows:
            raise ValueError(f"Empty scene scores in {folder}")
        for row in scene_rows:
            method = row["method"]
            if method not in config["predictions"] or row["seed"] != ("" if seed is None else str(seed)):
                raise ValueError(f"Scene method or seed mismatch in {folder}")
            expected_id = config.get("run_ids", {}).get(method)
            if expected_id and row["run_id"] != expected_id:
                raise ValueError(f"Scene run ID mismatch in {folder}")
            scene_runs.append(dict(run=str(folder), **row))
        current = (config.get("reference_sha256"), config.get("gt_convention"), config.get("strict"),
                   config.get("boundary"), config["manifest_sha256"], config["gt_scale"], config["include_zero"],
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
        for field in ("coverage_pct", "epe_px", "bad1_pct", "bad2_pct", "bad3_pct",
                      "boundary_coverage_pct", "b_epe_px"):
            if any(not r.get(field) for r in results):
                # EPE is undefined if one run has no finite predictions.
                result[field + "_mean"] = result[field + "_sd"] = None
                continue
            values = [float(r[field]) for r in results]
            result[field + "_mean"] = mean(values)
            result[field + "_sd"] = stdev(values)
        summaries.append(result)
    if seed_ids and len(seed_ids) != len(folders):
        raise ValueError("Cannot mix labeled and unlabeled run seeds")
    if pair:
        if len(seed_ids) != len(folders):
            raise ValueError("Supply --seed for each run in the paired comparison")
        deltas = paired_scenes(folders, pair)
        report = dict(minuend=pair[0], subtrahend=pair[1], seeds=sorted(seed_ids), **bootstrap(deltas))
    output.mkdir(parents=True, exist_ok=False)
    write_table(output / "mean_std.csv", summaries)
    write_table(output / "scene_seed_results.csv", scene_runs)
    if pair:
        write_table(output / "scene_deltas.csv", deltas)
        (output / "scene_bootstrap.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output / "runs.json").write_text(json.dumps([str(p) for p in folders], indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--manifest", type=Path, help="Validation JSONL in inference order")
    mode.add_argument("--runs", type=Path, nargs="+", help="Aggregate independent scored runs")
    parser.add_argument("--predictions", nargs="+", metavar="NAME=DIR")
    parser.add_argument("--gt-convention", choices=("left-right", "right-left"), default="left-right")
    parser.add_argument("--seed", type=int, help="Training seed associated with this run")
    parser.add_argument("--strict", action="store_true", help="Require full coverage on GT-valid pixels")
    parser.add_argument("--paired", nargs=2, metavar=("METHOD", "BASELINE"), help="Paired scene differences")
    parser.add_argument("--gt-scale", type=float, default=1.0)
    parser.add_argument("--include-zero", action="store_true")
    parser.add_argument("--allow-demo", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.runs:
        if (args.predictions or args.gt_scale != 1 or args.include_zero or args.allow_demo
                or args.gt_convention != "left-right" or args.seed is not None or args.strict):
            parser.error("--runs uses settings from each evaluation directory")
        aggregate(args.runs, args.output, args.paired)
        return
    if args.paired:
        parser.error("--paired requires --runs")
    if not args.predictions:
        parser.error("--manifest requires --predictions NAME=DIR ...")
    methods = {}
    for pair in args.predictions:
        name, _, path = pair.partition("=")
        if not name or not path or name in methods:
            parser.error("Use unique NAME=DIR entries")
        methods[name] = Path(path).resolve()
    evaluate(args.manifest, methods, args.output, args.gt_scale, args.include_zero, args.allow_demo,
             args.gt_convention, args.seed, args.strict)


if __name__ == "__main__":
    main()
