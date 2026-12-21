"""Export scene-disjoint SPECK3D manifests from a local JSONL index. Never downloads data."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path


PATHS = ("left", "right", "texture", "disparity", "mask", "mono_depth", "calibration", "rt")
COUNTS = {"train": {"scenes": 175, "pairs": 22818}, "val": {"scenes": 21, "pairs": 3230}}


def assign(rows, val_scenes=None, seed=17):
    """Honor given labels, or explicitly opt into a reproducible new partition."""
    scenes = {}
    for row in rows:
        scene = row.get("scene_id")
        if not isinstance(scene, str) or not scene.strip() or scene != scene.strip():
            raise ValueError("Every row needs a nonempty, stable scene_id string")
        label = row.get("split")
        if label == "test":
            label = "val"  # Internal compatibility alias for held-out evaluation.
        if val_scenes is None and label not in ("train", "val"):
            raise ValueError("Supply split=train/test or train/val on every row or request a new split with --val-scenes")
        if val_scenes is not None and label is not None:
            raise ValueError("Refusing to replace existing split labels")
        if scene in scenes and label != scenes[scene]:
            raise ValueError(f"Scene leakage: {scene} occurs in both subsets")
        scenes[scene] = label
    if val_scenes is not None:
        if not 0 < val_scenes < len(scenes):
            raise ValueError("Require at least one training scene and one validation scene")
        order = sorted(scenes, key=lambda s: sha256(f"{seed}:{s}".encode("utf-8")).digest())
        scenes = {s: "val" if i < val_scenes else "train" for i, s in enumerate(order)}
    if set(scenes.values()) != {"train", "val"}:
        raise ValueError("Expected both train and val scenes")
    return scenes


def export(index, output, val_scenes=None, seed=17, paper_counts=False):
    index, output = index.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    rows = [json.loads(line) for line in index.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    assignments = assign(rows, val_scenes, seed)
    if val_scenes is not None and paper_counts:
        raise ValueError("Use --paper-counts only with original labels")
    groups = {"train": [], "val": []}
    seen = {key: set() for key in ("left", "right", "disparity")}
    rigs = set()
    for number, row in enumerate(rows, 1):
        row["split"] = assignments[row["scene_id"]]
        for key in PATHS:
            if not row.get(key):
                if key in ("mask", "mono_depth"):
                    continue
                raise ValueError(f"Record {number} missing {key}")
            path = (index.parent / row[key]).resolve()
            if not path.is_file():
                raise FileNotFoundError(f"Record {number}, {key}: {path}")
            if key in seen:
                if path in seen[key]:
                    raise ValueError(f"Duplicate {key} path: {path}")
                seen[key].add(path)
            try:
                row[key] = Path(os.path.relpath(path, output)).as_posix()
            except ValueError:  # Windows paths on different drives
                row[key] = path.as_posix()
        rig = (row["calibration"], row["rt"], row.get("rt_direction"))
        if rig not in rigs:
            from core.tca.calibration import load_calibration
            load_calibration((output / rig[0]).resolve(), (output / rig[1]).resolve(), rig[2])
            rigs.add(rig)
        groups[row["split"]].append(row)

    counts = {part: {"scenes": len({r["scene_id"] for r in group}), "pairs": len(group)}
              for part, group in groups.items()}
    if paper_counts and counts != COUNTS:
        raise ValueError(f"Counts differ from Section 4.1: {counts}, expected {COUNTS}")
    frequency = Counter(r["scene_id"] for r in rows)
    summary = dict(source="input_labels" if val_scenes is None else "generated_by_hash",
                   seed=seed if val_scenes is not None else None, counts=counts,
                   scenes={k: dict(split=assignments[k], pairs=frequency[k]) for k in sorted(assignments)},
                   index_sha256=sha256(index.read_bytes()).hexdigest())
    summary["retained_pairs"] = len(rows)
    summary["patterns"] = {}
    for part, group in groups.items():
        frequencies = Counter(str(r["pattern_id"]) for r in group if r.get("pattern_id") is not None)
        summary["patterns"][part] = {
            key: {"pairs": n, "scenes": sorted({r["scene_id"] for r in group
                                             if r.get("pattern_id") is not None and str(r["pattern_id"]) == key})}
            for key, n in sorted(frequencies.items())
        }
    output.mkdir(parents=True, exist_ok=False)
    for part, group in groups.items():
        with (output / f"{part}.jsonl").open("w", encoding="utf-8") as stream:
            for row in group:
                print(json.dumps(row, ensure_ascii=False), file=stream)
    (output / "scenes.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary["source"], counts)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--val-scenes", type=int, help="Create a new split from unlabelled scene IDs")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--paper-counts", action="store_true", help="Require the counts reported in Sec. 4.1")
    args = parser.parse_args()
    export(args.index, args.output, args.val_scenes, args.seed, args.paper_counts)
