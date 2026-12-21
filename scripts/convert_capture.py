"""Convert a calibrated rig to rectified-left geometry and inspect native PFM references."""

import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np

from baselines.data import boundary_mask, read_map
from scripts.run_record import file_hash


def matrix(m):
    return np.array(m["data"], dtype=np.float64).reshape(m["rows"], m["cols"])


def convert(directory, unit, texture_size):
    stereo = directory / "camera.json"
    texture = directory / "TexCCF_sn3d.txt"
    data = json.loads(stereo.read_text(encoding="utf-8-sig"))
    text = texture.read_text(encoding="utf-8-sig")

    def values(key):
        match = re.search(r"\b" + key + r"\s*=\s*\[([^\]]+)\]", text)
        if not match:
            raise ValueError(f"Expected camera field {key}")
        return np.fromstring(match[1], sep=" ")

    def external(camera):
        params = data["stereo_params"][camera]["extrinsics"]
        return matrix(params["R"]), matrix(params["t"]).reshape(3)

    rect = data["rectification_parameters"]
    left, right = rect["left"], rect["right"]
    pl, pr = matrix(left["P"]), matrix(right["P"])
    rl, tl = external("left")
    rr, tr = external("right")
    r_rect = matrix(left["R"])
    baseline = -pr[0, 3] / pr[0, 0]
    offset = pl[0, 2] - pr[0, 2]
    if baseline <= 0 or pl[0, 3] != 0 or not np.isclose(pl[0, 0], pr[0, 0]):
        raise ValueError("Expected rectified cameras with positive baseline and left origin")
    # Confirm world-to-camera directions independently of the projection matrices.
    np.testing.assert_allclose(matrix(right["R"]) @ rr @ rl.T @ r_rect.T, np.eye(3), atol=1e-6)
    np.testing.assert_allclose(matrix(right["R"]) @ (tr - rr @ rl.T @ tl), [-baseline, 0, 0], atol=1e-5)
    rt = values("R").reshape(3, 3)
    transform = np.eye(4)
    transform[:3, :3] = rt @ rl.T @ r_rect.T
    transform[:3, 3] = values("T") - rt @ rl.T @ tl
    kt = np.eye(3)
    kt[0, 0], kt[1, 1] = values("fc")
    kt[:2, 2] = values("cc")
    kt[0, 1] = values("alpha")[0] * kt[0, 0]
    config = dict(length_unit=unit, left_image_size=data["stereo_params"]["left"]["intrinsics"]["image_size"],
                  texture_image_size=list(texture_size), K_left=pl[:, :3].tolist(), K_texture=kt.tolist(),
                  baseline=baseline, disparity_offset=offset, P_right=pr.tolist(), Q=matrix(rect["Q"]).tolist(),
                  disparity_sign=1, texture_distortion_opencv=values("kc").tolist(),
                  texture_input="undistorted with K_texture",
                  source_sha256={f.name: file_hash(f) for f in (stereo, texture)})
    external_rt = dict(translation_unit=unit, direction="left_to_texture", source_frame="rectified_left",
                       target_frame="texture", T_left_to_texture=transform.tolist())
    return config, external_rt


def inspect_reference(path):
    gt = read_map(path)
    valid = np.isfinite(gt) & (gt != 0)
    return dict(frame=path.stem.split("_")[-1], width=gt.shape[1], height=gt.shape[0],
                reference_pixels=int(valid.sum()), boundary_pixels=int(boundary_mask(gt, valid).sum()),
                negative_pixels=int((valid & (gt < 0)).sum()), positive_pixels=int((valid & (gt > 0)).sum()),
                min_px=float(gt[valid].min()), max_px=float(gt[valid].max()), reference_sha256=file_hash(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-dir", required=True, type=Path)
    parser.add_argument("--length-unit", required=True, choices=["m", "cm", "mm"])
    parser.add_argument("--texture-size", required=True, nargs=2, type=int, metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--references", type=Path, nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    config, rt = convert(args.calibration_dir, args.length_unit, args.texture_size)
    rows = [inspect_reference(p) for p in args.references or []]
    args.output.mkdir(parents=True, exist_ok=False)
    for name, record in (("calibration", config), ("rt_left_to_texture", rt)):
        (args.output / (name + ".json")).write_text(
            json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if rows:
        with (args.output / "reference_counts.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
