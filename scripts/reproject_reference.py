"""Build R7 signed left-grid references from scanner point samples and matched markers."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from core.tca.calibration import load_calibration
from scripts.evaluate import read_jsonl
from scripts.reference_analysis import GRID
from scripts.run_record import file_hash


def xyz(samples, label):
    points = np.asarray(samples, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points):
        raise ValueError(f"{label} must be a nonempty N x 3 array")
    return points


def rigid_fit(camera, scanner):
    """Fit P = R Q + t for corresponding camera Q and scanner P markers in mm."""
    q, p = xyz(camera, "camera markers"), xyz(scanner, "scanner markers")
    if p.shape != q.shape or len(q) < 3 or not np.isfinite([q, p]).all():
        raise ValueError("Supply at least three corresponding finite marker pairs")
    qc, pc = q.mean(axis=0), p.mean(axis=0)
    h = (q - qc).T @ (p - pc)
    if np.linalg.matrix_rank(h) < 2:
        raise ValueError("Marker correspondences must be non-collinear")
    u, _, vt = np.linalg.svd(h)
    if np.linalg.det(vt.T @ u.T) < 0:
        vt[-1] *= -1
    rotation = vt.T @ u.T
    translation = pc - rotation @ qc
    residual = np.linalg.norm(q @ rotation.T + translation - p, axis=1)
    return rotation, translation, residual


@dataclass(frozen=True)
class RectifiedStereo:
    width: int
    height: int
    k: np.ndarray
    signed_baseline_mm: float
    offset_px: float

    @classmethod
    def from_calibration(cls, path, size=None):
        cal = load_calibration(path, left_view=True)
        if cal.left_image_size is None or (size is not None and min(size) <= 0):
            raise ValueError("Supply positive left_image_size and output dimensions")
        w, h = size or cal.left_image_size
        scale = np.array([w, h]) / cal.left_image_size
        k = cal.K_left.double().numpy().copy()
        k[:2] *= scale[:, None]
        baseline = cal.baseline * 1000 * cal.disparity_sign
        if not np.isfinite([baseline, cal.disparity_offset]).all():
            raise ValueError("Expected a finite stereo baseline and disparity offset")
        return cls(w, h, k, baseline, cal.disparity_offset * scale[0])

    def project(self, points, right_shift_px=0.0):
        """Rasterize x_right - x_left only where a sample is visible in both views."""
        points = xyz(points, "rectified coordinates")
        x, y, z = points[np.isfinite(points).all(axis=1) & (points[:, 2] > 0)].T
        fx, skew, cx = self.k[0]
        v = self.k[1, 1] * y / z + self.k[1, 2]
        left = (fx * x + skew * y) / z + cx
        disparity = right_shift_px - self.offset_px - fx * self.signed_baseline_mm / z

        def visible(u):
            # A sample outside the other camera may still occlude a surface here.
            inside = ((u >= -0.5) & (u < self.width - 0.5) &
                      (v >= -0.5) & (v < self.height - 0.5))
            pixel = np.zeros(len(z), dtype=np.int64)
            pixel[inside] = (np.floor(v[inside] + 0.5) * self.width + np.floor(u[inside] + 0.5))
            nearest = np.full(self.height * self.width, np.inf)
            np.minimum.at(nearest, pixel[inside], z[inside])
            return pixel, inside & (z == nearest[pixel])

        left_pixel, left_visible = visible(left)
        _, right_visible = visible(left + disparity)
        keep = left_visible & right_visible
        result = np.full((self.height, self.width), np.nan, np.float32)
        result.flat[left_pixel[keep]] = disparity[keep]
        return result


def register(path, camera=None, perturb=False):
    """Express an original or independently measured scan in the fixed left frame."""
    with np.load(path, allow_pickle=False) as scan:
        if camera is None:
            camera = xyz(scan["camera_markers_mm"], "camera markers")
        elif "camera_markers_mm" in scan and not np.array_equal(camera, scan["camera_markers_mm"]):
            raise ValueError("The independent scan must reuse the original camera markers")
        r, t, residual = rigid_fit(camera, scan["scanner_markers_mm"])
        raw = xyz(scan["points_mm"], "scanner points")
        finite = np.isfinite(raw).all(axis=1)
        points = (raw[finite] - t) @ r
        normals = None
        if perturb:
            normals = xyz(scan["normals"], "scanner normals")
            if normals.shape != raw.shape:
                raise ValueError("Supply one normal for each scanner point")
            normals = normals[finite]
            length = np.linalg.norm(normals, axis=1, keepdims=True)
            if not np.isfinite(length).all() or (length == 0).any():
                raise ValueError("Each finite scanner point requires a finite nonzero normal")
            normals = (normals / length) @ r
    fit = dict(sha256=file_hash(path), camera_to_scanner_R=r.tolist(), camera_to_scanner_t_mm=t.tolist(),
               marker_residuals_mm=residual.tolist(), marker_rmse_mm=float(np.sqrt(np.mean(residual**2))))
    return points, normals, camera, fit


def perturbations(rig, points, normals):
    """Generate each of the 12 perturbed surfaces once, shifting right cx three ways."""
    previous = None
    for s, axis, t, shift in GRID:
        if (s, axis, t) != previous:
            shifted = points + s * normals
            shifted[:, "xyz".index(axis)] += t
            previous = (s, axis, t)
        yield rig.project(shifted, shift)


def export(manifest, calibration, output, size=None, perturb=False):
    rig = RectifiedStereo.from_calibration(calibration, size)
    rows = read_jsonl(manifest)
    if not rows:
        raise ValueError("Supply at least one scan")
    root = manifest.parent
    output.mkdir(parents=True, exist_ok=False)
    settings = dict(width=rig.width, height=rig.height, signed_baseline_mm=rig.signed_baseline_mm,
                    K_left=rig.k.tolist(), disparity_offset_px=rig.offset_px,
                    calibration_sha256=file_hash(calibration), manifest_sha256=file_hash(manifest),
                    perturbation_grid=GRID if perturb else [])
    (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    references = []
    with (output / "registration.jsonl").open("x", encoding="utf-8") as records:
        for index, row in enumerate(rows):
            folder = output / f"{index:06d}"
            folder.mkdir()

            def save(name, array):
                path = folder / f"{name}.npy"
                np.save(path, array)
                return path.relative_to(output).as_posix()

            points, normals, camera, fit = register(root / row["scan"], perturb=perturb)
            original = rig.project(points)
            if not np.isfinite(original).any():
                raise ValueError(f"No common visible points in original scan {index}")
            record = dict(index=index, original=fit)
            ref = dict(scene_id=row.get("scene_id", ""), convention="right-left",
                       disparity=save("projected", original))
            if row.get("rescan"):
                alt_points, _, _, alt_fit = register(root / row["rescan"], camera)
                if fit["sha256"] == alt_fit["sha256"]:
                    raise ValueError("Use an independent rescan for the second reference")
                record["independent"] = alt_fit
                independent = rig.project(alt_points)
                if not np.isfinite(independent).any():
                    raise ValueError(f"No common visible points in independent scan {index}")
                ref["independent"] = save("independent", independent)
            if perturb:
                maps = perturbations(rig, points, normals)
                ref["perturbations"] = [save(f"grid_{n:02d}", d) for n, d in enumerate(maps)]
            if "predictions" in row:
                ref["predictions"] = {m: str((root / p).resolve()) for m, p in row["predictions"].items()}
            if "sgm" in row:
                item = row["sgm"]
                item = {"disparity": item} if isinstance(item, str) else dict(item)
                for key in ("disparity", "mask"):
                    if item.get(key):
                        item[key] = str((root / item[key]).resolve())
                ref["sgm"] = item
            if "subset" in row:
                if row["subset"] not in ("retained", "rejected"):
                    raise ValueError("Expected subset retained or rejected")
                ref["subset"] = row["subset"]
            references.append(ref)
            print(json.dumps(record, allow_nan=False), file=records)
    with (output / "references.jsonl").open("x", encoding="utf-8") as f:
        for row in references:
            print(json.dumps(row), file=f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--size", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"),
                        help="Scale native camera intrinsics to the target grid")
    parser.add_argument("--perturb", action="store_true", help="Export the 36 R7 perturbations per scan")
    args = parser.parse_args()
    export(args.manifest, args.calibration, args.output, args.size, args.perturb)
