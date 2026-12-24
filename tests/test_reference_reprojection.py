import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.reference_analysis import GRID, analyze
from scripts.reproject_reference import RectifiedStereo, export, rigid_fit
from scripts.verify_r7 import read_csv


class ReferenceReprojectionTests(unittest.TestCase):
    def setUp(self):
        self.camera = np.array([[0, 0, 300], [5, 0, 300], [0, 5, 300], [0, 0, 310]], dtype=float)
        self.rotation = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=float)
        self.translation = np.array([50, 25, 10], dtype=float)

    def scan(self, points):
        return points @ self.rotation.T + self.translation

    def test_proper_svd_fit_and_degenerate_markers(self):
        rotation, translation, residual = rigid_fit(self.camera, self.scan(self.camera))
        np.testing.assert_allclose(rotation, self.rotation, atol=1e-10)
        np.testing.assert_allclose(translation, self.translation, atol=1e-10)
        np.testing.assert_allclose(residual, 0, atol=1e-10)
        reflected = self.camera * [-1, 1, 1]
        rotation, _, residual = rigid_fit(self.camera, reflected)
        self.assertAlmostEqual(np.linalg.det(rotation), 1.0)
        self.assertGreater(residual.sum(), 0)
        with self.assertRaisesRegex(ValueError, "non-collinear"):
            rigid_fit(np.arange(9).reshape(3, 3), self.camera[:3])

    def test_occlusion_in_each_view_and_nonpositive_depth(self):
        rig = RectifiedStereo(10, 2, np.eye(3), 4, 0)
        # Coordinates (left u, right u, depth) of the first three points:
        # (5, 4, 4), (6, 4, 2), (6, 2, 1). Each camera has a different occlusion.
        xyz = np.array([[20, 0, 4], [12, 0, 2], [6, 0, 1],
                        [0, 0, 0], [0, 0, -2], [np.nan, 0, 1]])
        d = rig.project(xyz)
        self.assertEqual(np.isfinite(d).sum(), 1)
        self.assertEqual(d[0, 6], -4)
        np.testing.assert_equal(rig.project(xyz[::-1]), d)
        # A closer point outside the left FOV occludes the right match.
        self.assertTrue(np.isnan(rig.project([[28, 0, 4], [10, 0, 1]])).all())
        self.assertTrue(np.isnan(rig.project([[1, 0, 1]])).all())

    def test_intrinsic_scaling_and_signed_disparity(self):
        path = Path(__file__).resolve().parents[1] / "configs/capture/calibration.json"
        rig = RectifiedStereo.from_calibration(path, (640, 512))
        d = rig.project([[0, 0, 1000]])
        actual, = d[np.isfinite(d)]
        p = json.loads(path.read_text())
        expected = (p["P_right"][0][2] - p["K_left"][0][2] + p["P_right"][0][3] / 1000) / 2
        self.assertAlmostEqual(actual, expected, places=4)

    def test_two_registrations_grid_and_fixed_prediction_analysis(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = dict(K_left=[[100, 0, 6], [0, 100, 4], [0, 0, 1]], baseline=10,
                          length_unit="mm", left_image_size=[12, 9], disparity_offset=-2)
            (root / "rig.json").write_text(json.dumps(config))
            camera_points = np.array([[10, 0, 500], [3, 0, 100]], dtype=float)
            np.savez(root / "first.npz", points_mm=self.scan(camera_points),
                     camera_markers_mm=self.camera, scanner_markers_mm=self.scan(self.camera),
                     normals=[[2, 0, 0], [2, 0, 0]])
            second = camera_points.copy()
            second[1, 2] += 1
            np.savez(root / "rescan.npz", points_mm=second + 27, scanner_markers_mm=self.camera + 27)
            prediction = np.zeros((9, 12))
            prediction[4, 9] = 8
            np.save(root / "prediction.npy", prediction)
            row = dict(scan="first.npz", rescan="rescan.npz", predictions={"m": "prediction.npy"},
                       sgm=dict(disparity="prediction.npy", convention="left-right"))
            (root / "scans.jsonl").write_text(json.dumps(row))
            out = root / "projected"
            export(root / "scans.jsonl", root / "rig.json", out, perturb=True)
            reference = out / "references.jsonl"
            refs = json.loads(reference.read_text())
            original = np.load(out / refs["disparity"])
            self.assertEqual(np.isfinite(original).sum(), 2)
            self.assertAlmostEqual(original[4, 8], 0)
            self.assertAlmostEqual(original[4, 9], -8)
            self.assertAlmostEqual(np.load(out / refs["independent"])[4, 9], 2 - 1000/101, places=5)

            perturbed = np.array([np.load(out / f)[4, 9] for f in refs["perturbations"]], dtype=float)
            expected = [2 + shift - 1000 / (100 + s + (t if axis == "z" else 0))
                        for s, axis, t, shift in GRID]
            np.testing.assert_allclose(perturbed, expected, atol=1e-6)
            residuals = perturbed - original[4, 9]
            self.assertAlmostEqual(np.mean(residuals**2), np.mean(residuals[1::3]**2) + 2/3 * .28**2,
                                   places=6)
            analyze(reference, root / "scores", include_zero=True)
            scores = {r["setting"]: r for r in read_csv(root / "scores/scores.csv")}
            self.assertEqual(scores["joint"]["gt_pixels"], "2")
            self.assertEqual(scores["joint"]["boundary_pixels"], "2")
            self.assertAlmostEqual(float(scores["replacement_projected"]["epe_px"]), 0)
            self.assertAlmostEqual(float(scores["replacement_independent"]["epe_px"]), 5/101, places=5)
            self.assertEqual(read_csv(root / "scores/screening.csv")[0]["rejected"], "False")
            with self.assertRaises(FileExistsError):
                export(root / "scans.jsonl", root / "rig.json", out)
