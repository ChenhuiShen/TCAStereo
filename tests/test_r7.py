import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from baselines.data import boundary_mask, reference_map, StereoMetrics
from core.tca.calibration import load_calibration
from core.tca.fiu import DisparityFusionUnit
from core.tca.gam import GlobalAlignmentModule
from scripts.evaluate import evaluate, aggregate
from scripts.reference_analysis import analyze, screen, sensitivity
from scripts.split_speck3d import COUNTS
from scripts.verify_r7 import DATA, check_printed_results, read_csv, verify, verify_splits
from train_tca import sequence_loss


class PaperDataTests(unittest.TestCase):
    def test_protocol_and_bootstrap(self):
        report = verify()
        self.assertEqual(report, json.loads((DATA / "summary.json").read_text()))
        self.assertEqual(report["scene_bootstrap"]["lower_on_both"], 18)
        self.assertEqual(report["controls"]["b_ViT-L"]["H-E"], [0.14, 0.39])
        self.assertEqual(COUNTS["train"]["pairs"], 22818)
        self.assertEqual(sum(p["pairs"] for p in COUNTS.values()), report["retained_pairs"])

    def test_r7_scoring_partitions(self):
        protocol = json.loads((DATA / "protocol.json").read_text(encoding="utf-8"))
        splits = read_csv(DATA / "dataset_splits.csv")
        verify_splits(splits, protocol)
        self.assertEqual([(s["dataset"], int(s[s["evaluation_split"] + "_pairs"])) for s in splits],
                         [("SceneFlow", 4379), ("KITTI-2012", 39), ("KITTI-2015", 40), ("SPECK3D", 3230)])
        self.assertEqual(protocol["speck3d"]["train"], COUNTS["train"])
        self.assertEqual(protocol["speck3d"]["test"], COUNTS["val"])
        splits[1]["evaluation_split"] = "test"
        with self.assertRaisesRegex(ValueError, "KITTI-2012"):
            verify_splits(splits, protocol)

    def test_r7_printed_precision_and_dashes(self):
        row = dict(method="IGEV++", a="1.33", a_sd="0.00", b="", b_sd="", time_s="0.405")
        page = "IGEV++[33] 1.33±0.00 – 0.405"
        self.assertEqual(check_printed_results(page, [row], ["a", "b"], 5), 3)
        with self.assertRaisesRegex(ValueError, "duplicate method"):
            check_printed_results(page, [row, row], ["a", "b"], 5)
        for edit in (dict(a_sd="0.0"), dict(a_sd=""), dict(b="0.00", b_sd="0.00"),
                     dict(time_s=""), dict(a="1.34")):
            with self.subTest(edit=edit), self.assertRaisesRegex(ValueError, "Table 5"):
                check_printed_results(page, [dict(row, **edit)], ["a", "b"], 5)

    def test_rig_depth_agrees_with_q_and_scaled_intrinsics(self):
        root = DATA.parents[1] / "configs" / "capture"
        config = json.loads((root / "calibration.json").read_text())
        cal = load_calibration(root / "calibration.json", root / "rt_left_to_texture.json")
        runtime = cal.runtime_dict((640, 512), (1280, 1024))
        for d in (-220, 0, 30):
            point = np.array(config["Q"]) @ [100, 200, d, 1]
            expected_m = point[2] / point[3] / 1000
            actual = runtime["K_left"][0, 0, 0] * cal.baseline / (d / 2 - runtime["disparity_offset"])
            self.assertAlmostEqual(actual.item(), expected_m, places=6)
        self.assertAlmostEqual(cal.T_left_to_texture[0, 3].item(), -0.122165202, places=6)

    def test_boundary_endpoints_no_diagonals_and_threshold(self):
        gt = np.array([[0, 3, 7], [2, np.nan, 3], [4, 4, 4]], dtype=float)
        valid = np.ones_like(gt, bool)
        expected = [[0, 1, 1], [0, 0, 1], [0, 0, 0]]
        np.testing.assert_array_equal(boundary_mask(gt, valid), expected)
        valid[0, 2] = False
        self.assertFalse(boundary_mask(gt, valid).any())

    def test_boundary_pooling_empty_and_partial_prediction(self):
        metric = StereoMetrics()
        valid = np.ones((1, 3), bool)
        metric.add(np.array([[0, 0, 0]]), np.zeros((1, 3)), valid)
        self.assertIsNone(metric.summary()["b_epe_px"])
        metric.add(np.array([[np.nan, -1, 1]]), np.array([[5, -2, 1]]), valid)
        item = metric.summary()
        self.assertEqual(item["empty_boundary_frames"], 1)
        self.assertEqual(item["boundary_pixels"], 2)
        self.assertEqual(item["boundary_invalid_predictions"], 1)
        self.assertEqual(item["b_epe_px"], 1)
        self.assertEqual(item["epe_px"], 0.2)
        self.assertEqual(item["boundary_coverage_pct"], 50)

    def test_sign_valid_zero_and_r7_loss(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ref.npy"
            np.save(path, [[-1200, 0, 6, np.inf]])
            gt, valid = reference_map(path, gt_scale=2, include_zero=True, gt_convention="right-left")
            np.testing.assert_array_equal(gt[valid], [600, 0, -3])
            gt = torch.from_numpy(gt)[None, None]
            mask = torch.from_numpy(valid)[None]
            pred = torch.nan_to_num(gt, neginf=0)
            loss, _ = sequence_loss([pred + 2, pred + 1], pred + 10, gt, mask, gamma=0.9)
            self.assertAlmostEqual(loss.item(), 0.5 + 0.9 * 2 + 1, places=6)

    def test_common_domains_and_screening(self):
        d = np.zeros((1, 20), dtype=np.float32)
        valid = np.ones_like(d, dtype=bool)
        sgm = d.copy()
        sgm[0, :2] = [3, 4]
        self.assertFalse(screen(d, valid, sgm)["rejected"])
        sgm[0, 0] = 3.1
        self.assertTrue(screen(d, valid, sgm)["rejected"])
        maps = [(d + 0.25, valid.copy()) for _ in range(36)]
        maps[3][1][0, 0] = False
        domain, rms = sensitivity(d, valid, maps)
        self.assertEqual(domain.sum(), 19)
        np.testing.assert_allclose(rms[domain], 0.25)
        self.assertTrue(np.isnan(rms[0, 0]))

    def test_replacement_keeps_projected_boundary_and_common_domain(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.save(root / "gt.npy", [[2, 6, 7, 8]])
            np.save(root / "ind.npy", [[2, 3, 7, 0]])
            np.save(root / "pert.npy", [[2, 6.3, 7.5, 0]])
            manifest = root / "test.jsonl"
            row = dict(disparity="gt.npy", independent="ind.npy", predictions={"m": "gt.npy"},
                       perturbations=["pert.npy"] * 36)
            manifest.write_text(json.dumps(row), encoding="utf-8")
            analyze(manifest, root / "results", "left-right")
            rows = {r["setting"]: r for r in read_csv(root / "results/scores.csv")}
            self.assertEqual(rows["replacement_independent"]["gt_pixels"], "3")
            self.assertEqual(rows["replacement_independent"]["boundary_pixels"], "2")
            self.assertEqual(float(rows["replacement_independent"]["b_epe_px"]), 1.5)
            self.assertEqual(rows["joint"]["gt_pixels"], "3")
            self.assertEqual([int(rows[k]["gt_pixels"]) for k in ("low", "medium", "high")], [1, 1, 1])

    def test_pairing_is_scene_weighted_and_runs_preserve_seed(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            manifest = root / "test.jsonl"
            rows = [dict(left=f"l{i}", right=f"r{i}", scene_id=str(i), split="test",
                         disparity=f"gt{i}.npy") for i in range(2)]
            manifest.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            runs = []
            for seed in range(2):
                methods = {}
                for key in ("t", "s"):
                    path = root / (key + str(seed))
                    methods[key] = path
                    path.mkdir()
                    with (path / "frames.jsonl").open("w") as index:
                        for i, row in enumerate(rows):
                            gt = np.array([[5, -2] * (1 + i)])
                            np.save(root / row["disparity"], gt)
                            np.save(path / f"{i}.npy", gt + (i * 2 + seed if key == "t" else 0))
                            print(json.dumps(dict(left=str(root / row["left"]), right=str(root / row["right"]),
                                                  output=f"{i}.npy")), file=index)
                output = root / str(seed)
                scores = evaluate(manifest, methods, output, seed=seed, strict=True)
                self.assertAlmostEqual(scores[0]["b_epe_px"], 4 / 3 + seed)
                runs.append(output)
            aggregate(runs, root / "pair", ("t", "s"))
            report = json.loads((root / "pair/scene_bootstrap.json").read_text())
            self.assertEqual(report["seeds"], [0, 1])
            self.assertEqual(report["b_epe_px"]["mean"], 1.5)
            self.assertEqual(len(read_csv(root / "pair/scene_seed_results.csv")), 8)
            for seed, run in enumerate(runs):
                path = run / "evaluation.json"
                cfg = json.loads(path.read_text(encoding="utf-8"))
                details = dict(architecture=dict(gam_output="gate", bypass_gate=bool(seed)),
                               config=dict(seed=seed), sha256=dict(checkpoint=str(seed), prior="same"))
                cfg["run_info"]["t"] = dict(details=details)
                path.write_text(json.dumps(cfg), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Inconsistent model configuration"):
                aggregate(runs, root / "mixed", ("t", "s"))
            details["architecture"]["bypass_gate"] = False
            path.write_text(json.dumps(cfg), encoding="utf-8")
            aggregate(runs, root / "matched", ("t", "s"))
            np.save(methods["t"] / "0.npy", [[np.nan, 2]])
            with self.assertRaisesRegex(ValueError, "strict"):
                evaluate(manifest, methods, root / "bad", strict=True)


class R7NetworkTests(unittest.TestCase):
    def test_left_inverse_prior_and_support(self):
        torch.manual_seed(7)
        z = torch.linspace(1.0, 2.0, 64).view(1, 1, 8, 8)
        disp = 5 / z - 4
        q = 1.7 / (z - 0.4)
        q[..., 0, 0] = -torch.inf
        cal = dict(K_left=torch.tensor([[[200., 0, 16], [0, 200., 16], [0, 0, 1]]]),
                   baseline=torch.tensor([0.1]), disparity_offset=torch.tensor([-16.]))
        gam = GlobalAlignmentModule(r7=True, prior_view="left")
        result = gam(disp, q, cal, (32, 32))
        self.assertEqual(int(result.fit_points), 63)
        self.assertEqual(int(result.consensus), 63)
        self.assertAlmostEqual(result.alpha.item(), 1.7, places=4)
        self.assertAlmostEqual(result.beta.item(), 0.4, places=4)
        self.assertFalse(bool(result.valid_left[..., 0, 0]))
        torch.testing.assert_close(result.aligned_disparity_left[result.valid_left], disp[result.valid_left])
        failed = gam(disp, torch.ones_like(q), cal, (32, 32))
        self.assertFalse(failed.valid_left.any())
        fixed = GlobalAlignmentModule(r7=True, prior_view="left", fixed_alignment=(1.7, 0.4))
        torch.testing.assert_close(fixed(disp, q, cal, (32, 32)).aligned_disparity_left,
                                   result.aligned_disparity_left, atol=1e-5, rtol=1e-5)

    def test_r7_fiu_uses_shared_encoder_and_preserves_residual_direction(self):
        gate = DisparityFusionUnit(128, 8)
        current = torch.linspace(-4, 4, 64).view(1, 1, 8, 8)
        valid = current > 0
        residual, a = gate(-current, current, -current, valid)
        torch.testing.assert_close(residual[~valid], -current[~valid])
        self.assertTrue(bool(((a >= 0) & (a <= 1)).all()))
        self.assertTrue(bool((residual * -current >= 0).all()))
        residual.sum().backward()
        self.assertIsNotNone(gate.encoder.encoder[0].weight.grad)
