import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from baselines.run import parse_args
from baselines.signed import centered_lookup, group_volume, regress
from core.geometry import Combined_Geo_Encoding_Volume
from core.submodule import build_gwc_volume_shining, dispartty_regression_shining
from scripts.evaluate import aggregate, evaluate
from scripts.split_speck3d import assign, export


class SignedVolumeTests(unittest.TestCase):
    def test_volume_and_regression_match_tca_both_signs(self):
        left = torch.eye(8).T.reshape(1, 8, 1, 8).requires_grad_()
        for shift in (-2, 2):
            right = torch.roll(left, -shift, dims=-1)
            cost = group_volume(left, right, 4, 1)
            torch.testing.assert_close(cost, build_gwc_volume_shining(left, right, 4, 1))
            p = cost[:, 0, :, :, 3:5] * 8
            d = regress(p, 4)
            torch.testing.assert_close(d, torch.full_like(d, shift))
            torch.testing.assert_close(d, dispartty_regression_shining(p, 4))
            d.sum().backward()
            self.assertGreater(left.grad.abs().sum().item(), 0)

    def test_geometry_shift_leaves_all_pairs_lookup_unchanged(self):
        x = torch.arange(8).reshape(1, 1, 1, 8).float()
        cost = torch.arange(64).reshape(1, 1, 8, 1, 8).float()
        native = Combined_Geo_Encoding_Volume(x, x, cost, radius=1, zero_index=4)
        adapted = centered_lookup(Combined_Geo_Encoding_Volume)(x, x, cost, radius=1)
        coords = x.permute(0, 2, 3, 1)
        for d in (x - 4, 1.5 - x):
            torch.testing.assert_close(native(d, coords), adapted(d, coords))

    def test_opencv_interval(self):
        self.assertEqual(parse_args(["--synthetic", "--bidirectional"]).max_disp, 32)
        args = parse_args(["--synthetic", "--bidirectional", "--max-disp", "64"])
        self.assertEqual((args.min_disp, args.num_disp), (-64, 128))


class ReproductionTests(unittest.TestCase):
    def test_partition_is_scene_level_and_order_independent(self):
        rows = [{"scene_id": str(i // 2)} for i in range(392)]
        split = assign(rows, 21)
        self.assertEqual(split, assign(rows[::-1], 21))
        self.assertEqual(list(split.values()).count("val"), 21)
        with self.assertRaisesRegex(ValueError, "leakage"):
            assign([dict(scene_id="same", split=s) for s in ("train", "val")])
        with self.assertRaisesRegex(ValueError, "replace"):
            assign([dict(scene_id="x", split="val")], 1)

    def test_split_rebases_paths_and_checks_counts(self):
        configs = Path(__file__).resolve().parents[1] / "configs"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            for part in ("train", "val"):
                row = dict(scene_id=part, split=part,
                           calibration=str(configs / "calibration.example.json"),
                           rt=str(configs / "rt_left_to_texture.example.json"))
                for key in ("left", "right", "texture", "disparity"):
                    row[key] = f"{part}_{key}.npy"
                    (root / row[key]).touch()
                rows.append(row)
            index = root / "index.jsonl"
            index.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            target = root / "splits"
            with self.assertRaisesRegex(ValueError, "Counts differ"):
                export(index, target, paper_counts=True)
            report = export(index, target)
            self.assertEqual(report["counts"]["train"]["scenes"], 1)
            val = json.loads((target / "val.jsonl").read_text(encoding="utf-8"))
            self.assertEqual((target / val["left"]).resolve(), root / "val_left.npy")

    def test_score_same_pixels_and_reject_mismatches(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "val.jsonl"
            row = dict(left="l.png", right="r.png", disparity="gt.npy", scene_id="s", mask="mask.npy")
            manifest.write_text(json.dumps(row), encoding="utf-8")
            np.save(root / "gt.npy", [[-16, 0, 16, 40]])
            np.save(root / "mask.npy", [[1, 1, 1, 0]])
            paths = dict(left=str(root / "l.png"), right=str(root / "r.png"))
            outputs = []
            for i in range(2):
                tca, base, scored = (root / f"{k}{i}" for k in ("tca", "base", "scores"))
                tca.mkdir()
                base.mkdir()
                disp = np.array([[-8, 5, 8 + i * 2, 0]], dtype=np.float32)
                np.save(tca / "000000_l_disparity.npy", disp)
                np.save(base / "000000.npy", disp)
                (tca / "000000_l_alignment.json").write_text(json.dumps(dict(paths, demo_only=True)))
                report = base / "frames.jsonl"
                report.write_text(json.dumps(dict(paths, output="000000.npy")))
                methods = {"tca": tca, "base": base}
                with self.assertRaisesRegex(ValueError, "Synthetic"):
                    evaluate(manifest, methods, scored, gt_scale=2)
                result = evaluate(manifest, methods, scored, gt_scale=2, allow_demo=True)
                self.assertEqual([v["epe_px"] for v in result], [i, i])
                self.assertEqual([v["gt_pixels"] for v in result], [2, 2])
                outputs.append(scored)
            aggregate(outputs, root / "combined")
            with (root / "combined/mean_std.csv").open(encoding="utf-8") as stream:
                table = list(csv.DictReader(stream))
            self.assertEqual(float(table[0]["epe_px_mean"]), 0.5)
            self.assertAlmostEqual(float(table[0]["epe_px_sd"]), np.sqrt(0.5))
            with self.assertRaisesRegex(ValueError, "distinct evaluation directories"):
                aggregate([outputs[0], outputs[0]], root / "repeated")
            report.write_text(json.dumps(dict(paths, left="other.png", output="000000.npy")))
            with self.assertRaisesRegex(ValueError, "path/order mismatch"):
                evaluate(manifest, methods, root / "bad", allow_demo=True)
