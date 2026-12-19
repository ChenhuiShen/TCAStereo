import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from core.geometry import Combined_Geo_Encoding_Volume
from core.tca.calibration import load_calibration
from infer_tca import build_parser, collect_samples, load_checkpoint, metric_depth


class InferenceTests(unittest.TestCase):
    def test_signed_cost_coordinate_only_shifts_volume_lookup(self):
        features = torch.ones(1, 1, 1, 4)
        cost = torch.arange(8, dtype=torch.float32).reshape(1, 1, 8, 1, 1).expand(1, 1, 8, 1, 4)
        lookup = Combined_Geo_Encoding_Volume(features, features, cost,
                                               num_levels=1, radius=0, zero_index=4)
        result = lookup(-torch.ones_like(features), torch.zeros(1, 1, 4, 1))
        torch.testing.assert_close(result[:, 0], torch.full((1, 1, 4), 3.0))
        torch.testing.assert_close(result[:, 1], torch.ones(1, 1, 4))

    def test_manifest_rt_direction_and_depth_scaling(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            k = [[100, 0, 40], [0, 100, 20], [0, 0, 1]]
            cfg = dict(K_left=k, K_texture=k, left_image_size=[80, 40], length_unit="mm",
                       baseline=50, disparity_offset=4, disparity_sign=-1)
            rt = dict(direction="texture_to_left", R=np.eye(3).tolist(), t=[20, 0, 0])
            for name, value in (("c.json", cfg), ("rt.json", rt)):
                (root / name).write_text(json.dumps(value), encoding="utf-8")
            row = dict(left="a.png", right="b.png", mono_depth="prior.npy",
                       calibration="c.json", rt="rt.json")
            for key in ("left", "right", "mono_depth"):
                (root / row[key]).touch()
            manifest = root / "samples.jsonl"
            manifest.write_text(json.dumps(row), encoding="utf-8")
            args = build_parser().parse_args(["--manifest", str(manifest), "--checkpoint", "x"])
            item, = collect_samples(args)
            cal = load_calibration(item["calibration"], item["rt"], item["rt_direction"])
            runtime = cal.runtime_dict((40, 20), (80, 40), left_padding=(4, 4, 2, 2))
            self.assertAlmostEqual(runtime["T_left_to_texture"][0, 0, 3].item(), -0.02)
            self.assertEqual(runtime["K_left"][0, 0, 2].item(), 24)
            d, valid = metric_depth(np.array([[-3, 2, 5, np.nan]], np.float32), runtime)
            np.testing.assert_allclose(d, [[0.5, 0, 0, 0]])
            np.testing.assert_array_equal(valid, [[True, False, False, False]])

    def test_refuse_missing_or_partial_parameters(self):
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "test.pth"
            model = torch.nn.Linear(2, 1)
            torch.save({"state_dict": {"module.bias": model.bias}}, file)
            with self.assertRaisesRegex(ValueError, "Missing 1"):
                load_checkpoint(model, str(file))
            torch.save({"model": model.state_dict()}, file)
            self.assertFalse(load_checkpoint(model, str(file)))

    def test_missing_cache_is_an_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "missing*.npy")
            args = build_parser().parse_args(["--checkpoint", "x", "--mono-depth", path])
            with self.assertRaisesRegex(FileNotFoundError, "No files matched"):
                collect_samples(args)
