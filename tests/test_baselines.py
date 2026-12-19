import csv
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from baselines.data import Metrics, read_map, synthetic_pair
from baselines.models import opencv_predictor
from baselines.run import predict_pair
from baselines.weights import prepare, ROOT


class BaselineTests(unittest.TestCase):
    def test_resized_prediction_returns_original_pixels(self):
        image = np.zeros((64, 192, 3), dtype=np.uint8)

        def predict(left, right):
            self.assertEqual(left.shape, (32, 96, 3))
            self.assertEqual(left.shape, right.shape)
            return np.full(left.shape[:2], -5, dtype=np.float32)

        result = predict_pair(predict, image, image, 96)
        self.assertEqual(result.shape, (64, 192))
        self.assertTrue((result == -10).all())

    def test_bad_counts_invalid_and_uses_pixel_weighting(self):
        score = Metrics()
        for pred in ([np.nan, 2, 3], [5]):
            shape = (1, len(pred))
            score.add(np.array(pred).reshape(shape), np.ones(shape), np.ones(shape, bool))
        self.assertEqual(score.summary(), {
            "gt_pixels": 4, "coverage_pct": 75, "epe_px": 7 / 3,
            "bad1_pct": 75, "bad2_pct": 50, "bad3_pct": 50,
        })
        empty = Metrics()
        empty.add(np.array([np.inf]), np.ones(1), np.array([True]))
        self.assertIsNone(empty.summary()["epe_px"])
        self.assertEqual(empty.summary()["bad1_pct"], 100)

    def test_read_pfm_variants(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "example.pfm"
            for dims, scale, dtype in [(b"3 2", b"1", ">f4"), (b"3\n2", b"-1", "<f4")]:
                values = np.arange(6, dtype=dtype).reshape(2, 3)
                path.write_bytes(b"Pf\n" + dims + b"\n" + scale + b"\n" + values[::-1].tobytes())
                np.testing.assert_array_equal(read_map(path), values)

    def test_bm_sgbm_signed_disparities(self):
        left, right, _, _ = synthetic_pair()
        for method in ("bm", "sgbm"):
            predictor = opencv_predictor(method, -16, 32, 9)
            for a, b, truth in [(left, right, 8), (right, left, -8)]:
                disp = predictor(a, b)
                self.assertEqual(disp.dtype, np.float32)
                self.assertAlmostEqual(float(np.nanmedian(disp)), truth, delta=0.25)
                self.assertTrue(np.isnan(disp).any())

    def test_cli_manifest_scale_mask_and_repeated_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            left, right, gt, valid = synthetic_pair()
            Image.fromarray(left[:, :, 0]).save(folder / "left.png")
            Image.fromarray(right).save(folder / "right.png")
            Image.fromarray((gt * 256).astype(np.uint16)).save(folder / "disp.png")
            valid[:, :50] = False
            np.save(folder / "mask.npy", valid)
            row = dict(left="left.png", right="right.png", texture="unused.png",
                       disparity="disp.png", mask="mask.npy")
            manifest = folder / "test.jsonl"
            manifest.write_text((json.dumps(row) + "\n") * 2, encoding="utf-8")
            out = folder / "results"
            subprocess.run([sys.executable, "-B", "-m", "baselines.run", "--manifest", str(manifest),
                            "--methods", "sgbm", "--gt-scale", "256", "--num-disp", "32",
                            "--output", str(out)], cwd=ROOT, check=True, stdout=subprocess.PIPE)
            with (out / "summary.csv").open(encoding="utf-8") as stream:
                summary, = csv.DictReader(stream)
            self.assertEqual(int(summary["gt_pixels"]), int(valid.sum()) * 2)
            self.assertLess(float(summary["epe_px"]), 0.1)
            for index in range(2):
                self.assertEqual(np.load(out / "sgbm" / f"{index:06d}.npy").shape, gt.shape)

    def test_bad_download_not_published(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch("baselines.weights.urlopen", return_value=io.BytesIO(b"<html>Error</html>")):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    prepare("raft", Path(tmp), False)
            self.assertEqual(list(Path(tmp).iterdir()), [])
