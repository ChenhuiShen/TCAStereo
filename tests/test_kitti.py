import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from scripts.evaluate_kitti import evaluate_kitti, load_map


class KittiTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = self.root / "val.jsonl"

    def write_manifest(self, *rows):
        self.manifest.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
        return self.manifest

    def sample(self, key, pred, noc, all_gt, fg=None):
        row = dict(id=key, split="val")
        for field, arr in (("prediction", pred), ("gt_noc", noc), ("gt_all", all_gt), ("foreground", fg)):
            if arr is not None:
                row[field] = f"{key}_{field}.npy"
                np.save(self.root / row[field], np.asarray([arr], dtype=np.float32))
        return row

    def test_2012_png_scale_bad3_and_pixel_pooling(self):
        a = self.sample("a", [13.5, 14.5, np.nan], [10.5, 0, 0], [10.5, 10.5, 0])
        b = self.sample("b", [16, 10], [10, 10], [10, 10])
        Image.fromarray(np.array([[2688, 2688, 0]], dtype=np.uint16)).save(self.root / "gt.png")
        a["gt_all"] = "gt.png"
        report = evaluate_kitti(2012, self.write_manifest(a, b))
        self.assertEqual(report["metrics"], {
            "k12_noc_bad3_pct": 100 / 3, "k12_noc_avgerr_px": 3,
            "k12_all_bad3_pct": 50, "k12_all_avgerr_px": 13 / 4,
        })
        self.assertEqual(report["counts"]["all_pixels"], 4)
        self.assertEqual(report["frames"][0]["all_error_sum_px"], 7)

    def test_2015_d1_strict_conjunction_foreground_and_empty_regions(self):
        # Three pixels and exactly 5% are both inliers. A 4 px error at 100 px also passes.
        row = self.sample("a", [13, 105, 104, 106, 14], [10, 100, 100, 100, 0],
                          [10, 100, 100, 100, 10], [1, 0, 0, 7, 0])
        Image.fromarray(np.array([[1, 0, 0, 7, 0]], dtype=np.uint8)).save(self.root / "fg.png")
        row["foreground"] = "fg.png"
        scores = evaluate_kitti(2015, self.write_manifest(row))
        self.assertEqual(scores["metrics"], {
            "k15_noc_d1_fg_pct": 50, "k15_noc_d1_all_pct": 25,
            "k15_all_d1_fg_pct": 50, "k15_all_d1_all_pct": 40,
        })
        empty = self.sample("b", [15], [0], [10], [0])
        metrics = evaluate_kitti(2015, self.write_manifest(empty))["metrics"]
        self.assertIsNone(metrics["k15_noc_d1_all_pct"])
        self.assertIsNone(metrics["k15_all_d1_fg_pct"])
        self.assertEqual(metrics["k15_all_d1_all_pct"], 100)

    def test_validation_list_and_map_checks(self):
        a = self.sample("a", [10], [10], [10])
        for year, rows, message in (
            (2015, [a], "foreground"),
            (2012, [a, a], "Duplicate id"),
            (2012, [a, dict(a, id="other")], "Duplicate gt_all"),
            (2012, [dict(a, split="train")], "split=val"),
            (2012, [self.sample("b", [np.nan], [10], [10])], "finite predictions"),
            (2012, [self.sample("c", [10, 10], [10, 10], [0, 10])], "subset"),
            (2012, [self.sample("d", [10, 10], [10], [10])], "shape"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                evaluate_kitti(year, self.write_manifest(*rows))
        for year, count in ((2012, 39), (2015, 40)):
            with self.assertRaisesRegex(ValueError, f"expected {count}"):
                evaluate_kitti(year, self.write_manifest(a), paper_counts=True)
        Image.fromarray(np.array([[10]], dtype=np.uint8)).save(self.root / "bad.png")
        with self.assertRaisesRegex(ValueError, "16-bit"):
            load_map(self.root / "bad.png")
        np.save(self.root / "bad.npy", np.array([[256]], dtype=np.uint16))
        with self.assertRaisesRegex(ValueError, "floating point"):
            load_map(self.root / "bad.npy")

    def test_baseline_directory_path_check(self):
        row = self.sample("a", [12], [11], [11])
        row.update(left="left.png", right="right.png")
        entry = dict(left=str(self.root / "left.png"), right=str(self.root / "right.png"),
                     output=row.pop("prediction"))
        (self.root / "frames.jsonl").write_text(json.dumps(entry), encoding="utf-8")
        scores = evaluate_kitti(2012, self.write_manifest(row), self.root)
        self.assertEqual(scores["metrics"]["k12_all_avgerr_px"], 1.0)
        row["left"] = "incorrect.png"
        with self.assertRaisesRegex(ValueError, "mismatch"):
            evaluate_kitti(2012, self.write_manifest(row), self.root)
