import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.evaluate import aggregate, evaluate, model_settings, predictions
from scripts.evaluate_kitti import evaluate_kitti


class ScoringRegressions(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = self.root / "val.jsonl"
        self.row = dict(left="left.png", right="right.png", scene_id="S01", disparity="gt.npy")
        self.manifest.write_text(json.dumps(self.row), encoding="utf-8")
        self.source = {key: str(self.root / self.row[key]) for key in ("left", "right")}
        np.save(self.root / "gt.npy", [[2., 6.]])

    def test_single_pair_inference_and_stale_reports(self):
        run = self.root / "run.json"
        report = self.root / "left_alignment.json"
        run.write_text(json.dumps(dict(inference_run_id="new")), encoding="utf-8")
        for stale in (None, "old"):
            report.write_text(json.dumps(dict(self.source, inference_run_id=stale)), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "run ID mismatch"):
                list(predictions(self.root, [self.row], self.manifest, False))
        report.write_text(json.dumps(dict(self.source, inference_run_id="new")), encoding="utf-8")
        np.save(self.root / "left_disparity.npy", [[2., 5.]])
        with contextlib.redirect_stdout(io.StringIO()):
            result = evaluate(self.manifest, {"tca": self.root}, self.root / "scores")
        self.assertEqual(result[0]["epe_px"], 0.5)
        run.unlink()
        with self.assertRaisesRegex(ValueError, "run ID mismatch"):
            list(predictions(self.root, [self.row], self.manifest, False))
        report.write_text(json.dumps(self.source), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Synthetic"):
            list(predictions(self.root, [dict(self.row, demo_only=True)], self.manifest, False))
        run.write_text(json.dumps(dict(config=dict(demo_only=True))), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Synthetic"):
            list(predictions(self.root, [self.row], self.manifest, False))
        self.assertEqual(list(predictions(self.root, [self.row], self.manifest, True)),
                         [self.root / "left_disparity.npy"])
        (self.root / "frames.jsonl").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            list(predictions(self.root, [self.row], self.manifest, True))

    def test_reference_reuse_and_demo_flag_in_frames(self):
        frames = self.root / "frames.jsonl"
        entry = dict(self.source, output="./gt.npy", demo_only=True)
        frames.write_text(json.dumps(entry), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Synthetic"):
            evaluate(self.manifest, {"a": self.root}, self.root / "scores")
        with self.assertRaisesRegex(ValueError, "reference file"):
            evaluate(self.manifest, {"a": self.root}, self.root / "scores", allow_demo=True)
        entry.update(output="pred.npy", demo_only=False)
        self.manifest.write_text("\n".join([json.dumps(self.row)] * 2), encoding="utf-8")
        frames.write_text("\n".join([json.dumps(entry)] * 2), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate prediction"):
            evaluate(self.manifest, {"a": self.root}, self.root / "scores")

    def test_kitti_rejects_reference_reuse_and_inconsistent_domains(self):
        item = dict(id="a", split="val", prediction="gt.npy", gt_noc="noc.npy", gt_all="gt.npy")
        self.manifest.write_text(json.dumps(item), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "reference file"):
            evaluate_kitti(2012, self.manifest)
        np.save(self.root / "pred.npy", [[5., 6.]])
        np.save(self.root / "noc.npy", [[5., 0.]])
        item.update(prediction="pred.npy")
        self.manifest.write_text(json.dumps(item), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "GT values disagree"):
            evaluate_kitti(2012, self.manifest)

    def test_disallow_mixed_scene_files(self):
        outputs = []
        for seed in (0, 1):
            directory = self.root / str(seed)
            directory.mkdir()
            (directory / "frames.jsonl").write_text(
                json.dumps(dict(self.source, output="disp.npy")), encoding="utf-8")
            np.save(directory / "disp.npy", [[2., 5.]])
            outputs.append(directory / "scores")
            with contextlib.redirect_stdout(io.StringIO()):
                evaluate(self.manifest, {"a": directory}, outputs[-1], seed=seed)
        source = (outputs[0] / "scenes.csv").read_bytes()
        (outputs[1] / "scenes.csv").write_bytes(source)
        with self.assertRaisesRegex(ValueError, "seed mismatch"):
            aggregate(outputs, self.root / "aggregate")

    def test_baseline_settings_and_training_step(self):
        def run(step=42, **config):
            return model_settings(dict(details=dict(training=dict(step=step), config=config)))

        self.assertEqual(run(seed=0), run(seed=1))
        self.assertNotEqual(run(step=12), run(step=24))
        self.assertNotEqual(run(iters=4), run(iters=32))
        self.assertNotEqual(run(bidirectional=True), run(bidirectional=False))
