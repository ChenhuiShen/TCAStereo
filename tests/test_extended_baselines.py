"""Baseline deployment, adapters and evaluation without network access or weights."""

import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from baselines.benchmark import PRESETS, benchmark, options
from baselines.check import check
from baselines.data import synthetic_pair
from baselines.mc_stereo import configure, signed_mc_costs, uniform_samples
from baselines.models import ADAPTERS, NETWORKS, SHARED
from baselines.weights import CLASSICAL, ROOT, SUBMODULES, WEIGHTS
from scripts.setup_baselines import selection


class DeploymentTests(unittest.TestCase):
    def test_method_registry_and_offline_selection(self):
        self.assertEqual(set(NETWORKS), set(WEIGHTS))
        self.assertEqual(set(ADAPTERS) | set(SHARED), set(WEIGHTS))
        self.assertEqual(len({value[0] for value in WEIGHTS.values()}), len(WEIGHTS))
        pins = (ROOT / ".gitmodules").read_text(encoding="utf-8")
        for key, folder in SUBMODULES.items():
            self.assertIn(f"path = third_party/{folder}\n", pins)
            self.assertRegex(WEIGHTS[key][2], r"^[0-9a-f]{64}$")
        self.assertEqual(selection("cpu", ["dlnr", "zncc"], False), (["dlnr"], ["dlnr", "zncc"]))
        self.assertEqual(selection("cpu", ["dlnr"], True), (["dlnr"], list(CLASSICAL)))
        self.assertEqual(selection("opencv", None, False), ([], list(CLASSICAL)))
        with self.assertRaises(ValueError):
            selection("opencv", ["mcstereo"], False)

    def test_signed_check_rejects_a_positive_only_predictor(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "stub"
            directory.mkdir()
            records = []
            for i, shift in enumerate([8, -8]):
                records.append(json.dumps(dict(shift_px=shift, output=f"{i}.npy")))
                np.save(directory / f"{i}.npy", np.full((91, 287), 8, dtype=np.float32))
            (directory / "frames.jsonl").write_text("\n".join(records), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "-8 px"):
                check(Path(tmp), ["stub"])
            with (Path(tmp) / "signed_check.csv").open() as f:
                self.assertEqual([r["passed"] for r in csv.DictReader(f)], ["True", "False"])

    def test_mc_stereo_signed_lookup_and_upsampling(self):
        class Network:
            def __init__(self):
                self.args = SimpleNamespace()
                self.uniform_sampler = torch.nn.Identity()
                for i in range(3):
                    setattr(self, f"update_block_{i}", SimpleNamespace(encoder=torch.nn.Identity()))

            def upsample_disp(self, disp, mask):
                return disp * 4

        low = torch.zeros(2, 1, 5, 7)
        torch.testing.assert_close(uniform_samples(low - 2, low + 2, 5)[0, :, 0, 0],
                                   torch.arange(-2, 3, dtype=torch.float32))
        for bound in (32, 192, 512):
            model = Network()
            configure(model, bound, True)
            origin = bound // 4
            for i in range(3):
                plane = getattr(model, f"update_block_{i}").encoder(torch.tensor([0., float(origin)]))
                torch.testing.assert_close(plane, torch.tensor([0., 24.]))
            with patch(__name__ + ".build_correlation_volume", create=True), signed_mc_costs(model):
                self.assertEqual(model.upsample_disp(origin - 2, None), -8)
                left = torch.tensor([[[[1., 2., 3.]]]])
                volume = globals()["build_correlation_volume"](left, left, origin)
                self.assertEqual(volume[0, 0, origin - 1, 0, 0], 2)
                self.assertEqual(volume[0, 0, origin + 1, 0, 2], 6)
            self.assertEqual(model.upsample_disp(2, None), 8)


class BenchmarkTests(unittest.TestCase):
    def test_dataset_presets(self):
        for dataset, methods in PRESETS.items():
            _, args = options(["--dataset", dataset, "--manifest", "test.jsonl", "--output", "out"])
            signed = dataset == "speck3d"
            self.assertEqual(args.bidirectional, signed)
            self.assertEqual(args.max_disp, 512 if signed else 192)
            self.assertEqual(args.gt_convention, "right-left" if signed else "left-right")
            self.assertEqual(tuple(args.methods), methods)
            self.assertEqual(args.iters, 32)
            self.assertIsNone(args.max_width)

    def test_kitti_count_checked_before_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "samples.jsonl"
            manifest.write_text("{}", encoding="utf-8")
            for year, expected in ((2012, 39), (2015, 40)):
                args = options(["--dataset", f"kitti{year}", "--manifest", str(manifest),
                                "--output", str(root / "out"), "--paper-counts"])
                with self.assertRaisesRegex(ValueError, f"{expected} validation pairs"):
                    benchmark(*args)
                self.assertFalse((root / "out").exists())

    def test_speck3d_uses_same_ground_truth_for_matching_and_rescoring(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            left, right, gt, valid = synthetic_pair(-8)
            Image.fromarray(left).save(root / "l.png")
            Image.fromarray(right).save(root / "r.png")
            np.save(root / "projected.npy", -gt * 4)
            manifest = root / "samples.jsonl"
            row = dict(split="val", left="l.png", right="r.png", disparity="projected.npy")
            manifest.write_text(json.dumps(row), encoding="utf-8")
            out = root / "result"
            args = options(["--dataset", "speck3d", "--methods", "zncc", "census",
                            "--manifest", str(manifest), "--output", str(out), "--gt-scale", "4"])
            with contextlib.redirect_stdout(io.StringIO()):
                benchmark(*args)
            with (out / "scores/summary.csv").open() as f:
                scores = list(csv.DictReader(f))
            self.assertEqual(len(scores), 2)
            for row in scores:
                folder = out / "predictions" / row["method"]
                report = json.loads((folder / "summary.json").read_text())
                self.assertEqual(int(row["gt_pixels"]), int(valid.sum()))
                self.assertAlmostEqual(float(row["epe_px"]), report["epe_px"])
                self.assertEqual(float(np.nanmedian(np.load(folder / "000000.npy"))), -8)
                record = json.loads((folder / "run.json").read_text())
                self.assertEqual(record["baseline"]["method"], row["method"])
            with self.assertRaises(FileExistsError):
                benchmark(*args)
