"""Prevent silent changes of dataset split, camera grid and prior at inference."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image
import torch

from baselines.data import read_map
from cache_depth_prior import cache_destinations, load_rgb
from core.tca.calibration import load_calibration
from core.tca.depth_anything import DepthAnythingV2Prior
from core.tca.fiu import DisparityFusionUnit, FusionIterationUnit
from core.TCAStereo import TCAStereo
from train_tca import sequence_loss
from core.tca.prior_cache import cache_metadata_path, inspect_cache
from core.tri_camera_dataset import TriCameraDataset
from infer_tca import build_parser, collect_samples, load_mono_depth, run_samples, validate_prior
from scripts.demo_tca import prepare
from scripts.run_record import file_hash


class InputRegressions(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.manifest = prepare(self.root)
        self.row = json.loads(self.manifest.read_text(encoding="utf-8"))
        self.args = build_parser().parse_args([
            "--architecture", "r7", "--manifest", str(self.manifest),
            "--checkpoint", str(self.root / "prior.npy"), "--output-directory", str(self.root / "out")])

    def save(self):
        self.manifest.write_text(json.dumps(self.row), encoding="utf-8-sig")

    def test_train_split_and_bom(self):
        for split in ("test", "val", "typo"):
            self.row["split"] = split
            self.save()
            with self.assertRaisesRegex(ValueError, "split=train"):
                TriCameraDataset(str(self.manifest), training=True)
        self.row["split"] = "train"
        self.save()
        dataset = TriCameraDataset(str(self.manifest), training=True)
        self.assertEqual(len(dataset), 1)
        self.assertTrue(dataset.samples[0]["demo_only"])
        collect_samples(self.args)
        self.assertTrue(self.args.demo_input)

    def test_same_size_third_camera_cache_cannot_be_relabelled_by_cli(self):
        self.args.prior_view = "left"
        with self.assertRaisesRegex(ValueError, "mono_view"):
            collect_samples(self.args)
        with self.assertRaisesRegex(ValueError, "mono_view"):
            TriCameraDataset(str(self.manifest), prior_view="left")
        del self.row["mono_view"]
        self.save()
        with self.assertRaisesRegex(ValueError, "mono_view"):
            collect_samples(self.args)
        del self.row["texture"]
        self.save()
        np.save(self.root / "prior.npy", np.ones((32, 64)))
        rows = collect_samples(self.args)
        with self.assertRaisesRegex(ValueError, "stereo grid"):
            run_samples(self.args, None, rows, torch.device("cpu"))
        with self.assertRaisesRegex(ValueError, "full left image"):
            TriCameraDataset(str(self.manifest), prior_view="left")[0]

    def test_sidecar_checks_frame_hash_camera_and_weights(self):
        cache = self.root / "prior.npy"
        source = self.root / "texture.png"
        spec = dict(encoder="vits", blocks=[0, 1, 2, 3], sha256="weights", input_size=112)
        record = dict(format="tca-depth-v1", view="texture", prior=spec,
                      source_sha256=file_hash(source), cache_sha256=file_hash(cache))
        cache_metadata_path(cache).write_text(json.dumps(record), encoding="utf-8")
        self.assertEqual(inspect_cache(cache, "texture", source), spec)
        self.assertEqual(TriCameraDataset(str(self.manifest)).cache_settings, spec)
        collect_samples(self.args)
        self.assertEqual(self.args.cache_settings, spec)
        fake = SimpleNamespace(args=self.args, depth_prior=None)
        validate_prior(fake, dict(prior_settings=spec))
        for key, value in (("encoder", "vitb"), ("blocks", [2, 5, 8, 11]), ("sha256", "other")):
            with self.assertRaisesRegex(ValueError, key):
                validate_prior(fake, dict(prior_settings=dict(spec, **{key: value})))
        with self.assertRaisesRegex(ValueError, "prior-view"):
            inspect_cache(cache, "left", source)
        with self.assertRaisesRegex(ValueError, "different source"):
            inspect_cache(cache, "texture", self.root / "right.png")
        np.save(cache, np.zeros((64, 128)))
        with self.assertRaisesRegex(ValueError, "checksum"):
            collect_samples(self.args)

    def test_cache_name_collisions_and_pfm_units(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            cache_destinations(["A/001.png", "B/001.png"], self.root)
        destination, = cache_destinations(["A/001.png"], self.root)
        destination.touch()
        with self.assertRaises(FileExistsError):
            cache_destinations(["A/001.png"], self.root)
        path = self.root / "prior.pfm"
        for header in (b"3 2", b"3\n2"):
            path.write_bytes(b"Pf\n" + header + b"\n-2.0\n" + np.ones((2, 3), "<f4").tobytes())
            np.testing.assert_array_equal(read_map(path), load_mono_depth(str(path), "cpu")[0, 0])
            self.assertEqual(load_mono_depth(str(path), "cpu")[0, 0, 0, 0].item(), 2.0)

    def test_gam_auto_restores_initialization_for_trained_control(self):
        self.args.use_fiu = False
        model = SimpleNamespace(args=self.args, depth_prior=None, gam_output="diagnostic")
        checkpoint = {"args": {"gam_output": "initialize"}}
        validate_prior(model, checkpoint)
        self.assertEqual(model.gam_output, "initialize")
        self.args.gam_output = model.gam_output = "diagnostic"
        validate_prior(model, checkpoint)
        self.assertEqual(model.gam_output, "diagnostic")

    def test_embedded_rt_and_different_translation_unit(self):
        path = self.root / "calibration.json"
        cfg = json.loads(path.read_text())
        cfg.update(T_left_to_texture=np.eye(4).tolist(), translation_unit="m")
        cfg["T_left_to_texture"][0][3] = -0.025
        path.write_text(json.dumps(cfg), encoding="utf-8")
        del self.row["rt"]
        self.save()
        row, = collect_samples(self.args)
        calibration = load_calibration(row["calibration"], row.get("rt"))
        self.assertAlmostEqual(calibration.baseline, 0.05)
        self.assertAlmostEqual(calibration.T_left_to_texture[0, 3].item(), -0.025)

    def test_high_bit_depth_and_dark_batch_normalization(self):
        high = self.root / "texture.png"
        Image.fromarray(np.full((64, 128), 512, np.uint16)).save(high)
        with self.assertRaisesRegex(ValueError, "8-bit"):
            load_rgb(str(high), "cpu")
        with self.assertRaisesRegex(ValueError, "8-bit"):
            TriCameraDataset(str(self.manifest))[0]

        class Average(torch.nn.Module):
            def forward(self, image):
                return image.mean(dim=1)

        adapter = DepthAnythingV2Prior(encoder="vits", model=Average(), input_size=100)
        self.assertEqual(adapter._resize_shape(50, 75), (112, 154))
        dark = torch.ones(1, 3, 16, 32)
        alone = adapter(dark)
        together = adapter(torch.cat([dark, dark * 255]))
        torch.testing.assert_close(alone, together[:1])
        torch.testing.assert_close(alone, adapter(dark / 255, pixel_scale=1))

    def test_fiu_nonfinite_prior_does_not_contaminate_neighbors(self):
        disparity = torch.ones(1, 1, 4, 8)
        prior = disparity.clone()
        prior[..., 0, 0] = torch.nan
        residual = torch.full_like(disparity, 2.)
        for unit in (FusionIterationUnit(), DisparityFusionUnit(8)):
            result, gate = unit(prior, disparity, residual, torch.ones_like(prior, dtype=torch.bool))
            self.assertTrue(torch.isfinite(result).all())
            self.assertEqual(gate[0, 0, 0, 0].item(), 1.)
            self.assertEqual(result[0, 0, 0, 0].item(), 2.)

    def test_r7_sequence_supervision_reaches_disparity_classifier(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(21)
            args = build_parser().parse_args([
                "--architecture", "r7", "--checkpoint", "example", "--max-disp", "32",
                "--no-use-gam", "--no-use-fiu", "--no-use-gem",
                "--stereo-repeats", "1", "1", "1", "1", "1", "1"])
            model = TCAStereo(args).train()
            model.freeze_bn()
            left, right = torch.rand(2, 1, 3, 64, 128) * 255
            initial, sequence = model(left, right, iters=2)
            truth = torch.ones_like(initial)
            loss, _ = sequence_loss(sequence, initial, truth, truth)
            loss.backward()
            grad = model.classifier.weight.grad
            self.assertIsNotNone(grad)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().sum().item(), 0)
