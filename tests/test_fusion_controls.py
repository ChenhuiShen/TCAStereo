"""Control tests for the public R7 implementation. All inputs are synthetic."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from core.TCAStereo import TCAStereo, gam_route, recurrent_start
from core.extractor import retain_stages
from core.tca.depth_anything import select_prior_blocks
from core.tca.gem import FrequencyGeometryBlock
from core.tri_camera_dataset import TriCameraDataset
from infer_tca import build_parser, collect_samples
from scripts.demo_tca import prepare
from scripts.verify_r7 import DATA, read_csv, verify_parameter_scope


class FusionControls(unittest.TestCase):
    def test_real_spatial_filter_matches_four_full_fft_branches(self):
        block = FrequencyGeometryBlock(3, weights="real")
        self.assertNotIn("frequency_weight_imag", block.state_dict())
        with torch.no_grad():
            block.frequency_weight_real.normal_()
        for h, w in ((7, 10), (6, 9)):
            x = torch.randn(2, 3, h, w, requires_grad=True)
            weights = block._frequency_weights(h, w)
            self.assertFalse(weights.is_complex())
            # Mirror positive columns and invert the row index to complete
            # an even full spectrum, excluding the Nyquist column if present.
            partner = weights[..., 1:(w + 1) // 2].flip((-2, -1)).roll(1, dims=-2)
            full = torch.cat((weights, partner), -1)
            spatial = torch.fft.ifft2(torch.fft.fft2(x)[:, None] * full[None])
            self.assertLess(spatial.imag.abs().max().item(), 1e-5)
            expected = spatial.real.sum(1)
            actual = torch.fft.irfft2(torch.fft.rfft2(x)[:, None] * weights[None], s=(h, w)).sum(1)
            torch.testing.assert_close(actual, expected)
            block(x).square().mean().backward()
            gradient = block.frequency_weight_real.grad
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertTrue((gradient.flatten(1).abs().sum(1) > 0).all())

    def test_prefix_keeps_pretrained_stage_and_intermediate_dependencies(self):
        stages = nn.Sequential(*(nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2)) for _ in range(6)))
        truncated = retain_stages(stages, [1] * 6)
        self.assertIs(truncated[5][0], stages[5][0])
        for counts in ([0] * 6, [1] * 5, [3] * 6):
            with self.assertRaises(ValueError):
                retain_stages(stages, counts)
        model = SimpleNamespace(pretrained=SimpleNamespace(blocks=nn.ModuleList(stages)),
                                intermediate_layer_idx={"vits": [2, 5, 8, 11]})
        for invalid in ([1, 1, 2, 3], [-1, 0, 1, 2], [3, 2, 1, 0], [1, 3, 4, 6]):
            with self.assertRaises(ValueError):
                select_prior_blocks(model, "vits", invalid)
        select_prior_blocks(model, "vits", [0, 1, 3, 4])
        self.assertEqual(len(model.pretrained.blocks), 5)
        self.assertIs(model.pretrained.blocks[2], stages[2])
        self.assertEqual(model.intermediate_layer_idx["vits"], [0, 1, 3, 4])

    def test_route_selection_and_partial_support(self):
        args = build_parser().parse_args(["--checkpoint", "example", "--architecture", "r7"])
        self.assertEqual(gam_route(args), "gate")
        args.gam_output = "initialize"
        with self.assertRaisesRegex(ValueError, "gam-output"):
            gam_route(args)
        args.use_fiu = False
        alignment = SimpleNamespace(valid_left=torch.tensor([True, False]),
                                    aligned_disparity_left=torch.tensor([-5., 0.]))
        initial = torch.tensor([2., 4.])
        start = recurrent_start(initial, alignment, gam_route(args))
        torch.testing.assert_close(start, torch.tensor([-5., 4.]))
        args.gam_output = "auto"
        self.assertEqual(gam_route(args), "diagnostic")
        self.assertIs(recurrent_start(initial, alignment, gam_route(args)), initial)
        args.use_gam = False
        self.assertEqual(gam_route(args), "off")

    def test_stereo_control_skips_texture_rt_and_cached_prior(self):
        with tempfile.TemporaryDirectory() as temp:
            path = prepare(Path(temp))
            row = json.loads(path.read_text())
            for field in ("rt", "mono_depth", "texture"):
                row[field] = "unused"
            path.write_text(json.dumps(row))
            sample = TriCameraDataset(str(path), use_gam=False)[0]
            self.assertNotIn("mono_depth", sample)
            args = build_parser().parse_args(["--checkpoint", "example", "--manifest", str(path),
                                               "--no-use-gam", "--no-use-fiu"])
            self.assertFalse({"texture", "rt", "mono_depth"} & set(collect_samples(args)[0]))

    @torch.no_grad()
    def test_forward_gate_bypass_diagnostics_and_initialization(self):
        # The same stereo weights are used in all four paths, including
        # the identity control. A fixed fit gives predictable geometric support.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            args = build_parser().parse_args([
                "--checkpoint", "example", "--architecture", "r7", "--max-disp", "32",
                "--prior-view", "left", "--no-shining", "--fixed-alignment", "1", "0",
                "--stereo-repeats", "1", "1", "1", "1", "1", "1", "--gem-weights", "real"])
            model = TCAStereo(args).eval()
            left, right = torch.rand(2, 1, 3, 64, 128) * 255
            cal = dict(K_left=torch.tensor([[[120., 0, 64], [0, 120., 32], [0, 0, 1]]]),
                       baseline=0.05)
            prior = torch.ones(1, 1, 64, 128)
            prior[..., :32] = torch.nan

            def run(q):
                return model(left, right, mono_depth=q, calibration=cal, iters=2, test_mode=True,
                             return_details=True)

            gated = run(prior)
            model.bypass_gate = True
            bypass = run(prior)
            self.assertTrue((bypass["fiu_attention"] == 1).all())
            self.assertFalse(torch.allclose(gated["disparity"], bypass["disparity"]))
            model.bypass_gate = False
            model.fiu = None
            model.gam_output = "diagnostic"
            diagnostic = run(prior)
            torch.testing.assert_close(diagnostic["disparity"], bypass["disparity"])
            torch.testing.assert_close(run(2 * prior)["disparity"], diagnostic["disparity"])
            model.gam_output = "initialize"
            control = run(prior)
            valid = control["gam_valid_left"]
            self.assertTrue(valid.any() and (~valid).any())
            start = control["recurrent_start_low"]
            torch.testing.assert_close(start[valid], control["gam_aligned_disparity"][valid])
            torch.testing.assert_close(start[~valid], control["initial_disparity_low"][~valid])
            self.assertFalse(torch.allclose(control["disparity"], diagnostic["disparity"]))
            torch.testing.assert_close(run(torch.full_like(prior, torch.nan))["disparity"],
                                       diagnostic["disparity"])


class ParameterTableTests(unittest.TestCase):
    def test_separate_counting_conventions(self):
        rows = read_csv(DATA / "parameter_scope.csv")
        methods = read_csv(DATA / "04_sceneflow.csv")
        model = json.loads((DATA / "protocol.json").read_text(encoding="utf-8"))["model"]
        verify_parameter_scope(rows, methods, model)
        for method, key, value in (("TCAStereo", "frozen_m", "29.00"),
                                   ("MonSter", "total_m", "53.38"),
                                   ("DEFOM-Stereo", "table4_scope", "total"),
                                   ("IGEV++", "table4_params_m", "29.53")):
            edited = [dict(r, **{key: value}) if r["method"] == method else r for r in rows]
            with self.subTest(method=method), self.assertRaises(ValueError):
                verify_parameter_scope(edited, methods, model)
