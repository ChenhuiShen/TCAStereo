import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from core.tca.calibration import load_calibration
from core.tca.gam import GlobalAlignmentModule


class GeometryRegressions(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "calibration.json"
        self.data = dict(K_left=np.eye(3).tolist(), K_texture=np.eye(3).tolist(),
                         baseline=50, units={"length": "mm"})
        self.path.write_text(json.dumps(self.data))

    def test_external_RT_inherits_units_and_is_inverted_once(self):
        reverse = np.array([[0, -1, 0, 100], [1, 0, 0, -40], [0, 0, 1, 50]], dtype=float)
        binary, mapping = self.path.with_name("rt.npy"), self.path.with_name("rt.json")
        np.save(binary, reverse)
        mapping.write_text(json.dumps({"T_texture_to_left": reverse.tolist()}))
        for cal in (load_calibration(self.path, binary, "texture_to_left"),
                    load_calibration(self.path, mapping)):
            self.assertAlmostEqual(cal.baseline, 0.05)
            np.testing.assert_allclose(cal.T_left_to_texture[:3, :3], reverse[:, :3].T)
            np.testing.assert_allclose(cal.T_left_to_texture[:3, 3], [0.04, 0.10, -0.05])

    def test_raw_rt_can_use_a_different_unit_from_baseline(self):
        self.path.write_text(json.dumps(dict(self.data, translation_unit="cm")))
        rt = np.eye(4)
        rt[0, 3] = -2.5
        binary = self.path.with_name("rt.npy")
        np.save(binary, rt)
        calibration = load_calibration(self.path, binary)
        self.assertAlmostEqual(calibration.baseline, 0.05)
        self.assertAlmostEqual(calibration.T_left_to_texture[0, 3].item(), -0.025)

    def test_invalid_parameters_fail_at_load(self):
        for name, bad in [("baseline", float("nan")), ("disparity_sign", 0),
                          ("disparity_offset", float("inf")), ("K_left", np.ones((3, 3)).tolist())]:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                self.path.write_text(json.dumps(dict(self.data, **{name: bad})))
                load_calibration(self.path, left_view=True)

    def test_shared_matrices_mixed_signs_and_invalid_sample(self):
        k = torch.diag(torch.tensor([20., 20., 1.]))
        calibration = dict(K_left=k, K_texture=k, T_left_to_texture=torch.eye(4),
                           baseline=0.1, disparity_sign=[1., -1., 1.], disparity_offset=[-8., 8., 0.])
        depth = torch.linspace(1, 2, 16).reshape(1, 1, 4, 4)
        first = -4 + 1/depth
        disp = torch.cat((first, -first, torch.full_like(first, float("nan"))))
        # Left intrinsics are scaled by 1/2, so projection into the original grid
        # samples every second texture pixel. The invalid batch item stays empty.
        mono = depth.reciprocal().repeat_interleave(2, -1).repeat_interleave(2, -2).repeat(3, 1, 1, 1)
        gam = GlobalAlignmentModule(r7=True, fixed_alignment=(1., 0.))
        result = gam(disp, mono, calibration, (8, 8))
        self.assertEqual(result.fit_points.tolist(), [16, 16, 0])
        self.assertEqual(result.fit_valid.tolist(), [True, True, False])
        torch.testing.assert_close(result.aligned_disparity_left[:2], disp[:2])
        self.assertFalse(result.valid_left[2].any())
        self.assertTrue((result.aligned_disparity_left[2] == 0).all())
        with self.assertRaisesRegex(ValueError, "K_left"):
            gam(disp, mono, dict(calibration, K_left=torch.eye(4)), (8, 8))
        with self.assertRaisesRegex(ValueError, "baseline"):
            gam(disp, mono, dict(calibration, baseline=torch.ones(3, 2)), (8, 8))

    def test_nearest_depth_after_translation_and_half_pixel_edges(self):
        gam = GlobalAlignmentModule(r7=True)
        k = torch.eye(3).unsqueeze(0)
        rt = torch.eye(4).unsqueeze(0)
        rt[0, 0, 3] = 1
        # u=0, z=1 and u=1, z=4 collide. u=2, z=2 maps to 2.5 outside width 3.
        depth = torch.tensor([[[[1., 4., 2.]]]])
        projected, mask = gam._project_depth(depth, k, rt, k, (1, 3))
        self.assertEqual(mask.flatten().tolist(), [False, True, False])
        self.assertEqual(projected.flatten().tolist(), [0., 1., 0.])

    def test_legacy_half_pixel_ties_and_outer_bound(self):
        k = torch.eye(3).unsqueeze(0)
        rt = torch.eye(4).unsqueeze(0)
        rt[0, 0, 3] = 0.5
        depth = torch.tensor([[[[1., 0., 1.]]]])
        for r7, expected in ((True, [False, True, False]), (False, [True, False, False])):
            _, mask = GlobalAlignmentModule(r7=r7)._project_depth(depth, k, rt, k, (1, 3))
            self.assertEqual(mask.flatten().tolist(), expected)

    def test_small_cue_spread_keeps_valid_consensus_slope(self):
        gam = GlobalAlignmentModule(r7=True)
        cue = torch.linspace(1e-4, 2e-4, 64)
        target = 2000 * cue + 0.1
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(51)
            alpha, beta, valid, count = gam._ransac_fit(cue, target)
        self.assertTrue(valid)
        self.assertEqual(count, 64)
        torch.testing.assert_close(alpha * cue + beta, target)

    def test_replicated_padding_is_excluded_from_ransac(self):
        cal = load_calibration(self.path, left_view=True)
        runtime = cal.runtime_dict((4, 4), (4, 4), left_padding=(2, 2, 2, 2))
        # 16 measured pixels plus 48 copies must still fail the 32-point minimum.
        depth = torch.linspace(1, 2, 64).reshape(1, 1, 8, 8)
        result = GlobalAlignmentModule(r7=True, prior_view="left")(
            0.05 / depth, 1 / depth, runtime, (8, 8))
        self.assertEqual(result.fit_points.item(), 16)
        self.assertFalse(result.valid_left.any())
