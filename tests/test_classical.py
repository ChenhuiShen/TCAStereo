import unittest

import numpy as np

from baselines.classical import _census, predictor
from baselines.data import synthetic_pair


class LocalMatchingTests(unittest.TestCase):
    def test_signed_shifts_and_valid_interior(self):
        for method, margin in (("census", 6), ("zncc", 4)):
            match = predictor(method, -32, 64, 9)
            for shift in (8, -8):
                with self.subTest(method=method, shift=shift):
                    left, right, gt, _ = synthetic_pair(shift)
                    disp = match(left, right)
                    self.assertEqual(disp.shape, gt.shape)
                    self.assertEqual(disp.dtype, np.float32)
                    self.assertEqual(float(np.nanmedian(disp)), shift)
                    # The complete support of the true match must be in both images.
                    interior = np.s_[margin:-margin, margin + max(0, shift):gt.shape[1] - margin + min(0, shift)]
                    np.testing.assert_array_equal(disp[interior], gt[interior])

    def test_census_descriptor_orientation_and_hamming(self):
        image = np.full((5, 5), 15, np.uint8)
        image[0, 0] = image[4, 4] = 14
        image[0, 1] = 16
        self.assertEqual(_census(image).item(), (1 << 23) + 1)

    def test_exact_support_for_one_candidate_and_oversized_range(self):
        rng = np.random.default_rng(3)
        image = rng.integers(0, 256, (19, 31, 3), dtype=np.uint8)
        for method, margin in (("census", 4), ("zncc", 2)):
            for d in (-8, 0, 8):
                with self.subTest(method=method, disparity=d):
                    right = np.roll(image, -d, axis=1)
                    disp = predictor(method, d, 1, 5)(image, right)
                    wanted = np.full(image.shape[:2], np.nan, dtype=np.float32)
                    wanted[margin:-margin, margin + max(0, d):31 - margin + min(0, d)] = d
                    np.testing.assert_array_equal(disp, wanted)
            full = predictor(method, -100000, 200000, 5)(image, image)
            self.assertTrue((full[margin:-margin, margin:-margin] == 0).all())
            for d in (-100, 100):
                self.assertTrue(np.isnan(predictor(method, d, 3, 5)(image, image)).all())
            self.assertTrue(np.isnan(predictor(method, -2, 4, 21)(image, image)).all())

    def test_textureless_windows_and_tied_maxima(self):
        stripes = np.arange(32, dtype=np.uint8) % 2
        pattern = np.broadcast_to(stripes[None, :, None], (17, 32, 3)).copy()
        blank = np.full_like(pattern, 102)
        for method in ("census", "zncc"):
            match = predictor(method, 0, 3, 5)
            self.assertTrue(np.isnan(match(blank, pattern)).all())
            self.assertTrue(np.isnan(match(pattern, blank)).all())
            # Disparities zero and two are indistinguishable in repeated stripes.
            self.assertTrue(np.isnan(match(pattern, pattern)[5:-5, 7:-7]).all())
            # A unique better score supersedes any ties among weaker candidates.
            rng = np.random.default_rng(24)
            image = rng.integers(0, 100, pattern.shape, dtype=np.uint8)
            right = np.roll(image * 2 + 25, -2, axis=1)
            self.assertTrue((match(image, right)[5:-5, 7:-7] == 2).all())

    def test_invalid_settings(self):
        for args in (("unknown", -8, 16, 5), ("zncc", -4, 0, 5), ("census", 0, 4, 6)):
            with self.assertRaises(ValueError):
                predictor(*args)
        match = predictor("census", 0, 1, 5)
        valid = np.ones((16, 24, 3), np.uint8)
        for invalid in (valid[..., 0], valid[:, 1:], valid.astype(np.float32)):
            with self.assertRaises(ValueError):
                match(valid, invalid)
