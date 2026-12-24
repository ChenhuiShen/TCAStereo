import unittest

import numpy as np

from baselines.data import synthetic_pair
from baselines.dlnr import _select_signed


class DlnrTests(unittest.TestCase):
    def test_mixed_signs_in_one_pair(self):
        left, right, _, _ = synthetic_pair(8)
        right[45:] = synthetic_pair(-8)[1][45:]
        pos = np.full(left.shape[:2], 8, np.float32)
        result = _select_signed(left, right, pos, -pos, 32)
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_array_equal(result[:42, 11:-11], 8)
        np.testing.assert_array_equal(result[48:, 11:-11], -8)

    def test_range_and_ties(self):
        left = np.zeros((24, 80, 3), np.uint8)
        pos = np.full(left.shape[:2], 4, np.float32)
        # [-4, 4) excludes +4. A valid negative candidate wins.
        result = _select_signed(left, left, pos, -pos, 4)
        np.testing.assert_array_equal(result[:, 10:-10], -4)
        # Both candidates have the same photometric error.
        result = _select_signed(left, left, pos, -pos / 2, 32)
        np.testing.assert_array_equal(result[:, 10:-10], -2)
        # Both fall outside the image, so keep the smaller magnitude.
        result = _select_signed(left, left, pos * 30, -pos * 25, 512)
        np.testing.assert_array_equal(result, -100)
