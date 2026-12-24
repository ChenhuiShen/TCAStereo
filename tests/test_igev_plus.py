"""Regression checks for the IGEV++ multi-range signed adapter, without weights."""

from types import SimpleNamespace
import unittest

import torch

from baselines.igev_plus import _center, _pad_aggregation, _ranges, _signed_lookup, _signed_regression


class IGEVPlusTests(unittest.TestCase):
    def test_ranges_and_centered_intervals(self):
        self.assertEqual(_ranges(768), (48, 96, 192))
        self.assertEqual(_ranges(512), (48, 96, 128))
        self.assertEqual(_ranges(32), (8, 8, 8))
        with self.assertRaises(ValueError):
            _ranges(40)
        volume = torch.arange(-128, 128).view(1, 1, -1, 1, 1)
        for radius in (48, 96):
            cropped, = _center(radius)(None, (volume,))
            torch.testing.assert_close(cropped.flatten(), torch.arange(-radius, radius))

    def test_signed_regression_per_scale(self):
        for step in (1, 2, 4):
            p = torch.zeros(2, 16, 1, 1)
            p[0, 6] = p[1, 10] = 1
            actual = _signed_regression(p, 16 * step, step)
            torch.testing.assert_close(actual.flatten(), torch.tensor([-2., 2.]) * step)

    def test_crop_and_aggregation_padding_preserve_origin(self):
        class IdentityHourglass(torch.nn.Module):
            def forward(self, volume, features):
                self.shape = volume.shape
                return volume

        layer = IdentityHourglass()
        layer.register_forward_pre_hook(_center(8))
        _pad_aggregation(layer, 16, signed=True)
        volume = torch.arange(-64, 64).view(1, 1, -1, 1, 1)
        result = layer(volume, None)
        self.assertEqual(layer.shape[2], 48)
        torch.testing.assert_close(result.flatten(), torch.arange(-8, 8))

    def test_all_pairs_still_samples_real_right_image_coordinates(self):
        def sample(volume, xy):
            return xy[..., 0].item()

        geometry = SimpleNamespace(bilinear_sampler=sample)

        class Base:
            geo_volume0_pyramid = [torch.empty(96), torch.empty(48)]
            geo_volume1 = torch.empty(96)
            geo_volume2 = torch.empty(64)
            image_corr = torch.empty(128)

            def __call__(self, d, x):
                return [geometry.bilinear_sampler(volume, torch.tensor([u, 0.]))
                        for volume, u in zip([*self.geo_volume0_pyramid, self.geo_volume1,
                                              self.geo_volume2, self.image_corr],
                                             [d, d/2, d/2, d/4, x-d])]

        lookup = _signed_lookup(Base, geometry)()
        self.assertEqual(lookup(-8, 10), [40, 20, 44, 30, 18])
        self.assertEqual(lookup(8, 10), [56, 28, 52, 34, 2])
        self.assertIs(geometry.bilinear_sampler, sample)
