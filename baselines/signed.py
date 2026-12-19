"""Signed left-referenced cost volumes for the pinned IGEV and MoCha models."""

from contextlib import contextmanager
import sys
from unittest.mock import patch

import torch


def group_volume(left, right, maxdisp, num_groups):
    """Column i represents d=i-maxdisp. Invalid matches use upstream zero padding."""
    batch, channels, height, width = left.shape
    if left.shape != right.shape or channels % num_groups or maxdisp <= 0:
        raise ValueError("Expected matching features, a positive range and complete channel groups")
    costs = left.new_zeros(batch, num_groups, 2 * maxdisp, height, width)
    for d in range(max(-maxdisp, 1 - width), min(maxdisp, width)):
        start, stop = max(d, 0), min(width, width + d)
        product = left[..., start:stop] * right[..., start - d:stop - d]
        costs[:, :, d + maxdisp, :, start:stop] = product.reshape(
            batch, num_groups, channels // num_groups, height, stop - start
        ).mean(dim=2)
    return costs


def regress(probability, maxdisp):
    if probability.shape[1] != 2 * maxdisp:
        raise ValueError("Expected exactly 2 * maxdisp signed cost planes")
    shifts = torch.arange(-maxdisp, maxdisp, dtype=probability.dtype, device=probability.device)
    return (probability * shifts[None, :, None, None]).sum(dim=1, keepdim=True)


def centered_lookup(base):
    class SignedLookup(base):
        def __init__(self, left, right, volume, **kwargs):
            super().__init__(left, right, volume, **kwargs)
            self._signed_origin = volume.shape[2] // 2

        def __call__(self, disp, coords):
            # The first lookup indexes d + D. The second indexes the right image
            # at (x + D) - (d + D) = x - d, also at every pooled scale.
            return super().__call__(disp + self._signed_origin, coords + self._signed_origin)

    return SignedLookup


@contextmanager
def signed_costs(model):
    """Replace only the symbols used by this model's forward, never edit a submodule."""
    module = sys.modules[type(model).__module__]
    lookup = centered_lookup(module.Combined_Geo_Encoding_Volume)
    with patch.multiple(module, build_gwc_volume=group_volume, disparity_regression=regress,
                        Combined_Geo_Encoding_Volume=lookup):
        yield
