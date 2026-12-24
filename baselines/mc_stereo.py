"""MC-Stereo adaptations for device-independent sampling and signed disparity."""

from contextlib import contextmanager
import sys
from unittest.mock import patch

import torch

from .signed import group_volume


def uniform_samples(low, high, number_of_samples):
    # Upstream uses Tensor.get_device(), which returns -1 on CPU.
    steps = torch.arange(number_of_samples, device=low.device, dtype=low.dtype)
    return low + ((high - low) / (number_of_samples - 1)) * steps.view(1, -1, 1, 1)


def configure(model, max_disp, bidirectional):
    model.args.max_disp = max_disp
    model.uniform_sampler.forward = uniform_samples
    if bidirectional:
        # Keep top-k, local sampling and lookup in plane coordinates. Map
        # only the encoder's disparity feature back to its training interval
        # [0, 192/4). Zero disparity is the middle plane in signed mode.
        def normalized_motion(module, inputs):
            return (inputs[0] * (192 / (2 * max_disp)), *inputs[1:])

        for block in (model.update_block_0, model.update_block_1, model.update_block_2):
            block.encoder.register_forward_pre_hook(normalized_motion)


@contextmanager
def signed_mc_costs(model):
    module = sys.modules[type(model).__module__]
    upsample = model.upsample_disp

    def volume(left, right, maxdisp):
        # MC uses a mean over all channels, i.e. one correlation group.
        return group_volume(left, right, maxdisp, 1)

    def signed_upsample(disp, mask):
        # Subtract before convex upsampling so border padding remains zero.
        return upsample(disp - model.args.max_disp // 4, mask)

    with patch.object(module, "build_correlation_volume", volume), \
            patch.object(model, "upsample_disp", signed_upsample):
        yield
