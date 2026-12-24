"""IGEV++ Scene Flow predictor with left-referenced multi-range signed matching."""

from importlib import import_module
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from .signed import group_volume, regress


def _ranges(max_disp):
    """Preserve the official 192/384/768 px ranges, capped at the requested bound."""
    if max_disp <= 0 or max_disp % 32:
        raise ValueError("IGEV++ requires a positive multiple of 32 for max_disp")
    bound = max_disp // 4
    return min(48, bound), min(96, bound), bound


def _center(radius):
    """The upstream forward slices prefixes. Select the centered interval before aggregation."""
    def crop(module, inputs):
        volume, *rest = inputs
        middle = volume.shape[2] // 2
        return (volume[:, :, middle-radius:middle+radius].contiguous(), *rest)
    return crop


def _pad_aggregation(module, planes, signed):
    # Each pretrained 3-D hourglass expects 48 planes and has three stride-2
    # levels. Restore that minimum context, then trim before softmax and lookup.
    extra = max(48 - planes, -planes % 8)
    before = extra // 2 if signed else 0
    if extra:
        def pad(layer, inputs):
            volume, features = inputs
            return F.pad(volume, (0, 0, 0, 0, before, extra - before)), features

        def trim(layer, inputs, output):
            return output[:, :, before:before + planes].contiguous()

        module.register_forward_pre_hook(pad)
        module.register_forward_hook(trim)


def _signed_regression(probability, maxdisp, interval):
    # The first two volumes have already been center-cropped. Their physical
    # bin spacing is 1, 2, or 4 pixels of the quarter-resolution grid.
    return regress(probability, probability.shape[1] // 2) * interval


def _signed_lookup(base, geometry):
    class SignedLookup(base):
        def __call__(self, disp, coords):
            # Each geometry volume has its own origin after patch aggregation
            # and pooling. All-pairs image correlations still sample x - d.
            origins = {id(v): v.shape[-1] // 2 for v in
                       [*self.geo_volume0_pyramid, self.geo_volume1, self.geo_volume2]}
            sample = geometry.bilinear_sampler

            def centered(volume, xy):
                if id(volume) in origins:
                    xy = xy.clone()
                    xy[..., 0] += origins[id(volume)]
                return sample(volume, xy)

            with patch.object(geometry, "bilinear_sampler", centered):
                return super().__call__(disp, coords)

    return SignedLookup


def predictor(src, path, device, iters, max_disp, bidirectional):
    """Load the official IGEV++ network in an isolated baseline worker."""
    import timm

    src = Path(src)
    if not (src / "core/igev_stereo.py").is_file():
        raise FileNotFoundError(f"Initialize the IGEV++ submodule at {src}")
    if "core" in sys.modules:
        raise RuntimeError("Run IGEV++ in its own process via python -m baselines.run")
    small, medium, large = _ranges(max_disp)
    factor = 2 if bidirectional else 1
    args = SimpleNamespace(
        hidden_dims=[128] * 3, n_downsample=2, n_gru_layers=3, corr_levels=2, corr_radius=4,
        mixed_precision=False, precision_dtype="float32", max_disp=max_disp,
        # In signed mode request the entire volume and crop around d=0 in the hooks.
        s_disp_range=2 * large if bidirectional else small,
        m_disp_range=2 * large if bidirectional else medium,
        l_disp_range=factor * large, s_disp_interval=1, m_disp_interval=2, l_disp_interval=4,
    )
    sys.path.insert(0, str(src))
    with patch.object(sys, "dont_write_bytecode", True):
        stereo = import_module("core.igev_stereo")
        geometry = import_module("core.geometry")
        extractor = import_module("core.extractor")
        padder_class = import_module("core.utils.utils").InputPadder

    def backbone(architecture, **kwargs):
        net = timm.create_model(architecture, **dict(kwargs, pretrained=False))
        if not hasattr(net, "act1") and hasattr(net.bn1, "act"):
            net.act1 = torch.nn.Identity()
        return net

    with patch.object(extractor, "timm", SimpleNamespace(create_model=backbone)):
        model = stereo.IGEVStereo(args)
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("state_dict", state.get("model", state))
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()}, strict=True)
    del state
    model.to(device).eval()

    if bidirectional:
        model.cost_agg0.register_forward_pre_hook(_center(small))
        model.patch0.register_forward_pre_hook(_center(medium))
        lookup = _signed_lookup(stereo.Combined_Geo_Encoding_Volume, geometry)
    _pad_aggregation(model.cost_agg0, factor * small, bidirectional)
    _pad_aggregation(model.cost_agg1, factor * medium // 2, bidirectional)
    _pad_aggregation(model.cost_agg2, factor * large // 4, bidirectional)

    @torch.inference_mode()
    def predict(left, right):
        pair = [torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1)[None].to(device, torch.float32)
                for im in (left, right)]
        padder = padder_class(pair[0].shape, divis_by=32)
        if bidirectional:
            with patch.multiple(stereo, build_gwc_volume=group_volume,
                                disparity_regression=_signed_regression, Combined_Geo_Encoding_Volume=lookup):
                output = model(*padder.pad(*pair), iters=iters, test_mode=True)
        else:
            output = model(*padder.pad(*pair), iters=iters, test_mode=True)
        return padder.unpad(output)[0, 0].float().cpu().numpy()

    return predict
