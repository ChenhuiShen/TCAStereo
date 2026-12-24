"""DLNR Scene Flow adapter with optional signed disparity in the original left view."""

from importlib import import_module
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


def _select_signed(left, right, positive, negative, max_disp):
    """Choose the best per-pixel correspondence without consulting a reference map."""
    import cv2

    y, x = np.indices(positive.shape, dtype=np.float32)

    def cost(disp):
        u = x - disp
        valid = ((u >= 0) & (u <= x.shape[1] - 1) & (disp >= -max_disp) & (disp < max_disp))
        sampled = cv2.remap(right, u, y, cv2.INTER_LINEAR)
        error = cv2.absdiff(left, sampled).mean(axis=2, dtype=np.float32)
        aggregate = cv2.blur(np.where(valid, error, 255.0), (5, 5))
        return np.where(valid, aggregate, np.inf)

    a, b = cost(positive), cost(negative)
    # Preserve a real network prediction in occlusions. In a tie (including
    # two out-of-frame projections), prefer the smaller absolute displacement.
    take_first = (a < b) | ((a == b) & (np.abs(positive) <= np.abs(negative)))
    return np.where(take_first, positive, negative)


def predictor(src, path, device, iters, max_disp, bidirectional):
    """Load upstream DLNR once per worker, using its regular PyTorch correlation."""
    import torch

    src = Path(src).resolve()
    if not (src / "core" / "dlnr.py").is_file():
        raise FileNotFoundError(f"Missing DLNR in {src}. Run git submodule update --init")
    if iters < 1 or max_disp < 1:
        raise ValueError("DLNR requires positive iters and max_disp")
    if "core" in sys.modules or "nets" in sys.modules:
        raise RuntimeError("Run DLNR in a fresh process via python -m baselines.run")

    with patch.object(sys, "dont_write_bytecode", True), patch.object(sys, "path", [str(src), *sys.path]):
        model_class = import_module("core.dlnr").DLNR
        padder_class = import_module("core.utils.utils").InputPadder
    args = SimpleNamespace(hidden_dims=[128] * 3, n_downsample=2, n_gru_layers=3,
                           corr_levels=4, corr_radius=4, corr_implementation="reg",
                           shared_backbone=True, slow_fast_gru=False, mixed_precision=False)
    model = model_class(args)
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("state_dict", state.get("model", state))
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()}, strict=True)
    del state
    model.to(device).eval()

    @torch.inference_mode()
    def one_view(left, right):
        # Four correlation levels use a 1/4-resolution field. Keep at least two
        # entries at the coarsest level to avoid a zero grid-normalization divisor.
        if left.shape[1] <= 32:
            raise ValueError("DLNR requires a working width greater than 32 pixels")
        tensors = [torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1)[None].to(device, torch.float32)
                   for im in (left, right)]
        padder = padder_class(tensors[0].shape, divis_by=32)
        _, flow = model(*padder.pad(*tensors), iters=iters, test_mode=True)
        return -padder.unpad(flow)[0, 0].float().cpu().numpy()

    def predict(left, right):
        positive = one_view(left, right)
        if not bidirectional:
            return positive
        # Reflection negates x_left - x_right. Undo the reflection on the
        # output grid as well. Both predictions refer to the same left pixel.
        negative = -one_view(left[:, ::-1], right[:, ::-1])[:, ::-1]
        if not np.isfinite(positive).all() or not np.isfinite(negative).all():
            raise ValueError("DLNR returned non-finite flow")
        return _select_signed(left, right, positive, negative, max_disp)

    return predict
