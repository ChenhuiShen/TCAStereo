"""Load one upstream model per process to isolate their top-level core/nets packages."""

from contextlib import nullcontext
from importlib import import_module
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from .weights import ROOT, SUBMODULES, WEIGHTS

NETWORKS = tuple(SUBMODULES)
ADAPTERS = {"dlnr": "dlnr", "igevpp": "igev_plus"}
SHARED = {
    "raft": ("", "raft_stereo", "RAFTStereo"),
    "igev": ("IGEV-Stereo", "igev_stereo", "IGEVStereo"),
    "selective": ("Selective-IGEV", "igev_stereo", "IGEVStereo"),
    "mcstereo": ("", "mc_stereo", "MCStereo"),
    "mocha": ("MoCha-Stereo", "mocha_stereo", "Mocha"),
}


def _network(method, max_disp):
    folder, module, name = SHARED[method]
    src = ROOT / "third_party" / SUBMODULES[method] / folder
    if not (src / "core" / f"{module}.py").is_file():
        raise FileNotFoundError(f"Missing {src}. Run git submodule update --init")
    if "core" in sys.modules or "nets" in sys.modules:
        raise RuntimeError("Run each deep model in a fresh process via python -m baselines.run")
    sys.path.insert(0, str(src))
    model_class = getattr(import_module(f"core.{module}"), name)
    args = SimpleNamespace(
        hidden_dims=[128] * 3, n_downsample=2, n_gru_layers=3, slow_fast_gru=False,
        corr_levels=4 if method == "raft" else 2, corr_radius=4, corr_implementation="reg",
        shared_backbone=False, context_norm="batch", mixed_precision=False,
        precision_dtype="float32", max_disp=max_disp,
    )
    if method == "raft":
        return model_class(args)

    if method == "mcstereo":
        args.feature_extractor = "convnext"

    # Full checkpoints already contain all backbone parameters. Override
    # only the extractor's factory during construction to avoid extra downloads.
    import timm
    from torch import nn

    def backbone(architecture, **kwargs):
        kwargs.pop("pretrained_cfg", None)
        net = timm.create_model(architecture, **dict(kwargs, pretrained=False))
        if method in ("igev", "selective") and not hasattr(net, "act1"):
            # timm 1.x includes MobileNet's activation inside bn1.
            if not hasattr(net.bn1, "act"):
                raise RuntimeError("Unexpected MobileNet stem. Use the pinned timm version.")
            net.act1 = nn.Identity()
        return net

    extractor = import_module("core.extractor")
    with patch.object(extractor, "timm", SimpleNamespace(create_model=backbone)):
        return model_class(args)


def deep_predictor(method, directory, device, iters, max_disp, bidirectional=False):
    import torch
    from .signed import signed_costs

    path = directory / WEIGHTS[method][0]
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run python -m baselines.weights --methods {method}")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use --device cpu or install a CUDA build of PyTorch.")
    # The upstream repositories track no ignore rule for __pycache__.
    with patch.object(sys, "dont_write_bytecode", True):
        if method in ADAPTERS:
            adapter = import_module(f".{ADAPTERS[method]}", __package__)
            return adapter.predictor(ROOT / "third_party" / SUBMODULES[method], path, device,
                                     iters, max_disp, bidirectional)
        model = _network(method, max_disp)
        padder_class = import_module("core.utils.utils").InputPadder
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("state_dict", state.get("model", state))
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()}, strict=True)
    del state
    model.to(device).eval()
    if method == "mcstereo":
        from .mc_stereo import configure, signed_mc_costs
        configure(model, max_disp, bidirectional)

    @torch.inference_mode()
    def predict(left, right):
        # RAFT has all-pairs row correlations. To let its Scene Flow checkpoint
        # search the requested range in nonnegative coordinates, shift the
        # left coordinate origin by D and rebase both the output and crop.
        offset = max_disp if bidirectional and method == "raft" else 0
        if offset:
            left = np.pad(left, ((0, 0), (offset, 0), (0, 0)), mode="edge")
            right = np.pad(right, ((0, 0), (0, offset), (0, 0)), mode="edge")
        pair = [torch.from_numpy(im).permute(2, 0, 1)[None].to(device, torch.float32)
                for im in (left, right)]
        padder = padder_class(pair[0].shape, divis_by=32)
        context = nullcontext()
        if bidirectional and method in ("igev", "selective", "mocha"):
            context = signed_costs(model)
        elif bidirectional and method == "mcstereo":
            context = signed_mc_costs(model)
        with context:
            output = model(*padder.pad(*pair), iters=iters, test_mode=True)
        # RAFT estimates horizontal flow x_right - x_left.
        disp = -output[1] if method == "raft" else output
        if method == "mcstereo":
            disp = output[1]
        return padder.unpad(disp)[0, 0, :, offset:].float().cpu().numpy() - offset

    return predict


def opencv_predictor(method, min_disp, num_disp, block_size):
    import cv2

    if method == "bm":
        matcher = cv2.StereoBM_create(numDisparities=num_disp, blockSize=block_size)
        matcher.setMinDisparity(min_disp)
    else:
        matcher = cv2.StereoSGBM_create(
            minDisparity=min_disp, numDisparities=num_disp, blockSize=block_size,
            P1=8 * block_size ** 2, P2=32 * block_size ** 2, uniquenessRatio=10,
            disp12MaxDiff=1, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )

    def predict(left, right):
        height, width = left.shape[:2]
        required = max(0, min_disp + num_disp) - min(0, min_disp) + block_size
        if min(height, width) < block_size or width <= required:
            raise ValueError("Image too small. Reduce --num-disp or --block-size.")
        gray = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in (left, right)]
        disp = matcher.compute(*gray).astype(np.float32) / 16.0
        disp[disp <= min_disp - 1] = np.nan
        return disp

    return predict
