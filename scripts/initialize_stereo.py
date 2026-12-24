"""Initialize the trainable TCAStereo model from the pinned MoCha-Stereo Scene Flow release."""

from pathlib import Path

import torch

from baselines.weights import DEFAULT_DIR, WEIGHTS, verify


DEFAULT_MOCHA = DEFAULT_DIR / WEIGHTS["mocha"][0]
MCCV = ("mccv.sw_4x.weight", "mccv.sw_8x.weight", "mccv.sw_16x.weight")


def load_mocha_initialization(model, path=DEFAULT_MOCHA):
    """Validate every retained stereo tensor before changing any model weights."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run python -m baselines.weights --methods mocha")
    digest = WEIGHTS["mocha"][2]
    verify(path, digest)
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    source = {k.removeprefix("module."): v for k, v in state.items()}
    if len(source) != len(state):
        raise ValueError("Repeated MoCha-Stereo tensor names after removing module prefixes")

    # The depth prior has its own checkpoint. GEM, GAM and FIU are local modules.
    fresh = ["gem", "gam", "fiu"]
    if model.r7:
        fresh.extend(["update_block", "context_zqr_convs"])
    skip = tuple(name + "." for name in [*fresh, "depth_prior"])
    targets = model.state_dict()
    mapped = {}
    for name, target in targets.items():
        if name.startswith(skip):
            continue
        value = source.get(name)
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"Missing MoCha-Stereo tensor for {name}")
        if name in MCCV:
            # Initialize a left-only filter by setting the upstream right input
            # equal to the left input. The resulting kernel is W_left + W_right.
            if value.ndim != 4 or value.shape[1] != 2 * target.shape[1]:
                raise ValueError(f"Expected two equal input groups for {name}")
            left, right = value.chunk(2, dim=1)
            value = left + right
        if value.shape != target.shape or value.dtype != target.dtype:
            raise ValueError(f"Incompatible MoCha-Stereo tensor for {name}. "
                             f"Got {tuple(value.shape)} {value.dtype}, expected {tuple(target.shape)} {target.dtype}")
        mapped[name] = value

    frozen = {k: p for k, p in model.named_parameters() if k.startswith("feature.") and not p.requires_grad}
    if not frozen or not frozen.keys() <= mapped.keys():
        raise ValueError("Expected the complete frozen stereo feature extractor")
    if not set(MCCV) <= mapped.keys():
        raise ValueError("Expected all three single-view MCCV kernels")
    # Iterate over targets so discarded EfficientNet stage repeats and the
    # upstream REMP head never enter the local model.
    with torch.no_grad():
        for name, value in mapped.items():
            targets[name].copy_(value)
    return dict(method="MoCha-Stereo Scene Flow", sha256=digest, mapped_tensors=len(mapped),
                frozen_feature_parameters=sum(p.numel() for p in frozen.values()),
                folded_mccv=list(MCCV),
                fresh_modules=[name for name in fresh if getattr(model, name, None) is not None])
