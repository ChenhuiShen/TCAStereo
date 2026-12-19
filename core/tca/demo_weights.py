"""Build the demo model from a verified Scene Flow base and a small synthetic checkpoint."""

from pathlib import Path

import torch

from baselines.weights import DEFAULT_DIR, WEIGHTS, verify


ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / "weights" / "tca_synthetic_demo.pth"
FULL = ROOT / "checkpoints" / "tca" / "tca_synthetic_demo_full.pth"
FORMAT = "tca-synthetic-fusion-v1"


def load_base(model):
    """Map compatible parameters onto the local single-view MCCV backbone."""
    name, _, digest = WEIGHTS["mocha"]
    path = DEFAULT_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run python -m baselines.weights --methods mocha")
    verify(path, digest)
    raw = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    params = {k.removeprefix("module."): v for k, v in raw.items()}
    with torch.no_grad():
        for key, target in model.state_dict().items():
            if key.startswith(("gem.", "fiu.", "depth_prior.")):
                continue
            source = params[key]
            if key.startswith("mccv.sw_") and key.endswith(".weight"):
                # Upstream stacks left and right features. Approximate the right
                # channels by the left when initializing our single-view filter.
                left, right = source.chunk(2, dim=1)
                source = left + right
            if target.shape != source.shape:
                raise ValueError(f"Unexpected shape for {key} in MoCha-Stereo")
            target.copy_(source)


def load_fusion(model, checkpoint):
    if checkpoint["format"] != FORMAT or checkpoint["base_sha256"] != WEIGHTS["mocha"][2]:
        raise ValueError("Unexpected synthetic checkpoint format or stereo base")
    load_base(model)
    for name in ("gem", "fiu"):
        module = getattr(model, name)
        if module is not None:
            module.load_state_dict(checkpoint[name], strict=True)
