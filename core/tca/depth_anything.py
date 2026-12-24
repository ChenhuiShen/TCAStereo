"""Frozen Depth Anything V2 adapter for online monocular priors."""

from __future__ import annotations

import importlib
from pathlib import Path
import sys
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


MODEL_CONFIGS = {
    "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
    "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {
        "encoder": "vitl",
        "features": 256,
        "out_channels": [256, 512, 1024, 1024],
    },
    "vitg": {
        "encoder": "vitg",
        "features": 384,
        "out_channels": [1536, 1536, 1536, 1536],
    },
}


def select_prior_blocks(model: nn.Module, encoder: str, indices: Sequence[int]) -> None:
    """Keep a ViT prefix and feed four explicit block outputs into the frozen DPT head.

    Load the original weights strictly before truncating. Each selected token map
    depends on every preceding transformer block in the prefix.
    """
    backbone = model.pretrained
    if getattr(backbone, "chunked_blocks", False):
        raise ValueError("Prior block selection requires the unchunked Depth Anything V2 backbone")
    selected = list(indices)
    if (len(selected) != 4 or any(type(i) is not int for i in selected)
            or selected != sorted(set(selected)) or selected[0] < 0
            or selected[-1] >= len(backbone.blocks)):
        raise ValueError(f"Use four increasing --prior-blocks in [0, {len(backbone.blocks) - 1}]")
    backbone.blocks = backbone.blocks[:selected[-1] + 1]
    backbone.n_blocks = len(backbone.blocks)
    model.intermediate_layer_idx[encoder] = selected


class DepthAnythingV2Prior(nn.Module):
    """Run the official Depth Anything V2 model on a batched RGB tensor.

    The checkpoint is frozen by design, as described in the TCAStereo paper.
    A model object may be injected for tests; production normally supplies the
    official repository and checkpoint paths.
    """

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        encoder: str = "vitl",
        repository_path: Optional[str] = None,
        input_size: int = 518,
        model: Optional[nn.Module] = None,
        prior_blocks: Optional[Sequence[int]] = None,
    ) -> None:
        super().__init__()
        if encoder not in MODEL_CONFIGS:
            raise ValueError(f"encoder must be one of {sorted(MODEL_CONFIGS)}, got {encoder}")
        self.encoder = encoder
        self.input_size = int(input_size)
        if self.input_size <= 0:
            raise ValueError("input_size must be positive")

        if model is None:
            if checkpoint_path is None:
                raise ValueError("checkpoint_path is required for Depth Anything V2")
            if repository_path is not None:
                repository = Path(repository_path).expanduser().resolve()
                if not (repository / "depth_anything_v2" / "dpt.py").is_file():
                    raise FileNotFoundError(
                        f"official Depth Anything V2 source was not found under {repository}"
                    )
                repository_string = str(repository)
                if repository_string not in sys.path:
                    sys.path.insert(0, repository_string)
            try:
                module = importlib.import_module("depth_anything_v2.dpt")
                model_class = getattr(module, "DepthAnythingV2")
            except (ImportError, AttributeError) as exc:
                raise ImportError(
                    "Depth Anything V2 is unavailable. Clone the official repository "
                    "and pass --depth-anything-repo, or install its Python package."
                ) from exc
            model = model_class(**MODEL_CONFIGS[encoder])
            checkpoint = Path(checkpoint_path).expanduser().resolve()
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            try:
                state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            except TypeError:
                state = torch.load(checkpoint, map_location="cpu")
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            model.load_state_dict(state, strict=True)

        self.default_blocks = tuple(getattr(model, "intermediate_layer_idx", {}).get(encoder, ()))
        if prior_blocks is not None:
            select_prior_blocks(model, encoder, prior_blocks)
        self.model = model
        for parameter in self.model.parameters():
            parameter.requires_grad = False
        self.model.eval()
        self.register_buffer(
            "image_mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "image_std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
            persistent=False,
        )

    def train(self, mode: bool = True) -> "DepthAnythingV2Prior":
        super().train(mode)
        self.model.eval()
        return self

    def _resize_shape(self, height: int, width: int) -> tuple[int, int]:
        # Mirrors the official lower-bound resize: the shorter side reaches the
        # configured input size, while both dimensions remain DINOv2/14 aligned.
        scale = max(self.input_size / float(height), self.input_size / float(width))
        lower_bound = (self.input_size + 13) // 14 * 14
        new_height = max(lower_bound, int(round(height * scale / 14.0)) * 14)
        new_width = max(lower_bound, int(round(width * scale / 14.0)) * 14)
        return new_height, new_width

    def forward(self, texture_image: torch.Tensor, *, pixel_scale: float = 255.0) -> torch.Tensor:
        """Use 0–255 RGB throughout TCAStereo. Pass pixel_scale=1 for normalized tensors."""
        if texture_image.ndim != 4 or texture_image.shape[1] != 3:
            raise ValueError("texture_image must be [B, 3, H, W]")
        original_height, original_width = texture_image.shape[-2:]
        if pixel_scale not in (1.0, 255.0):
            raise ValueError("Use pixel_scale=1 or 255")
        image = texture_image.float() / pixel_scale
        target_shape = self._resize_shape(original_height, original_width)
        image = F.interpolate(image, size=target_shape, mode="bicubic", align_corners=False)
        image = (image - self.image_mean) / self.image_std
        with torch.no_grad():
            depth = self.model(image)
            if isinstance(depth, (tuple, list)):
                depth = depth[0]
            if isinstance(depth, dict):
                depth = depth.get("predicted_depth", depth.get("depth"))
            if depth is None:
                raise RuntimeError("Depth Anything V2 returned no depth tensor")
            if depth.ndim == 3:
                depth = depth.unsqueeze(1)
            if depth.ndim != 4 or depth.shape[1] != 1:
                raise RuntimeError(f"unexpected Depth Anything output shape: {tuple(depth.shape)}")
            depth = F.interpolate(
                depth.float(),
                size=(original_height, original_width),
                mode="bicubic",
                align_corners=False,
            )
        return depth
