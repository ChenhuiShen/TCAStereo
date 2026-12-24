"""Precompute frozen Depth Anything V2 relative-depth priors as NPY files."""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch

from baselines.data import read_rgb
from core.tca.depth_anything import DepthAnythingV2Prior
from core.tca.prior_cache import cache_metadata_path, prior_settings
from scripts.run_record import file_hash


def load_rgb(path: str, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(read_rgb(path)).permute(2, 0, 1).float().unsqueeze(0).to(device)


def cache_destinations(images, output):
    """Keep the existing flat naming convention and reject overwrites before prediction."""
    targets = [output / f"{Path(image).stem}_depth_anything_v2.npy" for image in images]
    if len(set(targets)) != len(targets):
        raise ValueError("Duplicate image stems in cache. Use a separate output directory per scene.")
    for target in targets:
        if target.exists() or cache_metadata_path(target).exists():
            raise FileExistsError(f"Cache exists: {target}. Choose a fresh output directory.")
    return targets


def main(args: argparse.Namespace) -> None:
    images = sorted(glob.glob(args.images, recursive=True))
    if not images and Path(args.images).is_file():
        images = [args.images]
    if not images:
        raise ValueError("the image pattern matched no files")
    output = Path(args.output_directory)
    targets = cache_destinations(images, output)
    device = torch.device(args.device)
    model = DepthAnythingV2Prior(
        checkpoint_path=args.checkpoint,
        encoder=args.encoder,
        repository_path=args.repository,
        input_size=args.input_size,
        prior_blocks=args.prior_blocks,
    ).to(device).eval()
    settings = prior_settings(model, file_hash(args.checkpoint))
    output.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for path, destination in zip(images, targets):
            depth = model(load_rgb(path, device))[0, 0].float().cpu().numpy()
            with destination.open("xb") as stream:
                np.save(stream, depth, allow_pickle=False)
            metadata = dict(format="tca-depth-v1", view=args.prior_view, prior=settings,
                            source_sha256=file_hash(path), cache_sha256=file_hash(destination))
            with cache_metadata_path(destination).open("x", encoding="utf-8") as stream:
                print(json.dumps(metadata, indent=2), file=stream)
            print(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True, help="RGB image path or glob")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--repository", default="third_party/Depth-Anything-V2")
    parser.add_argument("--encoder", default="vitl", choices=["vits", "vitb", "vitl", "vitg"])
    parser.add_argument("--prior-view", choices=("texture", "left"), default="texture")
    parser.add_argument("--prior-blocks", type=int, nargs=4, metavar=("B1", "B2", "B3", "B4"))
    parser.add_argument("--input-size", type=int, default=518)
    parser.add_argument("--output-directory", default="cache/depth_anything_v2")
    parser.add_argument("--device", default="cuda")
    main(parser.parse_args())
