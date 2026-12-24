"""Count unique ViT parameters used by the public Depth Anything V2 prior."""

import argparse
import csv
from pathlib import Path
import sys

import torch
from torch.overrides import TorchFunctionMode

from core.tca.depth_anything import MODEL_CONFIGS, select_prior_blocks


def active_prior(prior, used):
    """Break down observed weights by parameter identity, independent of gradients."""
    vit = prior.pretrained
    taps = prior.intermediate_layer_idx[prior.encoder]
    sizes = {id(p): p.numel() for p in prior.parameters()}

    def ids(module):
        return {id(p) for p in module.parameters()}

    def size(group):
        return sum(sizes[key] for key in group)

    encoder = ids(vit)
    head = ids(prior.depth_head)
    if encoder & head or encoder | head != set(sizes):
        raise ValueError("Expected disjoint ViT and DPT parameter sets")
    active = encoder & used
    blocks = [ids(block) & used for block in vit.blocks]
    executed = [i for i, weights in enumerate(blocks) if weights]
    if any(i not in executed for i in taps):
        raise ValueError("A requested output block did not execute")
    tapped = set().union(*(blocks[i] for i in taps))
    all_blocks = set().union(*blocks)
    return dict(
        encoder=prior.encoder, taps=" ".join(map(str, taps)),
        executed_blocks=" ".join(map(str, executed)),
        tapped_blocks_active=size(tapped),
        preceding_blocks_active=size(all_blocks - tapped),
        other_vit_active=size(active - all_blocks),
        vit_active=size(active), vit_registered=size(encoder),
        dpt_active=size(head & used), prior_active=size(set(sizes) & used),
        prior_registered=size(set(sizes)),
    )


class CpuSchedule(TorchFunctionMode):
    """DINOv2 reads Python scalars from its tiny drop path schedule at construction."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.linspace:
            kwargs = dict(kwargs, device="cpu")
        return func(*args, **kwargs)


def trace_vit(encoder, prior_blocks=None):
    """Trace shapes on meta tensors. No checkpoint, images or depth predictions needed."""
    from scripts.profile_tca import ParameterUse

    root = str(Path(__file__).resolve().parents[1] / "third_party" / "Depth-Anything-V2")
    if root not in sys.path:
        sys.path.insert(0, root)
    from depth_anything_v2.dpt import DepthAnythingV2

    with torch.device("meta"), CpuSchedule():
        prior = DepthAnythingV2(**MODEL_CONFIGS[encoder]).requires_grad_(False).eval()
    if prior_blocks is not None:
        select_prior_blocks(prior, encoder, prior_blocks)
    usage = ParameterUse(prior)
    with torch.no_grad(), usage:
        prior(torch.empty(1, 3, 112, 224, device="meta"))
    return active_prior(prior, usage.used)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", choices=("all", "vits", "vitb", "vitl"), default="all")
    parser.add_argument("--prior-blocks", type=int, nargs=4, help="Four increasing zero-based ViT output blocks")
    parser.add_argument("--output", type=Path, help="New CSV path. Defaults to standard output.")
    options = parser.parse_args()
    encoders = ("vits", "vitb", "vitl") if options.encoder == "all" else (options.encoder,)
    rows = [trace_vit(name, options.prior_blocks) for name in encoders]

    def write(stream):
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    if options.output:
        options.output.parent.mkdir(parents=True, exist_ok=True)
        with options.output.open("x", encoding="utf-8", newline="") as stream:
            write(stream)
    else:
        write(sys.stdout)


if __name__ == "__main__":
    main()
