"""Profile one online-prior R7 CPU forward pass on deterministic synthetic inputs."""

import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves
from torch.utils.flop_counter import FlopCounterMode

from scripts.run_record import file_hash


class ParameterUse(TorchDispatchMode):
    """Observe registered tensors passed to ATen, including direct functional calls."""

    def __init__(self, model):
        super().__init__()
        self.registered = {id(p) for p in model.parameters()}
        self.used = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.used.update(self.registered.intersection(map(id, tree_leaves((args, kwargs)))))
        return func(*args, **(kwargs or {}))


def count_parameters(module, used=None):
    """Shared Parameter objects count once, even if multiple layers reference them."""
    parameters = [p for p in module.parameters() if used is None or id(p) in used]
    total = sum(p.numel() for p in parameters)
    trainable = sum(p.numel() for p in parameters if p.requires_grad)
    return dict(total=total, trainable=trainable, frozen=total - trainable)


@torch.no_grad()
def profile_forward(model, *inputs, **kwargs):
    """Execute a single evaluation pass. Keep hierarchical FLOPs separate from the total."""
    if model.training:
        raise ValueError("Profiling expects model.eval()")
    usage = ParameterUse(model)
    calls, shapes = Counter(), {}
    observed = dict(model.named_children())
    for name, child in model.named_modules():
        is_dpt = name.startswith("depth_prior.model.depth_head.")
        is_stage = (".resize_layers." in name or name.endswith("_rn")
                    or name.rsplit(".", 1)[-1].startswith("refinenet"))
        if name in ("fiu.encoder", "depth_prior.model.pretrained.blocks") or (is_dpt and is_stage):
            observed[name] = child

    def trace(name):
        def hook(module, args, output):
            calls[name] += 1
            if isinstance(output, torch.Tensor):
                shapes[name] = list(output.shape)
        return hook

    with ExitStack() as stack:
        for name, module in observed.items():
            stack.callback(module.register_forward_hook(trace(name)).remove)
        with usage, FlopCounterMode(display=False) as counter:
            output = model(*inputs, **kwargs)

    costs = counter.get_flop_counts()
    operators = {str(key): int(value) for key, value in costs.get("Global", {}).items()}
    prefix = type(model).__name__ + "."
    modules = {}
    for name, module in observed.items():
        # ModuleList stores the context convolutions, but only its children receive calls.
        keys = [prefix + name]
        if isinstance(module, torch.nn.ModuleList):
            keys = [prefix + name + "." + key for key, _ in module.named_children()]
        flops = sum(sum(costs.get(key, {}).values()) for key in keys)
        modules[name] = dict(registered=count_parameters(module), used=count_parameters(module, usage.used),
                             supported_flops=flops)
        if calls[name]:
            modules[name]["calls"] = calls[name]
    metrics = dict(registered=count_parameters(model), used=count_parameters(model, usage.used),
                   supported_flops=sum(operators.values()), flops_by_operator=operators,
                   modules=modules, tensor_shapes=shapes)
    # A cached mono_depth bypasses the prior even when its weights are loaded.
    # Keep the registered inventory but only trace taps for an actual prior call.
    if calls["depth_prior"]:
        from scripts.profile_vit import active_prior
        metrics["active_prior"] = active_prior(model.depth_prior.model, usage.used)
    return output, metrics


def profile(options):
    from core.tca.calibration import load_calibration
    from infer_tca import TCAStereo, build_parser, load_checkpoint

    size = (options.width, options.height)
    root = Path(__file__).resolve().parents[1] / "configs" / "capture"
    calibration = load_calibration(root / "calibration.json", root / "rt_left_to_texture.json")
    cli = [
        "--architecture", "r7", "--device", "cpu", "--checkpoint", str(options.checkpoint or "initialization"),
        "--max-disp", str(options.max_disp), "--shining", "--valid-iters", str(options.iters),
        "--depth-anything-input-size", str(options.prior_size),
        "--depth-anything-encoder", options.encoder, "--depth-anything-checkpoint", str(options.prior),
        "--gem-weights", options.gem_weights,
    ]
    if options.stereo_repeats:
        cli.extend(["--stereo-repeats", *map(str, options.stereo_repeats)])
    if options.prior_blocks:
        cli.extend(["--prior-blocks", *map(str, options.prior_blocks)])
    config = build_parser().parse_args(cli)
    torch.manual_seed(options.seed)
    model = TCAStereo(config).eval()
    weights = {"prior_sha256": file_hash(options.prior), "stereo": "seeded initialization"}
    if options.checkpoint:
        if load_checkpoint(model, str(options.checkpoint)):
            raise ValueError("Use a compatible R7 checkpoint")
        weights.update(stereo="checkpoint", checkpoint_sha256=file_hash(options.checkpoint))

    generator = torch.Generator().manual_seed(options.seed)

    def image():
        return torch.randint(256, (1, 3, options.height, options.width), generator=generator).float()

    output, metrics = profile_forward(
        model, image(), image(), texture_image=image(), calibration=calibration.runtime_dict(size, size),
        iters=options.iters, test_mode=True, return_details=True,
    )
    if not torch.isfinite(output["disparity"]).all():
        raise ValueError("The profile produced non-finite disparities")
    if metrics["modules"]["fiu.encoder"]["calls"] != 2 * options.iters:
        raise ValueError("Expected two shared encoder calls per iteration")
    prior = model.depth_prior.model
    blocks = prior.intermediate_layer_idx[options.encoder]
    if options.prior_blocks and list(blocks) != options.prior_blocks:
        raise ValueError("The prior block selection does not match the requested profile")
    return dict(configuration=dict(architecture="r7", gem_weights=model.gem_weights, device="cpu",
                                   stereo_repeats=model.feature.stage_repeats,
                                   gam_output=model.gam_output, prior_view=model.prior_view,
                                   torch=str(torch.__version__), seed=options.seed, signed_max_disp=options.max_disp,
                                   synthetic_input_wh=list(size), batch_size=1, iterations=options.iters,
                                   calibration="configs/capture", encoder=options.encoder,
                                   prior_input_size=options.prior_size,
                                   prior_blocks=blocks, retained_block_count=len(prior.pretrained.blocks)),
                weights=weights, **metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", choices=("vits", "vitb", "vitl"), default="vits")
    parser.add_argument("--stereo-repeats", type=int, nargs=6, metavar="N")
    parser.add_argument("--prior-blocks", type=int, nargs=4, help="Four increasing DINOv2 block indices")
    parser.add_argument("--prior", type=Path, required=True, help="Frozen Depth Anything V2 checkpoint")
    parser.add_argument("--checkpoint", type=Path, help="Optional compatible R7 checkpoint")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gem-weights", choices=("complex", "real"), default="complex")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--max-disp", type=int, default=32)
    parser.add_argument("--prior-size", type=int, default=112)
    parser.add_argument("--iters", type=int, default=2)
    options = parser.parse_args()
    if options.output.exists():
        parser.error(f"Select a new output path. {options.output} already exists")
    if any(n < 64 or n % 32 for n in (options.width, options.height)):
        parser.error("Width and height must be multiples of 32 and at least 64")
    if options.iters < 1 or options.prior_size < 1 or options.max_disp < 16 or options.max_disp % 16:
        parser.error("Use positive iters, positive prior size and max disparity divisible by 16")
    torch.set_num_threads(1)
    result = profile(options)
    options.output.parent.mkdir(parents=True, exist_ok=True)
    with options.output.open("x", encoding="utf-8") as stream:
        print(json.dumps(result, indent=2, allow_nan=False), file=stream)
    for name in ("registered", "used", "supported_flops"):
        print(name, result[name])


if __name__ == "__main__":
    main()
