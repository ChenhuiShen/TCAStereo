"""Training entry point for the complete TCAStereo tri-camera model."""

from __future__ import annotations

import argparse
import logging
import json
from pathlib import Path
import random
from typing import Dict, Iterable, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from scripts.run_record import file_hash, git_revision, record_run
from core.TCAStereo import TCAStereo, add_fusion_options
from core.tca.prior_cache import prior_settings
from core.tri_camera_dataset import TriCameraDataset


def sequence_loss(
    disparity_predictions: Iterable[torch.Tensor],
    initial_prediction: torch.Tensor,
    ground_truth: torch.Tensor,
    valid: torch.Tensor,
    gamma: float = 0.9,
    max_disparity: float = 256.0,
    loss_protocol: str = "r7",
) -> Tuple[torch.Tensor, Dict[str, float]]:
    predictions = list(disparity_predictions)
    if not predictions:
        raise ValueError("at least one iterative prediction is required")
    valid = valid.unsqueeze(1) if valid.ndim == 3 else valid
    valid = valid.bool() & torch.isfinite(ground_truth)
    if loss_protocol == "legacy":
        valid &= ground_truth.abs() < max_disparity
    elif loss_protocol != "r7":
        raise ValueError("Unknown loss protocol")
    if not valid.any():
        raise ValueError("the batch contains no valid disparity pixels")

    # Eq. 10 supervises the final iterate with both smooth L1 and the last sequence term.
    primary = predictions[-1] if loss_protocol == "r7" else initial_prediction
    loss = F.smooth_l1_loss(primary[valid], ground_truth[valid])
    adjusted_gamma = gamma if loss_protocol == "r7" else gamma ** (15.0 / max(len(predictions) - 1, 1))
    for index, prediction in enumerate(predictions):
        weight = adjusted_gamma ** (len(predictions) - index - 1)
        loss = loss + weight * (prediction - ground_truth).abs()[valid].mean()

    error = (predictions[-1] - ground_truth).abs()[valid]
    metrics = {
        "epe": float(error.mean().detach()),
        "bad1": float((error > 1.0).float().mean().detach()),
        "bad3": float((error > 3.0).float().mean().detach()),
    }
    return loss, metrics


def load_checkpoint(model: torch.nn.Module, path: str) -> None:
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    if checkpoint.get("format") == "tca-synthetic-fusion-v1":
        raise ValueError("Use a full initialization checkpoint, not the small demo weights")
    checkpoint = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
    checkpoint = {
        key.removeprefix("module."): value for key, value in checkpoint.items()
        if not key.removeprefix("module.").startswith("depth_prior.")
    }
    # A legacy stereo initialization can supply shared layers to a new R7 run.
    if getattr(model, "r7", False) and any(k.startswith("update_block.lstm") for k in checkpoint):
        checkpoint = {k: v for k, v in checkpoint.items()
                      if not k.startswith(("update_block.", "context_zqr_convs.", "fiu."))}
        logging.info("Initializing R7 ConvGRU, context gates and disparity FIU from scratch")
    missing, unexpected = model.load_state_dict(checkpoint, strict=False)
    if any(k.startswith("feature.block") for k in missing):
        raise ValueError("The initialization checkpoint is missing frozen feature extractor weights")
    logging.info("checkpoint loaded: %d missing, %d unexpected keys", len(missing), len(unexpected))


def train(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    if args.mixed_precision and device.type != "cuda":
        raise ValueError("--mixed-precision requires CUDA")
    if min(args.num_steps, args.batch_size, args.train_iters, args.save_frequency, args.log_frequency) < 1:
        raise ValueError("Training steps, batch size, iterations and intervals must be positive")
    if any(d < 32 or d % 32 for d in args.image_size):
        raise ValueError("--image-size dimensions must be positive multiples of 32")
    if args.loss_protocol is None:
        args.loss_protocol = args.architecture
    dataset = TriCameraDataset(
        args.manifest,
        calibration_path=args.calibration,
        rt_path=args.rt,
        rt_direction=args.rt_direction,
        crop_size=args.image_size,
        texture_size=args.texture_size if args.use_gam else None,
        random_crop=True,
        include_zero=args.include_zero,
        gt_convention=args.gt_convention,
        gt_scale=args.gt_scale,
        prior_view=args.prior_view,
        use_gam=args.use_gam,
        training=True,
    )
    args.demo_only = any(sample.get("demo_only") is True for sample in dataset.samples)
    args.cache_settings = dataset.cache_settings
    cached = [bool(sample.get("mono_depth")) for sample in dataset.samples]
    if args.use_gam and any(cached) and not all(cached):
        raise ValueError("Use one prior source per training run, either cached or online")
    if args.prior_blocks and (not args.use_gam or any(cached)):
        raise ValueError("--prior-blocks selects an online prior. For cached runs, set it at cache creation.")
    if not args.use_gam or all(cached):
        args.depth_anything_checkpoint = None
    if args.use_gam and args.depth_anything_checkpoint is None and not all(cached):
        raise ValueError(
            "provide --depth-anything-checkpoint or mono_depth for every manifest sample"
        )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        drop_last=len(dataset) >= args.batch_size,
    )

    # Restored full checkpoints include the frozen EfficientNet feature extractor.
    args.pretrained_backbone = not (args.restore_checkpoint or args.init_mocha)
    if args.pretrained_backbone and not Path("pretrain/tf_efficientnetv2_l-d664b728.pth").is_file():
        raise FileNotFoundError(
            "Supply --restore-checkpoint, --init-mocha checkpoints/baselines/mocha-stereo.pth "
            "or a local pretrain/tf_efficientnetv2_l-d664b728.pth backbone"
        )
    model = TCAStereo(args).to(device)
    if args.restore_checkpoint:
        load_checkpoint(model, args.restore_checkpoint)
    elif args.init_mocha:
        from scripts.initialize_stereo import load_mocha_initialization
        args.stereo_initialization = load_mocha_initialization(model, Path(args.init_mocha))
    model.train()
    model.freeze_bn()
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.lr,
        betas=(0.9, 0.999),
        weight_decay=args.weight_decay,
        eps=1e-8,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: max(0.0, 1.0 - step / float(args.num_steps)) ** 0.9,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=args.mixed_precision)
    output_directory = Path(args.output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    revision = git_revision()
    records = record_run(output_directory, args, model, {
        "initialization": args.restore_checkpoint or args.init_mocha, "prior": args.depth_anything_checkpoint})
    prior_spec = (prior_settings(model.depth_prior, records["sha256"]["prior"])
                  if model.depth_prior is not None else args.cache_settings)

    step = 0
    while step < args.num_steps:
        for batch in loader:
            if step >= args.num_steps:
                break
            left = batch["left"].to(device, non_blocking=True)
            right = batch["right"].to(device, non_blocking=True)
            texture = batch["texture"].to(device, non_blocking=True)
            disparity = batch["disparity"].to(device, non_blocking=True)
            valid = batch["valid"].to(device, non_blocking=True)
            calibration = {
                key: value.to(device, non_blocking=True)
                for key, value in batch["calibration"].items()
            }
            mono_depth = batch.get("mono_depth")
            if mono_depth is not None:
                mono_depth = mono_depth.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=args.mixed_precision):
                initial, predictions = model(
                    left,
                    right,
                    texture_image=texture,
                    mono_depth=mono_depth,
                    calibration=calibration,
                    iters=args.train_iters,
                    test_mode=False,
                )
                loss, metrics = sequence_loss(
                    predictions,
                    initial,
                    disparity,
                    valid,
                    gamma=args.loss_gamma,
                    max_disparity=args.max_disp,
                    loss_protocol=args.loss_protocol,
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_gradient)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step += 1

            if step == 1 or step % args.log_frequency == 0:
                logging.info(
                    "step=%d loss=%.5f epe=%.4f bad1=%.4f lr=%.3e",
                    step,
                    float(loss.detach()),
                    metrics["epe"],
                    metrics["bad1"],
                    scheduler.get_last_lr()[0],
                )
            if step % args.save_frequency == 0 or step == args.num_steps:
                destination = output_directory / f"tca_step_{step:07d}.pth"
                # The frozen prior is supplied separately and identified by its checksum.
                state = {k: v for k, v in model.state_dict().items() if not k.startswith("depth_prior.")}
                torch.save(
                    {"model": state, "step": step, "args": vars(args), "git": revision,
                     "prior_settings": prior_spec, "demo_only": args.demo_only},
                    destination,
                )
                record = dict(step=step, seed=args.seed, checkpoint=destination.name,
                              sha256=file_hash(destination), final=step == args.num_steps)
                with (output_directory / "checkpoints.jsonl").open("a", encoding="utf-8") as stream:
                    print(json.dumps(record), file=stream)
                logging.info("saved %s", destination)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="tri-camera JSONL manifest")
    parser.add_argument("--calibration", help="global intrinsics JSON/YAML (optional per sample)")
    parser.add_argument("--rt", help="external left-to-texture RT (optional per sample)")
    parser.add_argument(
        "--rt-direction",
        default=None,
        choices=["left_to_texture", "texture_to_left"],
    )
    parser.add_argument("--depth-anything-repo", default="third_party/Depth-Anything-V2")
    parser.add_argument("--depth-anything-checkpoint")
    parser.add_argument(
        "--depth-anything-encoder", default="vitl", choices=["vits", "vitb", "vitl", "vitg"]
    )
    parser.add_argument("--depth-anything-input-size", type=int, default=518)
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--restore-checkpoint")
    initialization.add_argument("--init-mocha", help="Initialize shared stereo layers from verified Scene Flow weights")
    parser.add_argument("--output-directory", default="checkpoints/tca")
    parser.add_argument("--device", default="cuda")

    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument("--num-steps", type=int, default=400000)
    parser.add_argument("--train-iters", type=int, default=22)
    parser.add_argument("--image-size", nargs=2, type=int, default=[256, 512])
    parser.add_argument("--texture-size", nargs=2, type=int)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gt-convention", choices=("left-right", "right-left"), default="left-right")
    parser.add_argument("--gt-scale", type=float, default=1.0)
    parser.add_argument("--include-zero", action="store_true")
    parser.add_argument("--loss-protocol", choices=("r7", "legacy"), help="Defaults to the architecture")
    parser.add_argument("--loss-gamma", type=float, default=0.9)
    parser.add_argument("--clip-gradient", type=float, default=1.0)
    parser.add_argument("--mixed-precision", action="store_true")
    parser.add_argument("--log-frequency", type=int, default=100)
    parser.add_argument("--save-frequency", type=int, default=2000)

    add_fusion_options(parser)
    parser.add_argument("--architecture", choices=("legacy", "r7"), default="legacy")
    parser.add_argument("--prior-view", choices=("texture", "left"), default="texture")
    parser.add_argument("--fixed-alignment", type=float, nargs=2, metavar=("ALPHA", "BETA"),
                        help="Frozen reciprocal-cue fit in metres for the R7 model")
    parser.add_argument("--use-gem", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-gam", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-fiu", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gam-ransac-iterations", type=int, default=128)
    parser.add_argument("--gam-ransac-threshold", type=float, default=0.05)
    parser.add_argument("--gam-min-points", type=int, default=32)
    parser.add_argument("--fiu-hidden-dim", type=int, default=32)

    parser.add_argument("--shining", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--hidden-dims", nargs=3, type=int, default=[128, 128, 128])
    parser.add_argument("--corr-levels", type=int, default=2)
    parser.add_argument("--corr-radius", type=int, default=4)
    parser.add_argument("--n-downsample", type=int, default=2)
    parser.add_argument("--slow-fast-gru", action="store_true")
    parser.add_argument("--n-gru-layers", type=int, default=3)
    parser.add_argument("--max-disp", type=int, default=256)
    return parser


if __name__ == "__main__":
    arguments = build_parser().parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    random.seed(arguments.seed)
    np.random.seed(arguments.seed)
    torch.manual_seed(arguments.seed)
    train(arguments)
