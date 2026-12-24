"""Calibrated three-camera inference for TCAStereo."""

from __future__ import annotations

import argparse
import glob
import json
import logging
from pathlib import Path
import time
from uuid import uuid4
from typing import List, Optional

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from core.TCAStereo import TCAStereo, add_fusion_options
from core.tca.calibration import load_calibration
from baselines.data import read_map, read_rgb
from core.tca.prior_cache import inspect_cache, merge_settings, prior_settings
from core.utils.frame_utils import writePFM
from core.utils.utils import InputPadder
from scripts.run_record import file_hash, record_run


def expand_images(pattern: Optional[str]) -> List[str]:
    if pattern is None:
        return []
    if Path(pattern).is_file():
        return [pattern]
    paths = sorted(p for p in glob.glob(pattern, recursive=True) if Path(p).is_file())
    if not paths:
        raise FileNotFoundError(f"No files matched {pattern}")
    return paths


def collect_samples(args):
    """Resolve a JSONL list or an ordered group of globs before loading the model."""
    rows = []
    args.cache_settings = None
    args.demo_input = False
    if args.manifest:
        if any((args.left, args.right, args.texture, args.mono_depth)):
            raise ValueError("Choose either --manifest or image paths")
        with args.manifest.open(encoding="utf-8-sig") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError(f"Expected an object on line {number} of {args.manifest}")
                row = {key: str(args.manifest.parent / record[key])
                       for key in ("left", "right", "texture", "mono_depth", "calibration", "rt")
                       if record.get(key)}
                row["rt_direction"] = record.get("rt_direction")
                row["mono_view"] = record.get("mono_view")
                args.demo_input |= record.get("demo_only") is True
                rows.append(row)
    else:
        fields = ["left", "right"]
        if args.use_gam:
            fields.append("mono_depth")
            if args.prior_view == "texture":
                fields.append("texture")
        groups = {name: expand_images(getattr(args, name))
                  for name in fields}
        count = len(groups["left"])
        if not count or len(groups["right"]) != count or any(
            paths and len(paths) != count for paths in groups.values()
        ):
            raise ValueError("Use --manifest or equal nonempty groups of --left and --right images and priors")
        rows = [{key: paths[i] for key, paths in groups.items() if paths} for i in range(count)]
    if not rows:
        raise ValueError("No inference samples")
    for index, row in enumerate(rows):
        row["calibration"] = row.get("calibration") or args.calibration
        row["rt"] = row.get("rt") or args.rt
        row["rt_direction"] = args.rt_direction or row.get("rt_direction")
        required = ["left", "right", "calibration"]
        declared_view = row.pop("mono_view", None)
        has_third_image = bool(row.get("texture"))
        if not args.use_gam:
            for key in ("rt", "texture", "mono_depth"):
                row.pop(key, None)
        elif args.prior_view == "left":
            row["texture"] = row.get("left")
            row.pop("rt", None)
        elif not row.get("rt"):
            # load_calibration also accepts embedded extrinsics.
            row.pop("rt", None)
        if args.use_gam and not row.get("mono_depth"):
            required.append("texture")
            if not args.depth_anything_checkpoint:
                raise ValueError(f"Sample {index} needs --depth-anything-checkpoint or cached mono_depth")
        for key in required:
            if not row.get(key):
                raise ValueError(f"Sample {index} is missing {key}")
        for key, path in row.items():
            if key != "rt_direction" and not Path(path).is_file():
                raise FileNotFoundError(f"Sample {index}, {key}: {path}")
        if row.get("mono_depth"):
            settings = inspect_cache(row["mono_depth"], args.prior_view, row.get("texture"),
                                     declared_view, has_third_image)
            args.cache_settings = merge_settings(args.cache_settings, settings)
    return rows


def load_image(path: str, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(read_rgb(path)).permute(2, 0, 1).float().unsqueeze(0).to(device)


def load_mono_depth(path: str, device: torch.device) -> torch.Tensor:
    if Path(path).suffix.lower() == ".npy":
        value = np.asarray(np.load(path, allow_pickle=False), dtype=np.float32)
        if value.ndim > 2:
            value = value.squeeze()
    else:
        value = read_map(Path(path))
    if value.ndim != 2 or not np.isfinite(value).any():
        raise ValueError(f"Expected a single-channel depth map with finite values: {path}")
    return torch.from_numpy(value.copy()).unsqueeze(0).unsqueeze(0).to(device)


def validate_prior(model, checkpoint):
    """Match model and cache identities, including runs initialized before metadata was available."""
    args = model.args
    if not args.use_gam:
        return
    trained = checkpoint.get("args") or {}
    expected = checkpoint.get("prior_settings")
    current = getattr(args, "cache_settings", None)
    if model.depth_prior is not None:
        online = prior_settings(model.depth_prior, file_hash(args.depth_anything_checkpoint))
        current = merge_settings(current, online)
    if expected and current:
        merge_settings(expected, current)
    elif current and trained.get("depth_anything_checkpoint"):
        encoder = trained.get("depth_anything_encoder")
        if encoder and encoder != current["encoder"]:
            raise ValueError(f"Checkpoint uses --depth-anything-encoder {encoder}")
        blocks = trained.get("prior_blocks")
        if not blocks and model.depth_prior is not None:
            blocks = model.depth_prior.default_blocks
        if blocks and list(blocks) != list(current["blocks"]):
            raise ValueError(f"Checkpoint uses --prior-blocks {' '.join(map(str, blocks))}")
    if (args.gam_output == "auto" and not args.use_fiu and trained.get("gam_output") == "initialize"):
        model.gam_output = "initialize"


def load_checkpoint(model: torch.nn.Module, path: str) -> bool:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") == "tca-synthetic-fusion-v1":
        from core.tca.demo_weights import load_fusion
        load_fusion(model, checkpoint)
        return True
    training_args = checkpoint.get("args") or {}
    if isinstance(model, TCAStereo):
        validate_prior(model, checkpoint)
        for field in ("shining", "max_disp", "prior_view", "fixed_alignment"):
            if field in training_args and training_args[field] != getattr(model.args, field):
                logging.warning("Changed %s from training value %s to %s", field,
                                training_args[field], getattr(model.args, field))
    model.training_record = dict(step=checkpoint.get("step"), seed=training_args.get("seed"),
                                 gam_output=training_args.get("gam_output"), gem_weights=training_args.get("gem_weights"),
                                 prior_blocks=training_args.get("prior_blocks"),
                                 architecture=training_args.get("architecture"),
                                 prior_settings=checkpoint.get("prior_settings"),
                                 git=checkpoint.get("git"))
    state = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
    state = {key.removeprefix("module."): value for key, value in state.items()}
    # A frozen prior can be supplied independently or replaced with cached predictions.
    ignore = ("depth_prior.",)
    for name in ("gem", "gam", "fiu"):
        if getattr(model, name, None) is None:
            ignore += (name + ".",)
    state = {key: value for key, value in state.items() if not key.startswith(ignore)}
    missing, extra = model.load_state_dict(state, strict=False)
    missing = [key for key in missing if not key.startswith("depth_prior.")]
    if missing or extra:
        raise ValueError(f"Incompatible TCAStereo checkpoint {path}. "
                         f"Missing {len(missing)} keys {missing[:5]}, unexpected {len(extra)} {extra[:5]}")
    logging.info("Loaded TCAStereo checkpoint %s", path)
    return checkpoint.get("demo_only") is True


def metric_depth(disparity, calibration):
    """Convert unpadded full-resolution signed disparity to left-camera Z in metres."""
    fx = calibration["K_left"][0, 0, 0].item()
    numerator = fx * calibration["baseline"].item()
    effective = calibration["disparity_sign"].item() * (disparity - calibration["disparity_offset"].item())
    valid = np.isfinite(effective) & (effective > 1e-3)
    depth = np.zeros_like(disparity, dtype=np.float32)
    np.divide(numerator, effective, out=depth, where=valid)
    return depth, valid


def save_visualization(path: Path, value: np.ndarray, valid: Optional[np.ndarray] = None) -> None:
    mask = np.isfinite(value)
    if valid is not None:
        mask &= valid
    if not mask.any():
        image = np.zeros(value.shape, dtype=np.uint16)
    else:
        low, high = np.percentile(value[mask], [1.0, 99.0])
        normalized = np.clip((value - low) / max(high - low, 1e-6), 0.0, 1.0)
        image = np.where(mask, normalized * 65535.0, 0).astype(np.uint16)
        image[~mask] = 0
    Image.fromarray(image).save(path)


def run(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use --device cpu or install a CUDA environment.")
    if device.type != "cuda" and args.mixed_precision:
        raise ValueError("--mixed-precision requires CUDA")
    if args.valid_iters < 1:
        raise ValueError("--valid-iters must be positive")
    rows = collect_samples(args)
    if args.rgb_factor != 1 and (args.prior_view != "texture" or not args.use_gam
                                 or any(row.get("mono_depth") for row in rows)):
        raise ValueError("RGB attenuation requires the online texture prior")
    if not 0 <= args.rgb_factor <= 1:
        raise ValueError("Use a brightness factor from 0 to 1")
    if not Path(args.checkpoint).is_file():
        raise FileNotFoundError(f"Missing trained TCAStereo checkpoint: {args.checkpoint}")
    if args.prior_blocks and (not args.use_gam or any(row.get("mono_depth") for row in rows)):
        raise ValueError("--prior-blocks selects an online prior. For cached runs, set it at cache creation.")
    if not args.use_gam or all(row.get("mono_depth") for row in rows):
        args.depth_anything_checkpoint = None
    if args.depth_anything_checkpoint and not Path(args.depth_anything_checkpoint).is_file():
        raise FileNotFoundError(args.depth_anything_checkpoint)
    model = TCAStereo(args)
    demo_weights = load_checkpoint(model, args.checkpoint)
    args.demo_only = demo_weights or args.demo_input
    if args.demo_only:
        logging.warning("Synthetic demo inputs or weights. Use only for pipeline tests.")
        if demo_weights and not getattr(model, "training_record", {}).get("step") and (
                args.shining or args.max_disp != 192):
            raise ValueError("The demo uses nonnegative disparities. Pass --no-shining --max-disp 192")
    model.to(device).eval()
    torch.manual_seed(args.seed)
    run_samples(args, model, rows, device)


@torch.inference_mode()
def run_samples(args, model, rows, device):
    output = Path(args.output_directory)
    output.mkdir(parents=True, exist_ok=True)
    inference_id = uuid4().hex
    record_run(output, args, model, {"checkpoint": args.checkpoint, "prior": args.depth_anything_checkpoint},
               getattr(model, "training_record", None), inference_run_id=inference_id)
    elapsed = []
    for index, row in enumerate(rows):
        left, right = (load_image(row[k], device) for k in ("left", "right"))
        if left.shape != right.shape:
            raise ValueError(f"Left/right dimensions differ at sample {index}")
        h, w = left.shape[-2:]
        calibration = load_calibration(row["calibration"], row.get("rt"), row["rt_direction"],
                                       left_view=not args.use_gam or args.prior_view == "left")
        mono_depth = texture = None
        if args.use_gam and row.get("mono_depth"):
            mono_depth = load_mono_depth(row["mono_depth"], device)
            if args.prior_view == "left" and mono_depth.shape[-2:] != (h, w):
                raise ValueError("Left-view prior must match the stereo grid")
            if args.prior_view == "texture" and row.get("texture"):
                with Image.open(row["texture"]) as image:
                    target = image.size[::-1]
                if target != mono_depth.shape[-2:]:
                    mono_depth = F.interpolate(mono_depth, size=target, mode="bilinear", align_corners=False)
            texture_hw = mono_depth.shape[-2:]
        elif args.use_gam:
            texture = left if args.prior_view == "left" else load_image(row["texture"], device) * args.rgb_factor
            texture_hw = texture.shape[-2:]
        else:
            texture_hw = (h, w)
        padder = InputPadder(left.shape, divis_by=32)
        left, right = padder.pad(left, right)
        if args.prior_view == "left" and args.use_gam and mono_depth is not None:
            mono_depth = F.pad(mono_depth, padder._pad, mode="replicate")
        runtime = calibration.runtime_dict(
            left_image_size=(w, h), texture_image_size=tuple(reversed(texture_hw)),
            left_padding=tuple(padder._pad), device=device,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        if args.prior_view == "left" and args.use_gam and mono_depth is None:
            mono_depth = F.pad(model.depth_prior(texture), padder._pad, mode="replicate")
        result = model(left, right, texture_image=texture, mono_depth=mono_depth,
                       calibration=runtime, iters=args.valid_iters, test_mode=True, return_details=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed.append(time.perf_counter() - start)
        disparity = padder.unpad(result["disparity"])[0, 0].float().cpu().numpy()
        if disparity.shape != (h, w) or not np.isfinite(disparity).all():
            raise RuntimeError(f"Invalid disparity output at sample {index}")
        depth, valid = metric_depth(disparity, runtime)
        stem = Path(row["left"]).stem
        if args.manifest or len(rows) > 1:
            stem = f"{index:06d}_{stem}"
        np.save(output / f"{stem}_disparity.npy", disparity)
        writePFM(str(output / f"{stem}_disparity.pfm"), disparity)
        save_visualization(output / f"{stem}_disparity.png", disparity)
        np.save(output / f"{stem}_depth_m.npy", depth)
        save_visualization(output / f"{stem}_depth.png", depth, valid)
        Image.fromarray(valid.astype(np.uint8) * 255).save(output / f"{stem}_valid.png")
        source = {k: str(Path(v).resolve()) if k != "rt_direction" else v for k, v in row.items()}
        diagnostics = dict(source, inference_run_id=inference_id, inference_seconds=elapsed[-1], valid_depth_fraction=float(valid.mean()),
                           demo_only=args.demo_only, checkpoint=str(args.checkpoint),
                           gam_output=result["gam_output"], gem_weights=model.gem_weights if model.use_gem else None)
        if args.use_gam:
            mask = result["gam_valid_left"].float()
            aligned = result["aligned_depth_left"].float()
            # Normalize bilinear interpolation to avoid diluting valid boundaries with zeros.
            def resize(value):
                return F.interpolate(value, size=left.shape[-2:], mode="bilinear", align_corners=False)

            aligned = resize(aligned * mask) / resize(mask).clamp_min(1e-6)
            valid_full = F.interpolate(mask, size=left.shape[-2:], mode="nearest").bool()
            aligned_full = padder.unpad(aligned.masked_fill(~valid_full, 0))[0, 0].cpu().numpy()
            valid_full = padder.unpad(valid_full)[0, 0].cpu().numpy()
            np.save(output / f"{stem}_aligned_depth.npy", aligned_full)
            save_visualization(output / f"{stem}_aligned_depth.png", aligned_full, valid_full)
            diagnostics.update(gam_alpha=result["gam_alpha"].item(), gam_beta=result["gam_beta"].item(),
                               gam_left_coverage=float(valid_full.mean()))
            points = result["gam_fit_points"].item()
            consensus = result["gam_consensus"].item()
            gate = result.get("fiu_attention")
            diagnostics.update(
                prior_view=args.prior_view, rgb_factor=args.rgb_factor,
                alignment="fixed" if args.fixed_alignment else "ransac",
                gam_fit_valid=bool(result["gam_fit_valid"].item()), gam_fit_points=points,
                gam_consensus=consensus, gam_inlier_fraction=(
                    consensus / points if points and args.fixed_alignment is None else None),
                gam_initialization_changed_pixels=int(torch.count_nonzero(
                    result["recurrent_start_low"] != result["initial_disparity_low"]).item()),
                fiu_gate_bypass=args.bypass_gate,
                fiu_last_gate_mean=gate.float().mean().item() if gate is not None else None,
            )
            if not valid_full.any():
                logging.warning("%s: GAM has zero support. Check RT, disparity sign and calibration.", stem)
        (output / f"{stem}_alignment.json").write_text(
            json.dumps(diagnostics, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        logging.info("%s: %.3fs, valid depth %.1f%%", stem, elapsed[-1], 100 * valid.mean())
        del result
    logging.info("Processed %d samples, mean %.3fs. Outputs in %s", len(rows), np.mean(elapsed), output)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(pretrained_backbone=False)
    parser.add_argument("--manifest", type=Path, help="JSONL list of synchronized frames, no GT required")
    parser.add_argument("--left", help="left IR path or glob")
    parser.add_argument("--right", help="right IR path or glob")
    parser.add_argument("--texture", help="third-camera RGB path or glob")
    parser.add_argument("--mono-depth", help="optional cached Depth Anything NPY/PFM glob")
    parser.add_argument("--calibration", help="intrinsics/baseline JSON or YAML")
    parser.add_argument("--rt", help="external RT JSON/YAML/NPY/TXT")
    parser.add_argument(
        "--rt-direction",
        default=None,
        choices=["left_to_texture", "texture_to_left"],
    )
    parser.add_argument("--checkpoint", required=True, help="trained TCAStereo checkpoint")
    parser.add_argument("--output-directory", default="out/tca")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--valid-iters", type=int, default=32)
    parser.add_argument("--seed", type=int, default=17, help="GAM RANSAC random seed")
    parser.add_argument("--mixed-precision", action="store_true")

    parser.add_argument("--depth-anything-repo", default=str(Path(__file__).resolve().parent / "third_party/Depth-Anything-V2"))
    parser.add_argument("--depth-anything-checkpoint")
    parser.add_argument(
        "--depth-anything-encoder", default="vitl", choices=["vits", "vitb", "vitl", "vitg"]
    )
    parser.add_argument("--depth-anything-input-size", type=int, default=518)
    add_fusion_options(parser)
    parser.add_argument("--architecture", choices=("legacy", "r7"), default="legacy")
    parser.add_argument("--prior-view", choices=("texture", "left"), default="texture")
    parser.add_argument("--fixed-alignment", type=float, nargs=2, metavar=("ALPHA", "BETA"),
                        help="Frozen reciprocal-cue fit in metres for the R7 model")
    parser.add_argument("--bypass-gate", action="store_true", help="Keep the same network and set a_t to one")
    parser.add_argument("--rgb-factor", type=float, default=1.0, help="Uniform online texture attenuation")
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
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(build_parser().parse_args())
