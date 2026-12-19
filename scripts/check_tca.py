"""Exercise real TCAStereo inference with temporary synthetic inputs and untrained stereo weights."""

import argparse
import gc
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
import torch

from infer_tca import TCAStereo, build_parser, run
from core.utils.frame_utils import readPFM


ROOT = Path(__file__).resolve().parents[1]


def check(device, encoder=None, prior=None):
    print("Checking inference plumbing with RANDOM stereo weights. No accuracy is measured.", flush=True)
    torch.manual_seed(17)
    rng = np.random.default_rng(17)
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        left = rng.integers(0, 256, (61, 93), dtype=np.uint8)
        Image.fromarray(left).save(tmp / "left.png")
        Image.fromarray(np.roll(left, -4, axis=1)).save(tmp / "right.png")
        rgb = rng.integers(0, 256, (80, 128, 3), dtype=np.uint8)
        Image.fromarray(rgb).save(tmp / "rgb.png")
        np.save(tmp / "cached.npy", rng.random((80, 128), dtype=np.float32))
        files = dict(left="left.png", right="right.png", mono_depth="cached.npy")
        samples = [files]
        options = []
        if prior:
            samples.append(dict(left="left.png", right="right.png", texture="rgb.png"))
            options = ["--depth-anything-encoder", encoder, "--depth-anything-checkpoint", str(prior),
                       "--depth-anything-input-size", "98"]
        manifest = tmp / "pairs.jsonl"
        manifest.write_text("\n".join(json.dumps(row) for row in samples), encoding="utf-8")
        args = build_parser().parse_args([
            "--manifest", str(manifest), "--device", device, "--no-shining", "--max-disp", "32",
            "--checkpoint", str(tmp / "random.pth"), "--valid-iters", "2",
            "--calibration", str(ROOT / "configs/calibration.example.json"),
            "--rt", str(ROOT / "configs/rt_left_to_texture.example.json"),
            "--output-directory", str(tmp / "result"), *options,
        ])
        # Save only the stereo model. The online test loads a separate official prior.
        init_args = argparse.Namespace(**vars(args))
        init_args.depth_anything_checkpoint = None
        model = TCAStereo(init_args)
        torch.save({"model": model.state_dict()}, args.checkpoint)
        del model
        gc.collect()
        run(args)
        for i, sample in enumerate(samples):
            stem = tmp / "result" / f"{i:06d}_left"
            disp = np.load(f"{stem}_disparity.npy")
            depth = np.load(f"{stem}_depth_m.npy")
            aligned = np.load(f"{stem}_aligned_depth.npy")
            with Image.open(f"{stem}_valid.png") as image:
                valid = np.array(image) > 0
            info = json.loads(Path(f"{stem}_alignment.json").read_text(encoding="utf-8"))
            for array in (disp, depth, aligned, valid):
                if array.shape != left.shape or not np.isfinite(array).all():
                    raise RuntimeError("Invalid shape or nonfinite output")
            if not valid.any() or not (aligned > 0).any() or not info["gam_left_coverage"] > 0:
                raise RuntimeError("Missing valid stereo or GAM output")
            np.testing.assert_array_equal(disp, readPFM(f"{stem}_disparity.pfm"))
            np.testing.assert_allclose(depth[valid] * disp[valid], 612.4 * 93 / 640 * 0.05, rtol=1e-5)
            mode = "cached" if "mono_depth" in sample else encoder
            print(f"PASS {device} {mode}: {disp.shape}, GAM coverage {info['gam_left_coverage']:.1%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--encoder", choices=["vits", "vitb", "vitl"])
    parser.add_argument("--prior", type=Path)
    options = parser.parse_args()
    if bool(options.prior) != bool(options.encoder):
        parser.error("Use --encoder and --prior together")
    check(options.device, options.encoder, options.prior)
