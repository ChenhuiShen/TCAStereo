"""Run the TCAStereo demo or reproduce the small synthetic fusion checkpoint."""

import argparse
import gc
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from core.tca.calibration import load_calibration
from core.tca.demo_weights import DEMO, FORMAT, FULL, ROOT, WEIGHTS, load_base, load_fusion
from infer_tca import TCAStereo, build_parser, run


def scene(seed):
    """Two textured planes and a third camera midway along a 50 mm baseline."""
    rng = np.random.default_rng(seed)
    h, w = 64, 128
    near = int(rng.choice([10, 12, 14, 16]))
    far = int(rng.choice([4, 6, 8]))
    yy, xx = np.indices((h, w))
    surface = (xx - 72) ** 2 + (yy - 32) ** 2 < 24 ** 2
    planes = rng.integers(0, 256, size=(2, h, w + near), dtype=np.uint8)

    def view(fraction):
        u, v = xx + round(fraction * near), xx + round(fraction * far)
        mask = (u - 72) ** 2 + (yy - 32) ** 2 < 24 ** 2
        intensity = np.where(mask, planes[0, yy, u], planes[1, yy, v])
        return intensity, mask

    left, _ = view(0)
    right, _ = view(1)
    texture, texture_mask = view(0.5)
    gt = np.where(surface, near, far).astype(np.float32)
    prior = np.where(texture_mask, near, far).astype(np.float32)
    prior += rng.normal(0, 0.15, prior.shape).astype(np.float32)
    return left, right, texture, prior, gt


def prepare(folder):
    folder.mkdir(parents=True, exist_ok=True)
    left, right, texture, prior, gt = scene(2026)
    for name, value in (("left", left), ("right", right), ("texture", texture)):
        Image.fromarray(value).save(folder / f"{name}.png")
    np.save(folder / "prior.npy", prior)
    np.save(folder / "gt.npy", gt)
    intrinsics = [[120, 0, 63.5], [0, 120, 31.5], [0, 0, 1]]
    calibration = dict(K_left=intrinsics, K_texture=intrinsics, baseline=50, length_unit="mm",
                       left_image_size=[128, 64], texture_image_size=[128, 64])
    rt = dict(R=np.eye(3).tolist(), t=[-25, 0, 0], translation_unit="mm", direction="left_to_texture")
    for name, value in (("calibration", calibration), ("rt", rt)):
        (folder / f"{name}.json").write_text(json.dumps(value, indent=2), encoding="utf-8")
    record = dict(scene_id="synthetic_2026", demo_only=True, mono_view="texture",
                  left="left.png", right="right.png", texture="texture.png", mono_depth="prior.npy",
                  calibration="calibration.json", rt="rt.json", disparity="gt.npy")
    manifest = folder / "demo.jsonl"
    manifest.write_text(json.dumps(record) + "\n", encoding="utf-8")
    return manifest


def fit(model, folder, device, steps, destination):
    """Tiny reproducible optimization for pipeline tests only. Freeze the stereo backbone."""
    load_base(model)
    model.requires_grad_(False).eval()
    model.gem.requires_grad_(True)
    model.fiu.requires_grad_(True)
    with torch.no_grad():
        for block in model.gem.blocks:
            block.residual_gain.fill_(0.002)
        model.fiu.attention[-2].bias.fill_(2.0)
    model.to(device)
    calibration = load_calibration(folder / "calibration.json", folder / "rt.json")
    runtime = calibration.runtime_dict((128, 64), (128, 64), device=device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(parameters, lr=0.0005)
    for step in range(steps):
        left, right, _, prior, gt = scene(100 + step)
        x, y = [torch.from_numpy(v).to(device, torch.float32)[None, None].repeat(1, 3, 1, 1)
                for v in (left, right)]
        mono, truth = [torch.from_numpy(v).to(device)[None, None] for v in (prior, gt)]
        optimizer.zero_grad(set_to_none=True)
        prediction = model(x, y, mono_depth=mono, calibration=runtime, iters=2, test_mode=True)
        loss = F.smooth_l1_loss(prediction[..., 20:], truth[..., 20:])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
        print(f"Demo optimization {step + 1}/{steps} loss={loss.item():.5f}", flush=True)
    delta = dict(demo_only=True, format=FORMAT, base_sha256=WEIGHTS["mocha"][2], steps=steps)
    for name in ("gem", "fiu"):
        delta[name] = {k: v.detach().cpu().half() for k, v in getattr(model, name).state_dict().items()}
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(delta, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--fit-steps", type=int, default=0, help="Regenerate the fusion weights using synthetic data")
    parser.add_argument("--fusion", type=Path, default=DEMO)
    options = parser.parse_args()
    if options.fit_steps < 0:
        parser.error("--fit-steps cannot be negative")
    torch.manual_seed(17)
    folder = ROOT / "out" / "tca_demo"
    manifest = prepare(folder)
    args = build_parser().parse_args([
        "--manifest", str(manifest), "--checkpoint", str(FULL), "--output-directory", str(folder / "results"),
        "--device", options.device, "--no-shining", "--max-disp", "192", "--valid-iters", "4",
    ])
    model = TCAStereo(args)
    if options.fit_steps:
        fit(model, folder, options.device, options.fit_steps, options.fusion)
        model.cpu()
    fusion = torch.load(options.fusion, weights_only=True, map_location="cpu")
    load_fusion(model, fusion)
    FULL.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=model.state_dict(), demo_only=True, synthetic_steps=fusion["steps"]), FULL)
    del model, fusion
    gc.collect()
    print(f"Demo checkpoint: {FULL}", flush=True)
    run(args)
    result = folder / "results" / "000000_left"
    pred = np.load(f"{result}_disparity.npy")
    info = json.loads(Path(f"{result}_alignment.json").read_text(encoding="utf-8"))
    if not info["demo_only"] or not info["gam_left_coverage"] or not info["valid_depth_fraction"]:
        raise RuntimeError("Demo failed to produce valid fusion output")
    print(f"Synthetic demo only. Mean absolute disparity error for x >= 20: "
          f"{np.abs(pred - np.load(folder / 'gt.npy'))[:, 20:].mean():.3f} px. See {folder}")


if __name__ == "__main__":
    main()
