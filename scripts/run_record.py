"""Small, local run record for mapping predictions to configuration and weights."""

from hashlib import sha256
import csv
import json
from pathlib import Path
import subprocess


def file_hash(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_revision(root=None):
    try:
        root = root or Path(__file__).resolve().parents[1]
        command = ["git", "-C", str(root)]
        commit = subprocess.check_output(command + ["rev-parse", "HEAD"], text=True,
                                         stderr=subprocess.DEVNULL).strip()
        changes = subprocess.check_output(command + ["status", "--porcelain"], text=True)
        return {"commit": commit, "dirty": bool(changes)}
    except (OSError, subprocess.CalledProcessError):
        return {}


def module_counts(model):
    return {name: dict(total=sum(p.numel() for p in module.parameters()),
                       trainable=sum(p.numel() for p in module.parameters() if p.requires_grad))
            for name, module in model.named_children()}


def record_run(folder, args, model, weights, training=None, *, inference_run_id=None, baseline=None):
    config = json.loads(json.dumps(vars(args), default=str))
    config_hash = sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    files = {k: file_hash(v) for k, v in weights.items() if v}
    if args.manifest:
        files["manifest"] = file_hash(args.manifest)
    counts = module_counts(model) if model is not None else {}
    architecture = {}
    if hasattr(model, "gam_output"):
        prior = model.depth_prior
        architecture = dict(stereo_repeats=model.feature.stage_repeats,
                            gem_weights=model.gem_weights if model.use_gem else None,
                            gam_output=model.gam_output, bypass_gate=model.bypass_gate,
                            prior_blocks=(prior.model.intermediate_layer_idx[prior.encoder]
                                          if prior is not None else None))
    info = dict(config=config, config_sha256=config_hash, sha256=files, git=git_revision(),
                parameters=counts, training=training, architecture=architecture)
    if baseline is not None:
        info["baseline"] = baseline
    if inference_run_id is not None:
        info["inference_run_id"] = inference_run_id
    (folder / "run.json").write_text(json.dumps(info, indent=2, allow_nan=False), encoding="utf-8")
    return info


if __name__ == "__main__":
    import argparse
    from infer_tca import TCAStereo, build_parser

    parser = argparse.ArgumentParser(description="Count parameters in the R7 reference implementation")
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--encoder", choices=("vits", "vitb", "vitl"), default="vits")
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    args = build_parser().parse_args([
        "--architecture", "r7", "--max-disp", "512", "--checkpoint", "parameter-count-only",
        "--depth-anything-checkpoint", str(options.prior), "--depth-anything-encoder", options.encoder,
    ])
    model = TCAStereo(args)
    counts = module_counts(model)
    counts["total"] = dict(total=sum(p.numel() for p in model.parameters()),
                           trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))
    options.output.parent.mkdir(parents=True, exist_ok=True)
    with options.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["module", "total_parameters", "trainable_parameters"])
        for name, row in counts.items():
            writer.writerow([name, row["total"], row["trainable"]])
