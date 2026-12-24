"""Validate the coordinate frame and model behind offline monocular priors."""

import json
from pathlib import Path

from scripts.run_record import file_hash


def cache_metadata_path(path):
    return Path(str(path) + ".json")


def prior_settings(prior, digest):
    return dict(encoder=prior.encoder, blocks=list(prior.model.intermediate_layer_idx[prior.encoder]),
                input_size=prior.input_size, sha256=digest)


def inspect_cache(path, view, source=None, declared_view=None, has_third_image=False):
    """Old untagged files remain usable. Never infer a left grid from a texture grid."""
    if declared_view is not None and declared_view != view:
        raise ValueError(f"{path}: mono_view={declared_view} conflicts with --prior-view {view}")
    sidecar = cache_metadata_path(path)
    if not sidecar.is_file():
        if view == "left" and not declared_view and has_third_image:
            raise ValueError(f"{path}: specify mono_view=left for a left cache paired with a third image")
        return None
    data = json.loads(sidecar.read_text(encoding="utf-8"))
    if data.get("format") != "tca-depth-v1" or data.get("view") != view:
        raise ValueError(f"{path}: cache metadata does not match --prior-view {view}")
    if source and file_hash(source) != data["source_sha256"]:
        raise ValueError(f"{path}: prior was computed from a different source image")
    if file_hash(path) != data["cache_sha256"]:
        raise ValueError(f"{path}: prior checksum mismatch")
    settings = data["prior"]
    if not isinstance(settings, dict) or not all(k in settings for k in ("encoder", "blocks", "input_size", "sha256")):
        raise ValueError(f"{path}: incomplete prior metadata")
    return settings


def merge_settings(first, second):
    if first and second and first != second:
        fields = sorted(k for k in first.keys() | second.keys() if first.get(k) != second.get(k))
        raise ValueError(f"Incompatible depth prior settings: {', '.join(fields)}")
    return first or second
