"""Fetch the Scene Flow checkpoints referenced by the three upstream projects."""

import argparse
from hashlib import sha256
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = ROOT / "checkpoints" / "baselines"
DRIVE = "https://drive.usercontent.google.com/download?export=download&confirm=t&id="
WEIGHTS = {
    "raft": (
        "raftstereo-sceneflow.pth",
        DRIVE + "1WqCGS2DikrBE8Ax0Z52pTtyCLvkt8lR5",
        "ba75bdcb379b4c3942d1e714565d0e66e6b2450a3da8129f54073302d67e0a6d",
    ),
    "igev": (
        "sceneflow.pth",
        DRIVE + "16e9NR_RfzFdYT5mPaGwpjccplCi82C2e",
        "ce482e600c5c08f647b2728553bec73e212ed965be43f7ec41ac6cfd2b11916d",
    ),
    "mocha": (
        "mocha-stereo.pth",
        "https://github.com/ZYangChen/MoCha-Stereo/releases/download/MoCha-Stereo-V1/mocha-stereo.pth",
        "4d26f51d632145ff080b4c516fad958ef1a8c37914d6a1be81bec2b48e7dbe50",
    ),
}


def verify(path, expected):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}. Check the download or use a separate weights directory.")


def prepare(method, directory, check_only):
    name, url, expected = WEIGHTS[method]
    path = directory / name
    if path.exists() or check_only:
        verify(path, expected)
    else:
        directory.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {name} ...", flush=True)
        with tempfile.TemporaryDirectory(dir=directory) as temp:
            partial = Path(temp) / name
            with urlopen(url, timeout=120) as response, partial.open("wb") as stream:
                shutil.copyfileobj(response, stream, length=1024 * 1024)
            verify(partial, expected)
            partial.rename(path)
    print(f"OK {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=WEIGHTS, default=list(WEIGHTS))
    parser.add_argument("--weights-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--check-only", action="store_true", help="Verify existing files offline")
    args = parser.parse_args()
    for method in args.methods:
        prepare(method, args.weights_dir, args.check_only)
