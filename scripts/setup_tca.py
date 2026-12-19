"""Install the tri-camera inference runtime and check the complete forward pass."""

import argparse
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from urllib.request import urlopen
import venv


ROOT = Path(__file__).resolve().parents[1]
PRIORS = {
    "vits": ("Small", "715fade13be8f229f8a70cc02066f656f2423a59effd0579197bbf57860e1378"),
    "vitb": ("Base", "0d2b7002e62d39d655571c371333340bd88f67ab95050c03591555aa05645328"),
    "vitl": ("Large", "a7ea19fa0ed99244e67b624c72b8580b7e9553043245905be58796a608eb9345"),
}


def verify(path, expected):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Depth Anything V2 SHA-256 mismatch at {path}")


def fetch_prior(encoder):
    label, expected = PRIORS[encoder]
    path = ROOT / "checkpoints" / "depth_anything_v2" / f"depth_anything_v2_{encoder}.pth"
    if path.exists():
        verify(path, expected)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/depth-anything/Depth-Anything-V2-{label}/resolve/main/{path.name}"
    print(f"Downloading {path.name}", flush=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        partial = Path(folder) / path.name
        with urlopen(url, timeout=180) as response, partial.open("wb") as stream:
            shutil.copyfileobj(response, stream, length=1024 * 1024)
        verify(partial, expected)
        partial.rename(path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["cpu", "cu126", "cu128"], default="cpu")
    parser.add_argument("--encoder", choices=PRIORS, help="Also download and test an online Depth Anything V2 prior")
    parser.add_argument("--demo", action="store_true", help="Build a full demo checkpoint and run a synthetic example")
    parser.add_argument("--install-only", action="store_true", help="Skip the end-to-end smoke test")
    args = parser.parse_args()
    if not (3, 9) <= sys.version_info[:2] <= (3, 12):
        parser.error("Use Python 3.9 to 3.12 for the pinned packages")
    env = ROOT / ".venv-tca"
    if not env.exists():
        venv.create(env, with_pip=True)
    python = env / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if not (env / "pyvenv.cfg").is_file() or not python.is_file():
        parser.error(f"Expected a valid virtual environment at {env}")

    def run(*command):
        subprocess.run([python, "-m", *command], cwd=ROOT, check=True)

    run("pip", "install", f"torch==2.8.0+{args.backend}", f"torchvision==0.23.0+{args.backend}",
        "--index-url", f"https://download.pytorch.org/whl/{args.backend}")
    run("pip", "install", "-r", "requirements-inference.txt")
    run("pip", "check")
    options = []
    if args.encoder:
        options = ["--encoder", args.encoder, "--prior", str(fetch_prior(args.encoder))]
    if not args.install_only:
        device = "cpu" if args.backend == "cpu" else "cuda"
        run("scripts.check_tca", "--device", device, *options)
    if args.demo:
        run("baselines.weights", "--methods", "mocha")
        run("scripts.demo_tca", "--device", "cpu" if args.backend == "cpu" else "cuda")
    print(f"TCAStereo interpreter: {python}")


if __name__ == "__main__":
    main()
