"""Create an isolated baseline environment and validate it on a known stereo shift."""

import argparse
from pathlib import Path
import subprocess
import sys
import venv


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.weights import CLASSICAL, SUBMODULES


def selection(backend, methods, skip_weights):
    available = CLASSICAL if backend == "opencv" else (*CLASSICAL, *SUBMODULES)
    chosen = methods or available
    if len(set(chosen)) != len(chosen):
        raise ValueError("Duplicate methods")
    deep = [m for m in chosen if m in SUBMODULES]
    if deep and backend == "opencv":
        raise ValueError("Deep models need --backend cpu, cu126 or cu128")
    smoke = [m for m in chosen if m in CLASSICAL or not skip_weights]
    return deep, smoke or list(CLASSICAL)


def run(*args):
    print(">", *args, flush=True)
    subprocess.run(args, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["opencv", "cpu", "cu126", "cu128"], default="opencv")
    parser.add_argument("--methods", nargs="+", choices=[*CLASSICAL, *SUBMODULES],
                        help="Initialize and test only these methods (default: all supported by backend)")
    parser.add_argument("--skip-weights", action="store_true", help="Skip checkpoint downloads and test only classical methods")
    args = parser.parse_args()
    if not (3, 9) <= sys.version_info[:2] <= (3, 12):
        parser.error("Use Python 3.9 to 3.12 for the pinned packages.")
    try:
        deep, methods = selection(args.backend, args.methods, args.skip_weights)
    except ValueError as exc:
        parser.error(str(exc))
    env = ROOT / ".venv-baselines"
    if not env.exists():
        venv.create(env, with_pip=True)
    python = env / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if not (env / "pyvenv.cfg").is_file() or not python.is_file():
        parser.error(f"Expected a valid virtual environment at {env}")
    pip = [python, "-m", "pip", "install"]
    if not deep:
        run(*pip, "-r", "baselines/requirements.txt")
    else:
        run("git", "-c", "http.version=HTTP/1.1", "submodule", "update", "--init", "--",
            *(f"third_party/{SUBMODULES[method]}" for method in deep))
        # Pin the local build suffix as well, so switching backends changes wheels.
        run(*pip, f"torch==2.8.0+{args.backend}", f"torchvision==0.23.0+{args.backend}",
            "--index-url", f"https://download.pytorch.org/whl/{args.backend}")
        run(*pip, "-r", "baselines/requirements-deep.txt")
        if not args.skip_weights:
            run(python, "-m", "baselines.weights", "--methods", *deep)
    run(python, "-m", "pip", "check")
    device = "cuda" if args.backend.startswith("cu") else "cpu"
    run(python, "-m", "baselines.check", "--methods", *methods, "--device", device)
    print(f"Ready. Interpreter: {python}")


if __name__ == "__main__":
    main()
