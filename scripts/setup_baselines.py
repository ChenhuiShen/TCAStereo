"""Create an isolated baseline environment and validate it on a known stereo shift."""

import argparse
import json
from datetime import datetime
from pathlib import Path
import subprocess
import sys
import venv


ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    print(">", *args, flush=True)
    subprocess.run(args, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["opencv", "cpu", "cu126", "cu128"], default="opencv")
    parser.add_argument("--skip-weights", action="store_true", help="Install only and smoke-test BM/SGBM")
    args = parser.parse_args()
    if not (3, 9) <= sys.version_info[:2] <= (3, 12):
        parser.error("Use Python 3.9 to 3.12 for the pinned packages.")
    env = ROOT / ".venv-baselines"
    if not env.exists():
        venv.create(env, with_pip=True)
    python = env / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if not (env / "pyvenv.cfg").is_file() or not python.is_file():
        parser.error(f"Expected a valid virtual environment at {env}")
    pip = [python, "-m", "pip", "install"]
    methods = ["bm", "sgbm"]
    if args.backend == "opencv":
        run(*pip, "-r", "baselines/requirements.txt")
    else:
        run("git", "submodule", "update", "--init", "--", "third_party/RAFT-Stereo",
            "third_party/IGEV", "third_party/MoCha-Stereo")
        # Pin the local build suffix as well, so switching backends changes wheels.
        run(*pip, f"torch==2.8.0+{args.backend}", f"torchvision==0.23.0+{args.backend}",
            "--index-url", f"https://download.pytorch.org/whl/{args.backend}")
        run(*pip, "-r", "baselines/requirements-deep.txt")
        if not args.skip_weights:
            run(python, "-m", "baselines.weights")
            methods += ["raft", "igev", "mocha"]
    run(python, "-m", "pip", "check")
    device = "cuda" if args.backend.startswith("cu") else "cpu"
    output = ROOT / "out" / "baselines" / datetime.now().strftime("smoke-%Y%m%d-%H%M%S-%f")
    run(python, "-m", "baselines.run", "--synthetic", "--methods", *methods,
        "--num-disp", "32", "--iters", "3", "--device", device, "--output", output)
    for method in methods:
        report = json.loads((output / method / "summary.json").read_text(encoding="utf-8"))
        if report["coverage_pct"] < 60 or report["epe_px"] > 1:
            raise RuntimeError(f"{method} failed the 8 px synthetic shift check. See {output}")
    print(f"Ready. Interpreter: {python}")


if __name__ == "__main__":
    main()
