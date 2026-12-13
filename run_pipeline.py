"""Runs the full pipeline, or selected steps, each in a fresh process.

Examples:
    python run_pipeline.py --workers 4
    python run_pipeline.py --steps xai stats figures --workers 2
    python run_pipeline.py --smoke-test --results-dir results_smoke
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = {
    "prepare": ("00_prepare_data.py", False),
    "loso": ("01_within_dataset_loso.py", True),
    "source": ("02_train_source_models.py", True),
    "transfer": ("03_evaluate_transfer.py", False),
    "xai": ("04_run_xai.py", True),
    "stats": ("05_statistics.py", False),
    "figures": ("06_figures.py", False),
    "supplementary": ("07_supplementary.py", False),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", nargs="+", choices=list(STEPS), default=list(STEPS))
    parser.add_argument("--workers", type=int, default=1, help="GPU worker processes for training and XAI steps.")
    parser.add_argument("--data-dir")
    parser.add_argument("--results-dir")
    parser.add_argument("--figures-dir")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    common = []
    for flag in ("data_dir", "results_dir", "figures_dir"):
        value = getattr(args, flag)
        if value:
            common += [f"--{flag.replace('_', '-')}", value]
    if args.smoke_test:
        common.append("--smoke-test")

    # Progress lines of the step scripts appear immediately even when output is redirected to a log.
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    timings = {}
    for step in args.steps:
        script, has_workers = STEPS[step]
        cmd = [sys.executable, str(ROOT / "scripts" / script), *common]
        if has_workers:
            cmd += ["--workers", str(args.workers)]
        if args.smoke_test and step == "loso":
            cmd += ["--max-subjects", "2"]
        if args.smoke_test and step == "xai":
            cmd.append("--include-failed")
        print(f"\n=== {step}: {' '.join(cmd[1:])}", flush=True)
        start = time.time()
        subprocess.run(cmd, check=True, env=env)
        timings[step] = time.time() - start
    print("\nStep durations:")
    for step, seconds in timings.items():
        print(f"  {step:<9} {seconds / 60:8.1f} min")


if __name__ == "__main__":
    main()
