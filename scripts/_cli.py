"""Shared command-line options. Environment overrides must be set before `src.config` is imported."""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ALL_DATASETS = ["BCI2a", "OpenBMI", "Physionet"]
ALL_MODELS = ["eegnet", "shallowfbcspnet", "eegconformer"]


def make_parser(description: str, datasets: bool = True, models: bool = False, workers: bool = False) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data-dir", help="Override the data directory (default: ./data).")
    parser.add_argument("--results-dir", help="Override the results directory (default: ./results).")
    parser.add_argument("--figures-dir", help="Override the figures directory (default: ./figures).")
    parser.add_argument("--smoke-test", action="store_true",
                        help="Tiny training and evaluation budgets for a functional check; results are not valid.")
    if datasets:
        parser.add_argument("--datasets", nargs="+", default=ALL_DATASETS, choices=ALL_DATASETS)
    if models:
        parser.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS)
    if workers:
        parser.add_argument("--workers", type=int, default=1,
                            help="Concurrent GPU worker processes (each loads the datasets once).")
    return parser


def configure(args: argparse.Namespace) -> None:
    overrides = {
        "EEGXAI_DATA_DIR": args.data_dir,
        "EEGXAI_RESULTS_DIR": args.results_dir,
        "EEGXAI_FIGURES_DIR": args.figures_dir,
        "EEGXAI_SMOKE_TEST": "1" if args.smoke_test else None,
    }
    for key, value in overrides.items():
        if value is not None:
            if "src.config" in sys.modules and os.environ.get(key) != str(value):
                raise RuntimeError(f"{key} must be set before src.config is imported.")
            os.environ[key] = str(value)
