"""Software, hardware and code-version provenance recorded with every run."""

import datetime
import importlib
import platform
import subprocess
from typing import Any, Dict

import torch

from src import config as cfg
from src.io_utils import write_json

PACKAGES = ["numpy", "scipy", "pandas", "scikit-learn", "statsmodels", "mne", "moabb", "braindecode", "captum",
            "pyarrow", "matplotlib"]


def _version(package: str) -> str:
    try:
        from importlib.metadata import version
        return version(package)
    except Exception:
        try:
            return importlib.import_module(package).__version__
        except Exception:
            return "not installed"


def _git(*args) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=cfg.ROOT, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def collect_provenance() -> Dict[str, Any]:
    cuda = torch.cuda.is_available()
    return {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": _git("status", "--porcelain") not in ("", "unknown"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda if cuda else None,
        "cudnn": torch.backends.cudnn.version() if cuda else None,
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "packages": {p: _version(p) for p in PACKAGES},
        "smoke_test": cfg.SMOKE_TEST,
        "deterministic": cfg.DETERMINISTIC,
    }


def save_provenance(stage: str) -> None:
    write_json(collect_provenance(), cfg.RESULTS_DIR / "provenance" / f"{stage}.json")
