"""Atomic file writing helpers so that interrupted runs never leave partial outputs."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def ensure_parent(path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _replace(tmp: Path, path: Path) -> None:
    os.replace(tmp, path)


def write_csv(df: pd.DataFrame, path) -> None:
    path = ensure_parent(path)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    _replace(tmp, path)


def write_parquet(df: pd.DataFrame, path) -> None:
    path = ensure_parent(path)
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    _replace(tmp, path)


def write_npz(path, **arrays) -> None:
    path = ensure_parent(path)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    _replace(tmp, path)


def write_json(obj, path) -> None:
    path = ensure_parent(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default)
    _replace(tmp, path)


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def torch_save(obj, path) -> None:
    path = ensure_parent(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    _replace(tmp, path)


def read_parquet_dir(directory, pattern: str) -> pd.DataFrame:
    files = sorted(Path(directory).glob(pattern))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")
