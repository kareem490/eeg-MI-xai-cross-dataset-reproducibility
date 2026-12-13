"""Dataset loading, preprocessing cache and exclusion manifest."""

import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import mne
import numpy as np
import pandas as pd

from src import config as cfg
from src.io_utils import write_csv, write_npz
from src.preprocessing import epoch_trials, preprocess_raw, trial_qc_reason

mne.set_log_level("WARNING")


@dataclass
class EEGDataset:
    name: str
    X: np.ndarray
    y: np.ndarray
    subjects: np.ndarray
    X_baseline: np.ndarray
    sessions: np.ndarray
    runs: np.ndarray

    def __len__(self) -> int:
        return len(self.y)

    @property
    def subject_list(self) -> np.ndarray:
        return np.unique(self.subjects)

    def subset(self, mask: np.ndarray) -> "EEGDataset":
        return EEGDataset(
            self.name, self.X[mask], self.y[mask], self.subjects[mask],
            self.X_baseline[mask], self.sessions[mask], self.runs[mask],
        )


def canonical_name(name: str) -> str:
    lookup = {d.lower(): d for d in cfg.DATASETS}
    key = name.strip().lower()
    if key not in lookup:
        raise ValueError(f"Unknown dataset '{name}'. Supported: {cfg.DATASETS}")
    return lookup[key]


def get_moabb_dataset(name: str):
    from moabb.datasets import BNCI2014_001, Lee2019_MI, PhysionetMI

    name = canonical_name(name)
    if name == "BCI2a":
        return BNCI2014_001()
    if name == "OpenBMI":
        return Lee2019_MI()
    return PhysionetMI(imagined=True, executed=False)


def cache_path(name: str, cache_dir: Path = None) -> Path:
    return Path(cache_dir or cfg.CACHE_DIR) / f"{canonical_name(name)}.npz"


def _exclusion(dataset, subject, session, run, trial, reason) -> dict:
    return {"dataset": dataset, "subject": subject, "session": session, "run": run, "trial": trial, "reason": reason}


def _process_run(raw, dataset, subject, session, run, records, exclusions):
    raw = preprocess_raw(raw)
    events, event_map = mne.events_from_annotations(raw, verbose=False)
    target = {k: v for k, v in event_map.items() if k in cfg.CLASS_EVENTS}
    if not target:
        exclusions.append(_exclusion(dataset, subject, session, run, -1, "no_left_right_events"))
        return
    code_to_label = {code: cfg.CLASS_EVENTS[name] for name, code in target.items()}
    n_events = int(np.isin(events[:, -1], list(target.values())).sum())
    mi, baseline, codes = epoch_trials(raw, events, target)
    if len(codes) != n_events:
        exclusions.append(_exclusion(dataset, subject, session, run, -1,
                                     f"dropped_{n_events - len(codes)}_epochs_at_recording_boundary"))
    for i in range(len(codes)):
        reason = trial_qc_reason(mi[i], baseline[i])
        if reason is not None:
            exclusions.append(_exclusion(dataset, subject, session, run, i, reason))
            continue
        records["X"].append(mi[i].astype(np.float32))
        records["X_baseline"].append(baseline[i].astype(np.float32))
        records["y"].append(code_to_label[codes[i]])
        records["subjects"].append(subject)
        records["sessions"].append(str(session))
        records["runs"].append(str(run))


def build_dataset_cache(name: str, cache_dir: Path = None, exclusion_dir: Path = None) -> Path:
    """Preprocesses every subject of a dataset and writes the cache and exclusion manifest.

    Subjects are excluded only for data-integrity reasons: fetch failures, unusable
    metadata or sampling rates, or absence of one of the two classes.
    """
    name = canonical_name(name)
    ds = get_moabb_dataset(name)
    exclusions: List[dict] = []
    keys = ["X", "X_baseline", "y", "subjects", "sessions", "runs"]
    kept: Dict[str, list] = {k: [] for k in keys}

    for subject in ds.subject_list:
        subject = int(subject)
        records: Dict[str, list] = {k: [] for k in keys}
        try:
            sessions = ds.get_data(subjects=[subject])[subject]
        except Exception as exc:
            exclusions.append(_exclusion(name, subject, "", "", -1, f"fetch_error: {exc}"))
            continue
        for session, runs in sessions.items():
            for run, raw in runs.items():
                try:
                    _process_run(raw, name, subject, session, run, records, exclusions)
                except Exception as exc:
                    exclusions.append(_exclusion(name, subject, session, run, -1, f"processing_error: {exc}"))
        labels = set(records["y"])
        if labels != {0, 1}:
            exclusions.append(_exclusion(name, subject, "", "", -1, "missing_binary_class"))
        else:
            for k in keys:
                kept[k].extend(records[k])
        del sessions
        gc.collect()

    if not kept["y"]:
        raise RuntimeError(f"No valid trials extracted for dataset {name}.")

    path = cache_path(name, cache_dir)
    write_npz(
        path,
        X=np.stack(kept["X"]),
        X_baseline=np.stack(kept["X_baseline"]),
        y=np.asarray(kept["y"], dtype=np.int64),
        subjects=np.asarray(kept["subjects"], dtype=np.int64),
        sessions=np.asarray(kept["sessions"]),
        runs=np.asarray(kept["runs"]),
        channels=np.asarray(cfg.HARMONIZED_CHANNELS),
        sfreq=np.float64(cfg.SAMPLING_RATE),
        cache_version=np.int64(cfg.CACHE_VERSION),
    )
    manifest = pd.DataFrame(exclusions, columns=["dataset", "subject", "session", "run", "trial", "reason"])
    write_csv(manifest, Path(exclusion_dir or cfg.EXCLUSION_DIR) / f"{name}.csv")
    return path


def load_subjects(name: str, cache_dir: Path = None) -> np.ndarray:
    """Sorted unique subject ids of a cached dataset without loading the signals."""
    with np.load(cache_path(name, cache_dir), allow_pickle=False) as data:
        return np.unique(data["subjects"])


def load_dataset(name: str, cache_dir: Path = None) -> EEGDataset:
    """Loads a preprocessed dataset from the cache written by build_dataset_cache."""
    name = canonical_name(name)
    path = cache_path(name, cache_dir)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run scripts/00_prepare_data.py first.")
    with np.load(path, allow_pickle=False) as data:
        version = int(data["cache_version"]) if "cache_version" in data.files else 1
        if version != cfg.CACHE_VERSION:
            raise RuntimeError(f"{path} has cache version {version}, expected {cfg.CACHE_VERSION}. "
                               "Rebuild it with scripts/00_prepare_data.py --rebuild.")
        if list(data["channels"]) != cfg.HARMONIZED_CHANNELS:
            raise AssertionError(f"Channel order in {path} does not match the harmonized montage.")
        if not np.isclose(float(data["sfreq"]), cfg.SAMPLING_RATE):
            raise AssertionError(f"Sampling rate in {path} does not match {cfg.SAMPLING_RATE} Hz.")
        dataset = EEGDataset(
            name=name,
            X=data["X"],
            y=data["y"],
            subjects=data["subjects"],
            X_baseline=data["X_baseline"],
            sessions=data["sessions"],
            runs=data["runs"],
        )
    if dataset.X.shape[1:] != (cfg.N_CHANNELS, cfg.N_TIMES):
        raise AssertionError(f"Unexpected trial shape {dataset.X.shape[1:]} in {path}.")
    return dataset
