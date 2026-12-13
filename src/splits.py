"""Subject-level data splits. Trials of one subject never appear in more than one partition."""

from typing import List, Tuple

import numpy as np

from src import config as cfg


def split_train_validation(subjects: np.ndarray, key: int, fraction: float = None) -> Tuple[np.ndarray, np.ndarray]:
    """Partitions subjects into model-training and validation subjects.

    The partition is a deterministic function of the subject set and `key`, so
    every seed of a fold shares the same validation subjects.
    """
    fraction = cfg.VALIDATION_FRACTION if fraction is None else fraction
    subjects = np.sort(np.asarray(subjects))
    if len(subjects) < 2:
        raise ValueError("At least two subjects are required for a training/validation split.")
    n_val = int(np.clip(np.ceil(fraction * len(subjects)), 1, len(subjects) - 1))
    rng = np.random.default_rng([cfg.SPLIT_SEED, int(key)])
    permuted = rng.permutation(subjects)
    return np.sort(permuted[n_val:]), np.sort(permuted[:n_val])


def loso_split(subjects: np.ndarray, test_subject: int) -> Tuple[np.ndarray, np.ndarray]:
    """Training and validation subjects for one leave-one-subject-out fold."""
    remaining = np.setdiff1d(np.unique(subjects), [test_subject])
    return split_train_validation(remaining, key=test_subject)


def source_folds(subjects: np.ndarray, n_folds: int = None) -> List[np.ndarray]:
    """Subject-level k-fold partition of a source dataset used for replicate source models."""
    n_folds = cfg.N_SOURCE_FOLDS if n_folds is None else n_folds
    subjects = np.sort(np.unique(subjects))
    if len(subjects) < n_folds:
        raise ValueError(f"{len(subjects)} subjects cannot be split into {n_folds} folds.")
    rng = np.random.default_rng(cfg.SPLIT_SEED)
    return [np.sort(f) for f in np.array_split(rng.permutation(subjects), n_folds)]


def replicate_split(subjects: np.ndarray, fold: int, n_folds: int = None) -> dict:
    """Held-out, training and validation subjects of source replicate `fold`."""
    folds = source_folds(subjects, n_folds)
    held_out = folds[fold]
    remaining = np.sort(np.concatenate([f for i, f in enumerate(folds) if i != fold]))
    train, val = split_train_validation(remaining, key=1000 + fold)
    return {"held_out": held_out, "train": train, "validation": val}
