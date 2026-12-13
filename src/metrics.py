"""Prediction metrics, subject-level bootstrap and the functional-transfer gate."""

from typing import Dict, Tuple

import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss, f1_score,
                             roc_auc_score)

from src import config as cfg


def expected_calibration_error(y_true: np.ndarray, prob1: np.ndarray, n_bins: int = 10) -> float:
    """Top-label expected calibration error with equal-width confidence bins."""
    y_true = np.asarray(y_true)
    prob1 = np.asarray(prob1, dtype=np.float64)
    pred = (prob1 >= 0.5).astype(int)
    confidence = np.where(pred == 1, prob1, 1.0 - prob1)
    correct = (pred == y_true).astype(np.float64)
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    bins = np.clip(np.digitize(confidence, edges[1:-1], right=True), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        in_bin = bins == b
        if in_bin.any():
            ece += in_bin.mean() * abs(confidence[in_bin].mean() - correct[in_bin].mean())
    return float(ece)


def classification_metrics(y_true: np.ndarray, prob1: np.ndarray) -> Dict[str, float]:
    """Primary (balanced accuracy) and supporting prediction metrics for one set of trials."""
    y_true = np.asarray(y_true)
    prob1 = np.asarray(prob1, dtype=np.float64)
    pred = (prob1 >= 0.5).astype(int)
    two_classes = len(np.unique(y_true)) == 2
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)) if two_classes else np.nan,
        "accuracy": float(accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "auroc": float(roc_auc_score(y_true, prob1)) if two_classes else np.nan,
        "brier": float(brier_score_loss(y_true, prob1)),
        "ece": expected_calibration_error(y_true, prob1),
    }


def bootstrap_mean_ci(values: np.ndarray, n_boot: int = None, alpha: float = None,
                      seed: int = 0) -> Tuple[float, float, np.ndarray]:
    """Percentile bootstrap CI of the mean of subject-level values.

    Each value must already be one subject's aggregate, so resampling values is
    resampling subjects.
    """
    n_boot = cfg.BOOTSTRAP_RESAMPLES if n_boot is None else n_boot
    alpha = cfg.ALPHA if alpha is None else alpha
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.nan, np.nan, np.full(n_boot, np.nan)
    if len(values) == 1:
        return float(values[0]), float(values[0]), np.full(n_boot, values[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    dist = values[idx].mean(axis=1)
    lo, hi = np.percentile(dist, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi), dist


def functional_gate(subject_bacc: np.ndarray) -> Dict[str, float]:
    """Gate passes when the lower bound of the subject-bootstrap 95% CI exceeds chance."""
    lo, hi, _ = bootstrap_mean_ci(subject_bacc)
    return {
        "bacc_mean": float(np.nanmean(subject_bacc)),
        "bacc_ci_lower": lo,
        "bacc_ci_upper": hi,
        "gate_passed": bool(np.isfinite(lo) and lo > cfg.CHANCE_LEVEL),
    }
