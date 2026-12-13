"""Explanation-level endpoints: lateralization, ERD concordance and map reproducibility."""

from collections import defaultdict
from typing import Dict, Tuple

import numpy as np
import torch
from scipy.stats import rankdata, spearmanr

from src import config as cfg

LEFT_ROI = [cfg.HARMONIZED_CHANNELS.index(c) for c in cfg.ROI_LEFT_SENSORIMOTOR]
RIGHT_ROI = [cfg.HARMONIZED_CHANNELS.index(c) for c in cfg.ROI_RIGHT_SENSORIMOTOR]


def lateralization_index(attr: torch.Tensor, classes: torch.Tensor) -> torch.Tensor:
    """L = (A_contra - A_ipsi) / (A_contra + A_ipsi + eps) per trial.

    Contralateral is the left ROI for right-hand MI (class 1) and the right ROI for
    left-hand MI (class 0). `classes` is the imagined hand, i.e. the true label.
    """
    mass = attr.abs().sum(dim=-1)
    left = mass[:, LEFT_ROI].sum(dim=1)
    right = mass[:, RIGHT_ROI].sum(dim=1)
    contra = torch.where(classes == 1, left, right)
    ipsi = torch.where(classes == 1, right, left)
    return (contra - ipsi) / (contra + ipsi + cfg.EPSILON)


def rowwise_spearman(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Spearman correlation between matching rows of A and B, with average ranks for ties."""
    ra = rankdata(np.asarray(A, dtype=np.float64), axis=1)
    rb = rankdata(np.asarray(B, dtype=np.float64), axis=1)
    return rowwise_pearson(ra, rb)


def rowwise_pearson(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    a = A - A.mean(axis=1, keepdims=True)
    b = B - B.mean(axis=1, keepdims=True)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    out = np.full(len(A), np.nan)
    ok = den > 0
    out[ok] = (a[ok] * b[ok]).sum(axis=1) / den[ok]
    return out


def rowwise_cosine(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    den = np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1)
    out = np.full(len(A), np.nan)
    ok = den > 0
    out[ok] = (A[ok] * B[ok]).sum(axis=1) / den[ok]
    return out


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(spearmanr(a, b).statistic)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.dot(a, b) / (na * nb)) if na > 0 and nb > 0 else np.nan


class MapAccumulator:
    """Running sums of normalized spatial and temporal attribution profiles.

    Profiles are grouped by (explainer, subject, true class, correctly classified).
    The spatial profile is X_c = sum_t A_norm(c, t) and the temporal profile is
    T_t = sum_c A_norm(c, t).
    """

    def __init__(self):
        self.spatial = defaultdict(lambda: np.zeros(cfg.N_CHANNELS, dtype=np.float64))
        self.temporal = defaultdict(lambda: np.zeros(cfg.N_TIMES, dtype=np.float64))
        self.count = defaultdict(int)

    def add(self, explainer: str, norm_attr: torch.Tensor, subjects: np.ndarray, classes: np.ndarray,
            correct: np.ndarray) -> None:
        spatial = norm_attr.sum(dim=-1).double().cpu().numpy()
        temporal = norm_attr.sum(dim=-2).double().cpu().numpy()
        keys = list(zip(subjects.tolist(), classes.tolist(), correct.tolist()))
        for key in set(keys):
            sel = np.array([k == key for k in keys])
            full = (explainer, int(key[0]), int(key[1]), bool(key[2]))
            self.spatial[full] += spatial[sel].sum(axis=0)
            self.temporal[full] += temporal[sel].sum(axis=0)
            self.count[full] += int(sel.sum())

    def export(self) -> Tuple[list, np.ndarray, np.ndarray]:
        keys = sorted(self.count)
        spatial = np.stack([self.spatial[k] / self.count[k] for k in keys]).astype(np.float32)
        temporal = np.stack([self.temporal[k] / self.count[k] for k in keys]).astype(np.float32)
        rows = [{"explainer": k[0], "subject": k[1], "class": k[2], "correct": k[3], "n_trials": self.count[k]}
                for k in keys]
        return rows, spatial, temporal


def erd_concordance(spatial_map: np.ndarray, erd_map: np.ndarray) -> float:
    """N_ERD = Spearman(X, E_norm) between a subject-class attribution profile and ERD map."""
    return spearman(spatial_map, erd_map)


def map_reproducibility(template_spatial: np.ndarray, subject_spatial: np.ndarray,
                        template_temporal: np.ndarray = None, subject_temporal: np.ndarray = None) -> Dict[str, float]:
    """R_space (Spearman), cosine similarity and, when given, R_time between template and subject."""
    out = {"R_space": spearman(template_spatial, subject_spatial),
           "cosine_space": cosine(template_spatial, subject_spatial)}
    if template_temporal is not None and subject_temporal is not None:
        out["R_time"] = spearman(template_temporal, subject_temporal)
    return out
