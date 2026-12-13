"""Independent event-related desynchronization reference.

ERD is estimated from all quality-controlled trials of a subject and class,
independently of any classifier. Band power is averaged over trials before the
ratio to the baseline is taken; averaging single-trial ratios is biased upward by
noisy one-second baselines and can reverse the sign of the effect.
"""

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.signal import welch

from src import config as cfg
from src.data import EEGDataset


def band_power(X: np.ndarray, band: Tuple[float, float], fs: float = None) -> np.ndarray:
    """Welch band power per trial and channel. X: (N, C, T) -> (N, C)."""
    fs = cfg.SAMPLING_RATE if fs is None else fs
    nperseg = min(X.shape[-1], int(round(cfg.WELCH_SEGMENT_SECONDS * fs)))
    freqs, psd = welch(X, fs=fs, nperseg=nperseg, axis=-1)
    keep = (freqs >= band[0]) & (freqs <= band[1])
    return trapezoid(psd[..., keep], freqs[keep], axis=-1)


def erd_percent(power_mi: np.ndarray, power_base: np.ndarray) -> np.ndarray:
    """ERD% = 100 (P_MI - P_base) / P_base from trial-averaged powers; negative means desynchronization."""
    return 100.0 * (power_mi - power_base) / power_base


def erd_magnitude_map(erd_mu: np.ndarray, erd_beta: np.ndarray) -> np.ndarray:
    """E_c = -(ERD_mu + ERD_beta) / 2, clipped at zero and normalized to unit mass."""
    e = np.maximum(-(erd_mu + erd_beta) / 2.0, 0.0)
    return e / (e.sum() + cfg.EPSILON)


def subject_class_erd(dataset: EEGDataset) -> pd.DataFrame:
    """ERD% per subject, class, band and channel from trial-averaged band power."""
    powers = {}
    for band_name, band in (("mu", cfg.ERD_MU_BAND), ("beta", cfg.ERD_BETA_BAND)):
        powers[band_name] = (band_power(dataset.X, band), band_power(dataset.X_baseline, band))
    rows = []
    for subject in dataset.subject_list:
        for cls in range(cfg.N_CLASSES):
            sel = (dataset.subjects == subject) & (dataset.y == cls)
            if not sel.any():
                continue
            for band_name, (p_mi, p_base) in powers.items():
                erd = erd_percent(p_mi[sel].mean(axis=0), p_base[sel].mean(axis=0))
                for c, ch in enumerate(cfg.HARMONIZED_CHANNELS):
                    rows.append({"dataset": dataset.name, "subject": int(subject), "class": cls, "band": band_name,
                                 "channel": ch, "erd_percent": float(erd[c]), "n_trials": int(sel.sum())})
    return pd.DataFrame(rows)


def erd_maps(erd_table: pd.DataFrame) -> Dict[Tuple[str, int, int], np.ndarray]:
    """Normalized ERD magnitude maps keyed by (dataset, subject, class)."""
    maps = {}
    wide = erd_table.pivot_table(index=["dataset", "subject", "class", "band"], columns="channel",
                                 values="erd_percent")[cfg.HARMONIZED_CHANNELS]
    for (ds, subject, cls), block in wide.groupby(level=[0, 1, 2]):
        mu = block.xs("mu", level="band").to_numpy()[0]
        beta = block.xs("beta", level="band").to_numpy()[0]
        maps[(ds, int(subject), int(cls))] = erd_magnitude_map(mu, beta)
    return maps


def spearman_brown(r: np.ndarray) -> np.ndarray:
    """Reliability of a full-length measure from the correlation between its two halves."""
    r = np.asarray(r, dtype=np.float64)
    return 2.0 * r / (1.0 + r)


def split_half_reliability(dataset: EEGDataset, n_splits: int = None, seed: int = 0) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split-half reliability of the ERD magnitude maps of every subject and class.

    The trials of each subject and class are split at random into two halves, an ERD map
    is computed from each half and the halves are compared with Spearman correlation,
    the similarity metric of N_ERD and R_space. The correlation is averaged over random
    splits and corrected to full length with the Spearman-Brown formula. The same is done
    for the dataset template (mean map over subjects) from the half maps of all subjects.
    """
    from src.explanation_metrics import rowwise_spearman

    n_splits = cfg.ERD_SPLIT_HALVES if n_splits is None else n_splits
    rng = np.random.default_rng(seed)
    powers = [(band_power(dataset.X, band), band_power(dataset.X_baseline, band))
              for band in (cfg.ERD_MU_BAND, cfg.ERD_BETA_BAND)]

    def half_maps(idx):
        """(splits, channels) maps of the two halves of the trial indices idx."""
        maps = []
        for part in (idx[:, : idx.shape[1] // 2], idx[:, idx.shape[1] // 2: 2 * (idx.shape[1] // 2)]):
            erd = [erd_percent(p_mi[part].mean(axis=1), p_base[part].mean(axis=1)) for p_mi, p_base in powers]
            e = np.maximum(-(erd[0] + erd[1]) / 2.0, 0.0)
            maps.append(e / (e.sum(axis=1, keepdims=True) + cfg.EPSILON))
        return maps

    subject_rows, template_halves = [], {}
    for cls in range(cfg.N_CLASSES):
        halves_a, halves_b = [], []
        for subject in dataset.subject_list:
            trials = np.flatnonzero((dataset.subjects == subject) & (dataset.y == cls))
            if len(trials) < 4:
                continue
            idx = np.stack([rng.permutation(trials) for _ in range(n_splits)])
            a, b = half_maps(idx)
            halves_a.append(a)
            halves_b.append(b)
            r = float(np.nanmean(rowwise_spearman(a, b)))
            subject_rows.append({"dataset": dataset.name, "subject": int(subject), "class": cls,
                                 "n_trials": len(trials), "split_half_rho": r,
                                 "reliability": float(spearman_brown(r))})
        if len(halves_a) >= 2:
            r = float(np.nanmean(rowwise_spearman(np.mean(halves_a, axis=0), np.mean(halves_b, axis=0))))
            template_halves[cls] = r
    templates = pd.DataFrame([{"dataset": dataset.name, "class": c, "split_half_rho": r,
                               "reliability": float(spearman_brown(r))} for c, r in template_halves.items()])
    return pd.DataFrame(subject_rows), templates


def physiology_summary(erd_table: pd.DataFrame) -> pd.DataFrame:
    """Population sanity check: contralateral versus ipsilateral ERD.

    For each subject and class the mean ERD% over the contralateral sensorimotor ROI
    is compared with the ipsilateral ROI; a negative contra-minus-ipsi difference
    indicates the expected contralateral desynchronization.
    """
    from src.metrics import bootstrap_mean_ci

    rows = []
    for (ds, band, cls), g in erd_table.groupby(["dataset", "band", "class"]):
        per_subject = g.pivot_table(index="subject", columns="channel", values="erd_percent")
        left = per_subject[cfg.ROI_LEFT_SENSORIMOTOR].mean(axis=1)
        right = per_subject[cfg.ROI_RIGHT_SENSORIMOTOR].mean(axis=1)
        contra, ipsi = (right, left) if cls == 0 else (left, right)
        diff = (contra - ipsi).to_numpy()
        lo, hi, _ = bootstrap_mean_ci(diff)
        rows.append({
            "dataset": ds, "band": band, "class": cls, "n_subjects": len(diff),
            "erd_contra_mean": float(contra.mean()), "erd_ipsi_mean": float(ipsi.mean()),
            "contra_minus_ipsi": float(diff.mean()), "ci_lower": lo, "ci_upper": hi,
            "erd_C3": float(per_subject["C3"].mean()), "erd_C4": float(per_subject["C4"].mean()),
            "erd_Cz": float(per_subject["Cz"].mean()),
        })
    return pd.DataFrame(rows)
