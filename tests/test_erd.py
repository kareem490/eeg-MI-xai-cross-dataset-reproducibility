import numpy as np

from src import config as cfg
from src.data import EEGDataset
from src.erd import (band_power, erd_magnitude_map, erd_maps, physiology_summary, split_half_reliability,
                     subject_class_erd)

C3 = cfg.HARMONIZED_CHANNELS.index("C3")
C4 = cfg.HARMONIZED_CHANNELS.index("C4")


def _synthetic_dataset(n_trials=300, suppression=0.5, sigma=0.3, seed=0):
    """10 Hz rhythm with independent trial-level amplitude jitter of unit mean power in baseline and MI.

    MI suppresses power at the channel contralateral to the imagined hand.
    """
    rng = np.random.default_rng(seed)
    fs = cfg.SAMPLING_RATE
    t_mi = np.arange(cfg.N_TIMES) / fs
    t_b = np.arange(cfg.N_BASELINE_TIMES) / fs
    X, B, y, subj = [], [], [], []
    for s in (1, 2):
        for i in range(n_trials):
            cls = i % 2
            amp_b = rng.lognormal(-sigma ** 2, sigma, size=(cfg.N_CHANNELS, 1))
            amp_mi = rng.lognormal(-sigma ** 2, sigma, size=(cfg.N_CHANNELS, 1))
            phase = rng.uniform(0, 2 * np.pi, size=(cfg.N_CHANNELS, 1))
            base = amp_b * np.sin(2 * np.pi * 10 * t_b + phase) + 0.1 * rng.normal(size=(cfg.N_CHANNELS, len(t_b)))
            gain = np.ones((cfg.N_CHANNELS, 1))
            gain[C3 if cls == 1 else C4] = np.sqrt(suppression)
            mi = gain * amp_mi * np.sin(2 * np.pi * 10 * t_mi + phase) + 0.1 * rng.normal(size=(cfg.N_CHANNELS, len(t_mi)))
            X.append(mi)
            B.append(base)
            y.append(cls)
            subj.append(s)
    n = len(y)
    return EEGDataset("Synthetic", np.array(X, np.float32), np.array(y), np.array(subj),
                      np.array(B, np.float32), np.array(["s"] * n), np.array(["r"] * n))


def test_trial_averaged_erd_recovers_contralateral_desynchronization():
    ds = _synthetic_dataset()
    table = subject_class_erd(ds)
    mu = table[table["band"] == "mu"].pivot_table(index="class", columns="channel", values="erd_percent")
    assert mu.loc[1, "C3"] < mu.loc[1, "C4"] - 20
    assert mu.loc[0, "C4"] < mu.loc[0, "C3"] - 20
    summary = physiology_summary(table)
    assert (summary[summary["band"] == "mu"]["contra_minus_ipsi"] < 0).all()


def test_single_trial_ratio_average_is_biased_but_pipeline_is_not():
    ds = _synthetic_dataset(suppression=1.0, sigma=0.6)
    p_mi = band_power(ds.X, cfg.ERD_MU_BAND)
    p_b = band_power(ds.X_baseline, cfg.ERD_MU_BAND)
    mean_of_ratios = (100 * (p_mi - p_b) / p_b).mean(axis=0)
    ratio_of_means = 100 * (p_mi.mean(axis=0) - p_b.mean(axis=0)) / p_b.mean(axis=0)
    assert abs(ratio_of_means.mean()) < 10
    assert mean_of_ratios.mean() > ratio_of_means.mean() + 20


def test_erd_magnitude_map_is_normalized_and_peaks_at_suppressed_channel():
    ds = _synthetic_dataset()
    maps = erd_maps(subject_class_erd(ds))
    m = maps[("Synthetic", 1, 1)]
    assert np.isclose(m.sum(), 1.0)
    assert m.argmax() == C3
    assert np.isclose(erd_magnitude_map(np.full(3, 10.0), np.full(3, 5.0)).sum(), 0.0)


def _graded_dataset(effect, n_trials=40, seed=0):
    """Three subjects with a desynchronization that grows smoothly across channels, or none."""
    rng = np.random.default_rng(seed)
    t_mi = np.arange(cfg.N_TIMES) / cfg.SAMPLING_RATE
    t_b = np.arange(cfg.N_BASELINE_TIMES) / cfg.SAMPLING_RATE
    gain = np.sqrt(np.linspace(0.2, 1.0, cfg.N_CHANNELS))[:, None] if effect else np.ones((cfg.N_CHANNELS, 1))
    X, B, y, subj = [], [], [], []
    for s in (1, 2, 3):
        for i in range(n_trials):
            phase = rng.uniform(0, 2 * np.pi, size=(cfg.N_CHANNELS, 1))
            amp_b = rng.lognormal(-0.045, 0.3, size=(cfg.N_CHANNELS, 1))
            amp_mi = rng.lognormal(-0.045, 0.3, size=(cfg.N_CHANNELS, 1))
            B.append(amp_b * np.sin(2 * np.pi * 10 * t_b + phase))
            X.append(gain * amp_mi * np.sin(2 * np.pi * 10 * t_mi + phase))
            y.append(i % 2)
            subj.append(s)
    n = len(y)
    return EEGDataset("Graded", np.array(X, np.float32), np.array(y), np.array(subj), np.array(B, np.float32),
                      np.array(["s"] * n), np.array(["r"] * n))


def test_split_half_reliability_separates_consistent_maps_from_noise():
    subjects, templates = split_half_reliability(_graded_dataset(effect=True), n_splits=20)
    assert (subjects["reliability"] > 0.5).all() and (templates["reliability"] > 0.8).all()
    subjects, _ = split_half_reliability(_graded_dataset(effect=False), n_splits=20)
    assert subjects["reliability"].mean() < 0.3
