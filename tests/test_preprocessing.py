import mne
import numpy as np
import pytest

from src import config as cfg
from src.preprocessing import apply_resampling, epoch_trials, harmonize_channels, trial_qc_reason


def _raw(ch_names, sfreq=160.0, n_times=4000, data=None):
    info = mne.create_info(ch_names, sfreq, ch_types="eeg")
    if data is None:
        data = np.random.default_rng(0).normal(scale=1e-5, size=(len(ch_names), n_times))
    return mne.io.RawArray(data, info, verbose=False)


def test_harmonize_channels_orders_and_renames():
    names = ["EXTRA1"] + [c.upper() + ".." for c in reversed(cfg.HARMONIZED_CHANNELS)] + ["EXTRA2"]
    raw = harmonize_channels(_raw(names))
    assert raw.info["ch_names"] == cfg.HARMONIZED_CHANNELS


def test_harmonize_channels_missing_channel_raises():
    with pytest.raises(ValueError):
        harmonize_channels(_raw(cfg.HARMONIZED_CHANNELS[:-1]))


def test_resampling_refuses_upsampling():
    with pytest.raises(ValueError):
        apply_resampling(_raw(cfg.HARMONIZED_CHANNELS, sfreq=128.0))


def test_epochs_align_baseline_and_mi_to_event_onset():
    n_times = 4000
    ramp = np.tile(np.arange(n_times, dtype=float), (cfg.N_CHANNELS, 1))
    raw = _raw(cfg.HARMONIZED_CHANNELS, data=ramp)
    events = np.array([[500, 0, 1], [1500, 0, 2], [n_times - 100, 0, 1]])
    mi, baseline, codes = epoch_trials(raw, events, {"left_hand": 1, "right_hand": 2})
    assert mi.shape == (2, cfg.N_CHANNELS, cfg.N_TIMES)
    assert baseline.shape == (2, cfg.N_CHANNELS, cfg.N_BASELINE_TIMES)
    assert list(codes) == [1, 2]
    np.testing.assert_allclose(mi[:, 0, 0], [500, 1500])
    np.testing.assert_allclose(baseline[:, 0, -1], [499, 1499])
    np.testing.assert_allclose(baseline[:, 0, 0], [500 - cfg.N_BASELINE_TIMES, 1500 - cfg.N_BASELINE_TIMES])


def test_trial_qc_reasons():
    rng = np.random.default_rng(0)
    good = rng.normal(scale=1e-5, size=(cfg.N_CHANNELS, cfg.N_TIMES))
    base = rng.normal(scale=1e-5, size=(cfg.N_CHANNELS, cfg.N_BASELINE_TIMES))
    assert trial_qc_reason(good, base) is None
    bad = good.copy()
    bad[0, 10] = np.nan
    assert trial_qc_reason(bad, base) == "non_finite_values"
    big = good.copy()
    big[3, 5] = 2e-3
    assert trial_qc_reason(big, base) == "amplitude_threshold_exceeded"
    flat = good.copy()
    flat[2] = 0.0
    assert trial_qc_reason(flat, base) == "flat_channel"
