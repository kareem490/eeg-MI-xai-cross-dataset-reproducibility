"""Post-loading preprocessing applied identically to every dataset."""

from typing import Optional, Tuple

import mne
import numpy as np

from src import config as cfg


def harmonize_channels(raw: mne.io.BaseRaw) -> mne.io.BaseRaw:
    """Selects the 21-channel intersection in the configured order.

    Channel names are matched case-insensitively after stripping PhysioNet-style
    trailing dots. A missing channel raises instead of being interpolated.
    """
    available = raw.info["ch_names"]
    normalized = [ch.strip(".").upper() for ch in available]
    mapping = {}
    for channel in cfg.HARMONIZED_CHANNELS:
        if channel.upper() not in normalized:
            raise ValueError(f"Required channel {channel} missing. Available: {available}")
        original = available[normalized.index(channel.upper())]
        if original != channel:
            mapping[original] = channel
    if mapping:
        raw.rename_channels(mapping)
    raw.pick(cfg.HARMONIZED_CHANNELS)
    raw.reorder_channels(cfg.HARMONIZED_CHANNELS)
    if raw.info["ch_names"] != cfg.HARMONIZED_CHANNELS:
        raise AssertionError("Harmonized channel order does not match the harmonized montage.")
    return raw


def apply_car(raw: mne.io.BaseRaw) -> mne.io.BaseRaw:
    """Common-average reference over the retained channels."""
    raw.set_eeg_reference("average", projection=False, verbose=False)
    return raw


def apply_filtering(raw: mne.io.BaseRaw) -> mne.io.BaseRaw:
    """Zero-phase FIR band-pass at the configured passband."""
    raw.filter(l_freq=cfg.FILTER_L_FREQ, h_freq=cfg.FILTER_H_FREQ, method="fir", phase="zero", verbose=False)
    return raw


def apply_resampling(raw: mne.io.BaseRaw) -> mne.io.BaseRaw:
    """Downsamples to the common rate with MNE's anti-aliased resampler. Upsampling is refused."""
    sfreq = raw.info["sfreq"]
    if np.isclose(sfreq, cfg.SAMPLING_RATE):
        return raw
    if sfreq < cfg.SAMPLING_RATE:
        raise ValueError(f"Native sampling rate {sfreq} Hz is below the common rate {cfg.SAMPLING_RATE} Hz.")
    raw.resample(cfg.SAMPLING_RATE, verbose=False)
    return raw


def preprocess_raw(raw: mne.io.BaseRaw) -> mne.io.BaseRaw:
    """Channel harmonization, CAR, band-pass filtering and resampling, in that order."""
    raw = harmonize_channels(raw)
    raw = apply_car(raw)
    raw = apply_filtering(raw)
    raw = apply_resampling(raw)
    return raw


def epoch_trials(raw: mne.io.BaseRaw, events: np.ndarray, event_id: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cuts one [-1, 3) s epoch per event and splits it into baseline and MI segments.

    Using a single epoch guarantees that each MI segment and its baseline come from
    the same event even when MNE drops epochs at recording boundaries.

    Returns:
        mi: (n, C, N_TIMES) samples in [0, 3) s after MI onset.
        baseline: (n, C, N_BASELINE_TIMES) samples in [-1, 0) s.
        codes: (n,) event codes of the retained epochs.
    """
    sfreq = raw.info["sfreq"]
    epochs = mne.Epochs(
        raw,
        events,
        event_id=event_id,
        tmin=cfg.BASELINE_TMIN,
        tmax=cfg.EPOCH_TMAX - 1.0 / sfreq,
        baseline=None,
        preload=True,
        verbose=False,
    )
    data = epochs.get_data(copy=False)
    expected = cfg.N_BASELINE_TIMES + cfg.N_TIMES
    if data.shape[-1] != expected:
        raise AssertionError(f"Expected {expected} samples per epoch, got {data.shape[-1]}.")
    baseline = data[:, :, : cfg.N_BASELINE_TIMES]
    mi = data[:, :, cfg.N_BASELINE_TIMES :]
    return mi, baseline, epochs.events[:, -1]


def trial_qc_reason(mi: np.ndarray, baseline: np.ndarray) -> Optional[str]:
    """Returns the predefined data-integrity reason for rejecting a trial, or None."""
    if not (np.all(np.isfinite(mi)) and np.all(np.isfinite(baseline))):
        return "non_finite_values"
    ptp = np.concatenate([np.ptp(mi, axis=-1), np.ptp(baseline, axis=-1)])
    if np.any(ptp > cfg.QC_MAX_PTP):
        return "amplitude_threshold_exceeded"
    if np.any(ptp < cfg.QC_MIN_PTP):
        return "flat_channel"
    return None
