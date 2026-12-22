"""Handcrafted features for the baseline model.

Each recording becomes one row of numbers: the same statistics for each of the 12 leads,
plus heart rate, rhythm irregularity and beat count for the whole recording.
"""

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt
from scipy.stats import kurtosis, skew

from ecg import config

LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")

# Removes slow baseline drift (below 0.5 Hz) and high-frequency noise (above 40 Hz).
CLEAN_BAND = (0.5, 40.0)
# Rough split into slow waves (T), middle, and sharp detail (QRS).
POWER_BANDS = {"low": (0.5, 4.0), "mid": (4.0, 15.0), "high": (15.0, 40.0)}
# The QRS complex, the sharp spike of each heartbeat, is strongest here.
QRS_BAND = (5.0, 15.0)

MIN_BEAT_GAP = 0.3  # seconds, which caps detection at 200 beats per minute
BATCH = 2000  # records filtered at a time, to limit memory use

FEATURE_NAMES = [
    f"{lead}_{stat}"
    for lead in LEADS
    for stat in ("std", "min", "max", "skew", "kurtosis", *(f"power_{b}" for b in POWER_BANDS))
] + ["heart_rate", "rr_irregularity", "beats_detected"]


def bandpass(signals: np.ndarray, band: tuple[float, float]) -> np.ndarray:
    """Butterworth band-pass along time, run forwards and backwards so peaks do not move."""
    sos = butter(3, band, btype="bandpass", fs=config.SAMPLING_RATE, output="sos")
    return sosfiltfilt(sos, signals, axis=-1)


def lead_features(signals: np.ndarray) -> np.ndarray:
    """(n, 12, samples) -> (n, 12 * 8) statistics of each cleaned lead."""
    clean = bandpass(signals, CLEAN_BAND)

    # A flat lead has no defined skew or kurtosis; treat both as 0.
    flat = clean.std(axis=-1) < 1e-6
    with np.errstate(invalid="ignore", divide="ignore"):
        shape = [np.where(flat, 0.0, f(clean, axis=-1)) for f in (skew, kurtosis)]

    spectrum = np.abs(np.fft.rfft(clean, axis=-1)) ** 2 / clean.shape[-1] ** 2
    freqs = np.fft.rfftfreq(clean.shape[-1], d=1 / config.SAMPLING_RATE)
    # Log scale, because power varies over several orders of magnitude.
    powers = [
        np.log(spectrum[..., (freqs >= low) & (freqs < high)].sum(axis=-1) + 1e-10)
        for low, high in POWER_BANDS.values()
    ]

    stats = [clean.std(axis=-1), clean.min(axis=-1), clean.max(axis=-1), *shape, *powers]
    return np.stack(stats, axis=-1).reshape(len(signals), -1)


def rhythm_features(signals: np.ndarray) -> np.ndarray:
    """(n, 12, samples) -> (n, 3): heart rate, interval irregularity and number of beats.

    With fewer than two beats there is no interval, so rate and irregularity are 0. The
    beat count tells the model that this 0 does not mean a perfectly regular rhythm.
    """
    # Combine all leads, so one bad or flat lead does not hide the beats.
    energy = (bandpass(signals, QRS_BAND) ** 2).mean(axis=1)
    energy = uniform_filter1d(energy, size=int(0.12 * config.SAMPLING_RATE), axis=-1)

    result = np.zeros((len(signals), 3))
    for i, trace in enumerate(energy):
        beats, _ = find_peaks(
            trace,
            distance=int(MIN_BEAT_GAP * config.SAMPLING_RATE),
            # Relative to this recording's own beats; 98th percentile ignores single spikes.
            height=0.3 * np.percentile(trace, 98),
        )
        result[i, 2] = len(beats)
        if len(beats) >= 2:
            intervals = np.diff(beats) / config.SAMPLING_RATE
            result[i, :2] = 60 / np.median(intervals), intervals.std() / intervals.mean()
    return result


def extract_features(signals: np.ndarray) -> np.ndarray:
    """(n, 12, samples) -> (n, len(FEATURE_NAMES)) feature matrix."""
    batches = []
    for start in range(0, len(signals), BATCH):
        batch = signals[start : start + BATCH].astype(np.float64)
        batches.append(np.hstack([lead_features(batch), rhythm_features(batch)]))
    return np.vstack(batches).astype(np.float32)
