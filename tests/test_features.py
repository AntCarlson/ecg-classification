import numpy as np
from scipy.stats import kurtosis, skew

from ecg.features import (
    CLEAN_BAND,
    FEATURE_NAMES,
    LEADS,
    POWER_BANDS,
    bandpass,
    extract_features,
)

TIME = np.arange(1000) / 100  # 10 seconds at 100 Hz


def feature(row, name):
    return row[FEATURE_NAMES.index(name)]


def spike_row(beat_samples):
    """Features of a recording with a spike in every lead at the given samples."""
    spikes = np.zeros(1000)
    spikes[list(beat_samples)] = 1.0
    return extract_features(np.tile(spikes, (1, 12, 1)))[0]


def test_one_beat_per_second_is_60_bpm():
    row = spike_row(range(50, 1000, 100))
    assert abs(feature(row, "heart_rate") - 60) < 1
    assert feature(row, "beats_detected") == 10
    assert feature(row, "rr_irregularity") < 0.02


def test_irregular_spacing_gives_higher_irregularity_than_regular():
    regular = spike_row(range(50, 1000, 100))
    irregular = spike_row([50, 110, 260, 320, 470, 540, 700, 760, 920])
    assert feature(irregular, "rr_irregularity") > feature(regular, "rr_irregularity") + 0.2


def test_failed_detection_is_told_apart_from_a_regular_rhythm():
    row = spike_row([500])  # a single beat gives no interval
    assert feature(row, "heart_rate") == 0
    assert feature(row, "rr_irregularity") == 0
    assert feature(row, "beats_detected") == 1


def test_feature_names_match_the_columns():
    """Recompute each named statistic on its own and compare it with that column."""
    signals = np.random.default_rng(0).gamma(2.0, size=(2, 12, 1000))
    signals *= np.arange(1, 13)[None, :, None]  # makes the leads distinguishable
    features = extract_features(signals)
    assert features.shape == (2, len(FEATURE_NAMES))
    assert len(set(FEATURE_NAMES)) == len(FEATURE_NAMES) == 12 * 8 + 3
    assert FEATURE_NAMES[-3:] == ["heart_rate", "rr_irregularity", "beats_detected"]

    freqs = np.fft.rfftfreq(1000, d=0.01)
    for record in range(2):
        for lead, name in enumerate(LEADS):
            clean = bandpass(signals[record, lead].astype(np.float32).astype(float), CLEAN_BAND)
            expected = {
                "std": clean.std(),
                "min": clean.min(),
                "max": clean.max(),
                "skew": skew(clean),
                "kurtosis": kurtosis(clean),
            }
            spectrum = np.abs(np.fft.rfft(clean)) ** 2 / 1000**2
            for band, (low, high) in POWER_BANDS.items():
                power = spectrum[(freqs >= low) & (freqs < high)].sum()
                expected[f"power_{band}"] = np.log(power + 1e-10)
            for stat, value in expected.items():
                column = features[record, FEATURE_NAMES.index(f"{name}_{stat}")]
                np.testing.assert_allclose(column, value, rtol=1e-4, err_msg=f"{name}_{stat}")


def test_shape_and_flat_leads_give_finite_values():
    features = extract_features(np.zeros((3, 12, 1000), np.float32))
    assert features.shape == (3, len(FEATURE_NAMES))
    assert np.isfinite(features).all()


def test_band_power_picks_up_the_right_frequency():
    signals = np.tile(np.sin(2 * np.pi * 8 * TIME), (1, 12, 1))  # 8 Hz is in "mid"
    row = extract_features(signals)[0]
    assert feature(row, "II_power_mid") > feature(row, "II_power_low") + 3
    assert feature(row, "II_power_mid") > feature(row, "II_power_high") + 3


def test_heart_rate_of_regular_beats():
    spikes = np.zeros(1000)
    spikes[40::80] = 1.0  # one beat every 0.8 s, which is 75 per minute
    signals = np.tile(spikes, (1, 12, 1))
    signals[:, 3] = 0  # one dead lead must not matter
    row = extract_features(signals)[0]
    assert abs(feature(row, "heart_rate") - 75) < 1
    assert feature(row, "rr_irregularity") < 0.02
