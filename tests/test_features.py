import numpy as np

from ecg.features import FEATURE_NAMES, extract_features

TIME = np.arange(1000) / 100  # 10 seconds at 100 Hz


def feature(row, name):
    return row[FEATURE_NAMES.index(name)]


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
