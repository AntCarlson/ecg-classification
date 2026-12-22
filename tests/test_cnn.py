from types import SimpleNamespace

import numpy as np
import torch

from ecg.compare import compare
from ecg.model import ECGNet
from ecg.train import fit, lead_statistics


def tiny_split(n=32, seed=0):
    rng = np.random.default_rng(seed)
    # The bits of 0..31, so every class has both positives and negatives.
    labels = (np.arange(n)[:, None] >> np.arange(5) & 1).astype(np.float32)
    return SimpleNamespace(
        signals=rng.normal(size=(n, 12, 1000)).astype(np.float32), labels=labels
    )


def test_output_shape_and_model_stays_small():
    model = ECGNet(torch.zeros(12), torch.ones(12))
    assert model(torch.zeros(2, 12, 1000)).shape == (2, 5)
    assert sum(p.numel() for p in model.parameters()) < 500_000


def test_lead_statistics_are_per_lead():
    signals = np.random.default_rng(0).normal(size=(20, 12, 100)).astype(np.float32)
    signals[:, 3] = signals[:, 3] * 5 + 2
    mean, std = lead_statistics(signals)
    assert abs(mean[3] - 2) < 0.5 and abs(std[3] - 5) < 0.5
    assert abs(std[0] - 1) < 0.1


def test_same_seed_gives_same_scores():
    train, val = tiny_split(seed=0), tiny_split(seed=1)
    first = fit(train, val, seed=1, device="cpu", max_epochs=2)[1]
    second = fit(train, val, seed=1, device="cpu", max_epochs=2)[1]
    np.testing.assert_array_equal(first, second)


def test_compare_pairs_the_models():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, size=(100, 5))
    scores = labels + rng.normal(size=(100, 5))
    table = compare(labels, [scores, scores], scores, np.arange(100), n_resamples=50)
    assert len(table) == 12
    for column in ("difference", "difference_low", "difference_high", "cnn_std"):
        np.testing.assert_allclose(table[column], 0, atol=1e-12)
