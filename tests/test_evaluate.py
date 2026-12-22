import numpy as np
import pytest

from ecg.evaluate import bootstrap, interval, macro_auroc, metrics_table, plot_pr_curves

LABELS = np.array(
    [[1, 0, 1, 0, 1], [0, 1, 0, 1, 0], [1, 0, 0, 1, 1], [0, 1, 1, 0, 0]]
)


def test_perfect_and_reversed_scores():
    assert macro_auroc(LABELS, LABELS.astype(float)) == 1.0
    assert macro_auroc(LABELS, 1.0 - LABELS) == 0.0


def test_table_has_each_class_and_the_macro_mean():
    table = metrics_table(LABELS, LABELS.astype(float))
    assert table.index.tolist() == ["NORM", "MI", "STTC", "CD", "HYP", "macro"]
    assert table.loc["macro", "average_precision"] == pytest.approx(1.0)
    assert table.loc["NORM", "prevalence"] == 0.5


def test_pr_plot_is_written(tmp_path):
    plot_pr_curves(LABELS, LABELS.astype(float), tmp_path / "pr.png", "test")
    assert (tmp_path / "pr.png").stat().st_size > 0


def test_bootstrap_is_paired_and_its_interval_covers_the_estimate():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, size=(200, 5))
    scores = labels + rng.normal(size=(200, 5))
    patients = np.repeat(np.arange(100), 2)  # two records per patient
    samples = bootstrap(labels, {"a": scores, "b": scores.copy()}, patients, n_resamples=200)

    assert samples["a"].shape == (200, 2, 6)
    np.testing.assert_array_equal(samples["a"], samples["b"])  # same draws for both
    low, high = interval(samples["a"])
    assert low[0, -1] < macro_auroc(labels, scores) < high[0, -1]
