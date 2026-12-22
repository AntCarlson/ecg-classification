import numpy as np
import pytest

from ecg.evaluate import macro_auroc, metrics_table, plot_pr_curves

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
