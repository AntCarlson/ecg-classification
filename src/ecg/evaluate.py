"""Metrics and plots shared by the baseline and the CNN."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from ecg.config import SUPERCLASSES

matplotlib.use("Agg")  # draw to files; no window needed
import matplotlib.pyplot as plt


def metrics_table(labels: np.ndarray, scores: np.ndarray) -> pd.DataFrame:
    """Per-class AUROC and average precision, plus their unweighted ("macro") mean.

    `labels` and `scores` are (n, 5) with columns ordered as SUPERCLASSES.
    Average precision summarises the precision-recall curve. A random model scores the
    class's prevalence, so that is listed for comparison.
    """
    table = pd.DataFrame(
        {
            "auroc": roc_auc_score(labels, scores, average=None),
            "average_precision": average_precision_score(labels, scores, average=None),
            "prevalence": labels.mean(axis=0),
        },
        index=list(SUPERCLASSES),
    )
    table.loc["macro"] = table.mean()
    return table


def macro_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    return float(roc_auc_score(labels, scores, average="macro"))


def plot_pr_curves(labels: np.ndarray, scores: np.ndarray, path: Path, title: str) -> None:
    """One precision-recall panel per class, with the random-model level dashed."""
    figure, axes = plt.subplots(1, len(SUPERCLASSES), figsize=(17, 3.8), sharey=True)
    for i, (axis, name) in enumerate(zip(axes, SUPERCLASSES)):
        precision, recall, _ = precision_recall_curve(labels[:, i], scores[:, i])
        axis.plot(recall, precision, drawstyle="steps-post")
        axis.axhline(labels[:, i].mean(), linestyle="--", color="grey")
        axis.set(title=name, xlabel="Recall", xlim=(0, 1), ylim=(0, 1.02))
    axes[0].set_ylabel("Precision")
    figure.suptitle(title)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=120)
    plt.close(figure)
