"""Metrics and plots shared by the baseline and the CNN."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from ecg.config import SEED, SUPERCLASSES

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


def bootstrap(
    labels: np.ndarray,
    scores: dict[str, np.ndarray],
    patients: np.ndarray,
    n_resamples: int = 2000,
    seed: int = SEED,
) -> dict[str, np.ndarray]:
    """Recompute the metrics on resampled data, to show how much they could vary.

    Whole patients are drawn with replacement, because records from one patient are not
    independent. Every model is scored on the same draws, so differences between models
    are paired. Returns, per model, an array (n_resamples, metric, class): metrics are
    AUROC and average precision, classes are SUPERCLASSES followed by their macro mean.

    This covers the choice of evaluation patients only. It does not cover variation from
    retraining, or the optimism from picking a model on the same data.
    """
    rng = np.random.default_rng(seed)
    _, patient_index = np.unique(patients, return_inverse=True)
    rows_of = [np.flatnonzero(patient_index == p) for p in range(patient_index.max() + 1)]
    results = {name: np.empty((n_resamples, 2, len(SUPERCLASSES) + 1)) for name in scores}

    done = 0
    while done < n_resamples:
        drawn = rng.integers(len(rows_of), size=len(rows_of))
        rows = np.concatenate([rows_of[p] for p in drawn])
        y = labels[rows]
        # Both metrics need positives and negatives of every class.
        if (y.min(axis=0) == y.max(axis=0)).any():
            continue
        for name, model_scores in scores.items():
            values = metrics_table(y, model_scores[rows])
            results[name][done] = values[["auroc", "average_precision"]].to_numpy().T
        done += 1
    return results


def interval(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """95% percentile interval over the resamples (the first axis)."""
    low, high = np.percentile(samples, [2.5, 97.5], axis=0)
    return low, high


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
