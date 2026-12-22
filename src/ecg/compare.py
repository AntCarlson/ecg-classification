"""Compare the CNN with the gradient boosting baseline on the same fold-9 records.

Run after ecg.baseline and ecg.train:  python -m ecg.compare

CNN values are the mean over seeds (not an ensemble). In each bootstrap resample the
metric is computed for every seed and averaged, and the baseline is scored on the same
resample, so the differences are paired.
"""

import joblib
import numpy as np
import pandas as pd

from ecg import config
from ecg.baseline import MODEL_PATH
from ecg.data import load_dataset
from ecg.evaluate import bootstrap, interval, metrics_table, plot_pr_curves
from ecg.features import extract_features
from ecg.train import CHECKPOINT_DIR, SEEDS

METRICS = ("auroc", "average_precision")


def compare(labels, cnn_scores: list, gbm_scores, patients, n_resamples: int = 2000):
    """Return one row per metric and class, for CNN, baseline and their difference."""
    scores = {"gbm": gbm_scores} | {f"cnn{i}": s for i, s in enumerate(cnn_scores)}
    samples = bootstrap(labels, scores, patients, n_resamples)
    cnn_samples = np.mean([samples[f"cnn{i}"] for i in range(len(cnn_scores))], axis=0)
    intervals = {
        "cnn": interval(cnn_samples),
        "gbm": interval(samples["gbm"]),
        "difference": interval(cnn_samples - samples["gbm"]),
    }

    per_seed = [metrics_table(labels, s) for s in cnn_scores]
    gbm = metrics_table(labels, gbm_scores)
    rows = []
    for m, metric in enumerate(METRICS):
        for c, label in enumerate(gbm.index):
            values = np.array([table.loc[label, metric] for table in per_seed])
            row = {"metric": metric, "class": label,
                   "cnn_mean": values.mean(), "cnn_std": values.std(ddof=1),
                   "gbm": gbm.loc[label, metric],
                   "difference": values.mean() - gbm.loc[label, metric]}
            for name, (low, high) in intervals.items():
                row[f"{name}_low"], row[f"{name}_high"] = low[m, c], high[m, c]
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    val = load_dataset().split("val")
    cnn_scores = [np.load(CHECKPOINT_DIR / f"cnn_val_scores_seed{s}.npy") for s in SEEDS]
    gbm_scores = joblib.load(MODEL_PATH).predict_proba(extract_features(val.signals))

    table = compare(val.labels, cnn_scores, gbm_scores, val.meta["patient_id"].to_numpy())
    print(table.round(3).to_string(index=False))
    table.round(4).to_csv(config.REPORTS_DIR / "cnn_vs_baseline_val.csv", index=False)
    plot_pr_curves(
        val.labels, cnn_scores[0], config.REPORTS_DIR / "cnn_val_pr.png",
        f"CNN (seed {SEEDS[0]}): precision-recall on validation fold 9",
    )


if __name__ == "__main__":
    main()
