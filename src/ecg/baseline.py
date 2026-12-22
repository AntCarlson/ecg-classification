"""Train the baseline: handcrafted features and one classifier per superclass.

Run with: python -m ecg.baseline

Candidates are trained on folds 1-8 and compared by macro AUROC on fold 9.
Fold 10 is not used here; it is kept for the final comparison with the CNN.
The best model of each type is reported with 95% bootstrap intervals.
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ecg import config
from ecg.data import load_dataset
from ecg.evaluate import bootstrap, interval, macro_auroc, metrics_table, plot_pr_curves
from ecg.features import extract_features

MODEL_PATH = config.REPO_ROOT / "checkpoints" / "baseline.joblib"  # gitignored
LOGISTIC, BOOSTING = "logistic regression", "gradient boosting"


def candidates() -> dict:
    """A deliberately small set of settings for each of the two model types."""
    models = {}
    for alpha in (100, 10, 1):  # L2 regularisation strength; larger is stronger
        models[f"{LOGISTIC}, alpha={alpha}"] = make_pipeline(
            StandardScaler(), LogisticRegression(alpha=alpha, max_iter=5000)
        )
    for learning_rate, iterations in ((0.1, 100), (0.05, 300), (0.05, 600)):
        models[f"{BOOSTING}, rate={learning_rate}, trees={iterations}"] = (
            HistGradientBoostingClassifier(
                learning_rate=learning_rate,
                max_iter=iterations,
                # Built-in early stopping would split the training data at random,
                # ignoring patients, so it is off.
                early_stopping=False,
                random_state=config.SEED,
            )
        )
    # One independent yes/no classifier per class, because labels can co-occur.
    return {name: OneVsRestClassifier(model) for name, model in models.items()}


def interval_tables(y, scores: dict, patients) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Metrics with intervals for both model types, and for the difference between them."""
    samples = bootstrap(y, scores, patients)
    metric_names = ("auroc", "average_precision")

    rows, differences = [], []
    for family, family_scores in scores.items():
        point = metrics_table(y, family_scores)
        low, high = interval(samples[family])
        for m, metric in enumerate(metric_names):
            for c, label in enumerate(point.index):
                rows.append((family, metric, label, point.loc[label, metric], low[m, c], high[m, c]))

    difference = metrics_table(y, scores[BOOSTING]) - metrics_table(y, scores[LOGISTIC])
    low, high = interval(samples[BOOSTING] - samples[LOGISTIC])
    for m, metric in enumerate(metric_names):
        for c, label in enumerate(difference.index):
            differences.append((metric, label, difference.loc[label, metric], low[m, c], high[m, c]))

    return (
        pd.DataFrame(rows, columns=["model", "metric", "class", "value", "low", "high"]),
        pd.DataFrame(differences, columns=["metric", "class", "difference", "low", "high"]),
    )


def main() -> None:
    data = load_dataset()
    train, val = data.split("train"), data.split("val")
    print("Extracting features...")
    x_train, x_val = extract_features(train.signals), extract_features(val.signals)
    y_train, y_val = train.labels.astype(int), val.labels.astype(int)

    results = []
    for name, model in candidates().items():
        model.fit(x_train, y_train)  # folds 1-8 only, including any scaler
        scores = model.predict_proba(x_val)
        results.append((macro_auroc(y_val, scores), name, model, scores))
        print(f"  {name}: validation macro AUROC {results[-1][0]:.4f}", flush=True)

    best = {}  # best (score, name, model, scores) of each model type
    for family in (LOGISTIC, BOOSTING):
        best[family] = max((r for r in results if r[1].startswith(family)), key=lambda r: r[0])
        print(f"\nBest {family}: {best[family][1]}")
    _, name, model, scores = max(best.values(), key=lambda r: r[0])

    print("\nBootstrapping confidence intervals...", flush=True)
    intervals, differences = interval_tables(
        y_val, {family: r[3] for family, r in best.items()}, val.meta["patient_id"].to_numpy()
    )
    print(intervals.round(3).to_string(index=False))
    print(f"\n{BOOSTING} minus {LOGISTIC}:\n{differences.round(3).to_string(index=False)}")

    config.REPORTS_DIR.mkdir(exist_ok=True)
    intervals.round(4).to_csv(config.REPORTS_DIR / "baseline_val_metrics.csv", index=False)
    differences.round(4).to_csv(config.REPORTS_DIR / "baseline_val_difference.csv", index=False)
    with open(config.REPORTS_DIR / "baseline_val_candidates.csv", "w") as file:
        file.write("model,val_macro_auroc\n")
        file.writelines(f'"{n}",{score:.4f}\n' for score, n, _, _ in results)
    plot_pr_curves(
        y_val, scores, config.REPORTS_DIR / "baseline_val_pr.png",
        "Baseline: precision-recall on validation fold 9",
    )
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)


if __name__ == "__main__":
    main()
