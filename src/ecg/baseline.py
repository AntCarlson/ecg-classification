"""Train the baseline: handcrafted features and one classifier per superclass.

Run with: python -m ecg.baseline

Candidates are trained on folds 1-8 and compared by macro AUROC on fold 9.
Fold 10 is not used here; it is kept for the final comparison with the CNN.
"""

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ecg import config
from ecg.data import load_dataset
from ecg.evaluate import macro_auroc, metrics_table, plot_pr_curves
from ecg.features import extract_features

MODEL_PATH = config.REPO_ROOT / "checkpoints" / "baseline.joblib"  # gitignored


def candidates() -> dict:
    """A deliberately small set of settings for each of the two model types."""
    models = {}
    for alpha in (100, 10, 1):  # L2 regularisation strength; larger is stronger
        models[f"logistic regression, alpha={alpha}"] = make_pipeline(
            StandardScaler(), LogisticRegression(alpha=alpha, max_iter=5000)
        )
    for learning_rate, iterations in ((0.1, 100), (0.05, 300), (0.05, 600)):
        models[f"gradient boosting, rate={learning_rate}, trees={iterations}"] = (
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


def main() -> None:
    data = load_dataset()
    train, val = data.split("train"), data.split("val")
    print("Extracting features...")
    x_train, x_val = extract_features(train.signals), extract_features(val.signals)
    y_train, y_val = train.labels.astype(int), val.labels.astype(int)

    results = []
    for name, model in candidates().items():
        model.fit(x_train, y_train)
        scores = model.predict_proba(x_val)
        results.append((macro_auroc(y_val, scores), name, model, scores))
        print(f"  {name}: validation macro AUROC {results[-1][0]:.4f}", flush=True)

    _, name, model, scores = max(results, key=lambda result: result[0])
    table = metrics_table(y_val, scores)
    print(f"\nBest: {name}\n{table.round(3).to_string()}")

    config.REPORTS_DIR.mkdir(exist_ok=True)
    table.round(4).to_csv(config.REPORTS_DIR / "baseline_val_metrics.csv")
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
