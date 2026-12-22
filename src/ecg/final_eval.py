"""Score the frozen models, following the protocol in DECISIONS.md.

    python -m ecg.final_eval                  # dry run on fold 9
    python -m ecg.final_eval --final          # the one scoring run on fold 10
    python -m ecg.final_eval --final --rerun --reason "what was wrong"

Fold 10 is only touched with --final. Every fold-10 run is logged in
reports/fold10/runs.log, and each run writes to its own folder, so none is overwritten.
A fold-10 run also saves each record's predictions in the gitignored checkpoints/ folder
and logs that file's checksum.
"""

import argparse
import hashlib
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from ecg import config
from ecg.compare import compare
from ecg.data import load_dataset
from ecg.evaluate import metrics_table  # importing evaluate also selects the Agg backend
from ecg.features import extract_features
from ecg.model import ECGNet
from ecg.train import CHECKPOINT_DIR, SEEDS, predict

# The frozen models, copied from the protocol. A test checks they match DECISIONS.md.
FROZEN = {
    "baseline.joblib": "a38870f51858ba0c380af4fb9851827db87e644bf80c9729aa7388c99040ece3",
    "cnn_seed42.pt": "a981017c78823f90d8816993be4c42d0ad85b0515cc57c9f8bd55a2b6d8ba275",
    "cnn_seed43.pt": "eb69bc0149c01f80737a433fadbede338c8cc9a2d32a76469418175c547d98ee",
    "cnn_seed44.pt": "aa6253d4dccc717587da0c7cb0d99c14f54a7444e5a391a98e7f863769fc7421",
}
FOLD10_DIR = config.REPORTS_DIR / "fold10"
DRY_RUN_DIR = config.REPORTS_DIR / "fold9_dry_run"
# The fold-9 table already reported, which this script has to reproduce.
REFERENCE = config.REPORTS_DIR / "cnn_vs_baseline_val.csv"
ROUNDING = 5.1e-5  # the reference is stored with 4 decimals
AMPLITUDE_LIMIT = 5.0  # millivolts


# --- Guards -----------------------------------------------------------------------------

def verify_checksums(directory: Path, expected: dict[str, str]) -> None:
    """Refuse to go on unless every frozen model file is exactly the frozen one."""
    for name, checksum in expected.items():
        path = directory / name
        if not path.exists():
            raise SystemExit(f"Refusing to run: {path} is missing.")
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            raise SystemExit(f"Refusing to run: checksum of {name} differs from the protocol.")


def next_run_number(fold10_dir: Path, final: bool, rerun: bool, reason: str | None) -> int:
    """Decide whether fold 10 may be scored, and return the number of this run."""
    if not final:
        raise SystemExit("Refusing to score fold 10 without --final.")
    log = fold10_dir / "runs.log"
    logged = 0
    if log.exists():
        logged = sum(line.split("\t")[1] == "started" for line in log.read_text().splitlines())
    # Run folders count too, so deleting the log does not reset the guard.
    previous = max(logged, len(list(fold10_dir.glob("run*/"))))
    if previous and not (rerun and reason and reason.strip()):
        raise SystemExit(
            f"Refusing: fold 10 has already been scored {previous} time(s). "
            'A new run needs --rerun and --reason "...".'
        )
    return previous + 1


def append_log(fold10_dir: Path, event: str, run: int, detail: str) -> None:
    fold10_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    detail = " ".join(detail.split())  # keep each entry on one line
    with open(fold10_dir / "runs.log", "a") as file:
        file.write(f"{now}\t{event}\trun {run}\t{detail}\n")


# --- Error analysis ---------------------------------------------------------------------

def best_f1_thresholds(labels: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """For each class, the score threshold with the highest F1 (positive: score >= it)."""
    thresholds = []
    for c in range(labels.shape[1]):
        precision, recall, candidates = precision_recall_curve(labels[:, c], scores[:, c])
        precision, recall = precision[:-1], recall[:-1]  # the last point has no threshold
        f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
        thresholds.append(candidates[np.argmax(f1)])
    return np.array(thresholds)


def ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else np.nan


def class_metrics(labels, scores, thresholds) -> pd.DataFrame:
    """Per class (and macro): ranking metrics and metrics at the fixed threshold."""
    rows = []
    for c, name in enumerate(config.SUPERCLASSES):
        y, predicted = labels[:, c].astype(bool), scores[:, c] >= thresholds[c]
        tp, fp = int((y & predicted).sum()), int((~y & predicted).sum())
        fn, tn = int((y & ~predicted).sum()), int((~y & ~predicted).sum())
        both = 0 < y.sum() < len(y)  # AUROC and AP need positives and negatives
        rows.append({
            "class": name, "records": len(y), "positives": int(y.sum()),
            "auroc": roc_auc_score(y, scores[:, c]) if both else np.nan,
            "average_precision": average_precision_score(y, scores[:, c]) if both else np.nan,
            "sensitivity": ratio(tp, tp + fn), "specificity": ratio(tn, tn + fp),
            "precision": ratio(tp, tp + fp), "f1": ratio(2 * tp, 2 * tp + fp + fn),
        })
    table = pd.DataFrame(rows)
    macro = table.drop(columns=["class", "positives"]).mean(skipna=False)
    macro_row = {"class": "macro", "positives": int(labels.sum()), **macro.to_dict()}
    return pd.concat([table, pd.DataFrame([macro_row])], ignore_index=True)


def subgroups(labels: np.ndarray, amplitude: np.ndarray) -> dict[str, np.ndarray]:
    """The record groups named in the protocol, as boolean masks."""
    n_labels = labels.sum(axis=1)
    return {
        "all": np.ones(len(labels), bool),
        "one label": n_labels == 1,
        "several labels": n_labels > 1,
        "amplitude <= 5 mV": amplitude <= AMPLITUDE_LIMIT,
        "amplitude > 5 mV": amplitude > AMPLITUDE_LIMIT,
    }


def error_labels(labels, scores, thresholds) -> pd.DataFrame:
    """For missed and false-positive records: how many carry each of the other labels."""
    rows = []
    for c, name in enumerate(config.SUPERCLASSES):
        y, predicted = labels[:, c].astype(bool), scores[:, c] >= thresholds[c]
        for error, mask in (("missed", y & ~predicted), ("false positive", ~y & predicted)):
            others = np.delete(labels[mask], c, axis=1)
            row = {"class": name, "error": error, "records": int(mask.sum())}
            for i, other in enumerate(config.SUPERCLASSES):
                row[f"with_{other}"] = int(labels[mask, i].sum()) if i != c else np.nan
            row["with_no_other"] = int((others.sum(axis=1) == 0).sum())
            rows.append(row)
    return pd.DataFrame(rows)


# --- Scoring ----------------------------------------------------------------------------

def score_models(signals: np.ndarray, checkpoint_dir: Path) -> dict[str, np.ndarray]:
    """Probabilities from the gradient boosting model and each CNN seed."""
    baseline = joblib.load(checkpoint_dir / "baseline.joblib")
    scores = {"gbm": baseline.predict_proba(extract_features(signals))}
    for seed in SEEDS:
        model = ECGNet(torch.zeros(config.N_LEADS), torch.ones(config.N_LEADS))
        # The saved weights include the training folds' normalisation statistics.
        model.load_state_dict(torch.load(checkpoint_dir / f"cnn_seed{seed}.pt", weights_only=True))
        scores[f"cnn_seed{seed}"] = predict(model, torch.from_numpy(signals), "cpu")
    return scores


def mismatches(table: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Every number that differs from the reported one by more than rounding."""
    merged = reference.merge(table, on=["metric", "class"], suffixes=("_reported", "_now"))
    if len(merged) != len(reference):
        raise SystemExit("Refusing: the result table does not have the reported rows.")
    found = []
    for column in reference.columns.drop(["metric", "class"]):
        difference = (merged[f"{column}_now"] - merged[f"{column}_reported"]).abs()
        for _, row in merged[~(difference <= ROUNDING)].iterrows():
            found.append((row["metric"], row["class"], column,
                          row[f"{column}_reported"], row[f"{column}_now"]))
    return pd.DataFrame(found, columns=["metric", "class", "column", "reported", "now"])


# --- Figures (presentation only; no number or choice depends on them) --------------------

GRID = np.linspace(0, 1, 1001)  # common x values, so that curves can be averaged


def roc_on_grid(y: np.ndarray, score: np.ndarray) -> np.ndarray:
    """True positive rate at each false positive rate in GRID."""
    fpr, tpr, _ = roc_curve(y, score, drop_intermediate=False)
    return np.interp(GRID, fpr, tpr)


def pr_on_grid(y: np.ndarray, score: np.ndarray) -> np.ndarray:
    """Precision at each recall in GRID, as a step curve (like average precision)."""
    precision, recall, _ = precision_recall_curve(y, score)
    precision, recall = precision[::-1], recall[::-1]  # recall now increases
    return precision[np.searchsorted(recall, GRID, side="left")]


def mean_curves(labels: np.ndarray, scores: np.ndarray, curve) -> np.ndarray:
    """(6, len(GRID)): one curve per class, then their mean as the macro curve."""
    curves = np.array([curve(labels[:, c], scores[:, c]) for c in range(labels.shape[1])])
    return np.vstack([curves, curves.mean(axis=0)])


def plot_curves(labels, scores: dict, out_dir: Path, title: str) -> None:
    """ROC and precision-recall figures: a panel per class and macro, CNN against GBM.

    The CNN line is the mean curve of the three seeds (not an ensemble), shaded from the
    lowest to the highest seed. Macro curves average the five class curves point by point.
    """
    kinds = (
        ("roc.png", roc_on_grid, "ROC", "False positive rate", "True positive rate"),
        ("precision_recall.png", pr_on_grid, "Precision-recall", "Recall", "Precision"),
    )
    for filename, curve, kind, x_name, y_name in kinds:
        gbm = mean_curves(labels, scores["gbm"], curve)
        seeds = np.array([mean_curves(labels, scores[f"cnn_seed{s}"], curve) for s in SEEDS])

        figure, axes = plt.subplots(2, 3, figsize=(12, 8), sharex=True, sharey=True)
        for c, (axis, name) in enumerate(zip(axes.flat, (*config.SUPERCLASSES, "macro"))):
            axis.plot(GRID, gbm[c], color="C0", label="gradient boosting")
            axis.plot(GRID, seeds[:, c].mean(axis=0), color="C1", label="CNN (mean of 3 seeds)")
            axis.fill_between(GRID, seeds[:, c].min(axis=0), seeds[:, c].max(axis=0),
                              color="C1", alpha=0.3, linewidth=0)
            # The level a random model would reach.
            if curve is roc_on_grid:
                axis.plot([0, 1], [0, 1], linestyle="--", color="grey")
            else:
                prevalence = labels.mean() if name == "macro" else labels[:, c].mean()
                axis.axhline(prevalence, linestyle="--", color="grey")
            axis.set(title=name, xlim=(0, 1), ylim=(0, 1.02))
        axes[0, 0].legend(loc="lower right" if curve is roc_on_grid else "lower left")
        figure.supxlabel(x_name)
        figure.supylabel(y_name)
        figure.suptitle(f"{kind}: {title}")
        figure.tight_layout()
        figure.savefig(out_dir / filename, dpi=120)
        plt.close(figure)


def save_predictions(path: Path, split, scores: dict) -> str:
    """Store every record's probabilities from all four models; return the checksum."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as file:  # "x": never overwrite an earlier run's file
        np.savez(file, ecg_id=split.meta["ecg_id"].to_numpy(), **scores)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate_split(split, scores: dict, thresholds: dict, out_dir: Path, title: str,
                   n_resamples: int) -> pd.DataFrame:
    """Write every output in the protocol for one split and return the main table."""
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = split.labels
    cnn = [scores[f"cnn_seed{seed}"] for seed in SEEDS]
    main_table = compare(labels, cnn, scores["gbm"], split.meta["patient_id"].to_numpy(),
                         n_resamples)
    prevalence = metrics_table(labels, scores["gbm"])["prevalence"]
    main_table["prevalence"] = main_table["class"].map(prevalence)
    main_table.round(4).to_csv(out_dir / "metrics.csv", index=False)

    amplitude = np.abs(split.signals).max(axis=(1, 2))
    by_group, errors = [], []
    for model, values in scores.items():
        for group, mask in subgroups(labels, amplitude).items():
            table = class_metrics(labels[mask], values[mask], thresholds[model])
            by_group.append(table.assign(model=model, subgroup=group))
        errors.append(error_labels(labels, values, thresholds[model]).assign(model=model))
    for name, tables in (("per_model_and_subgroup.csv", by_group), ("error_labels.csv", errors)):
        table = pd.concat(tables, ignore_index=True)
        front = [c for c in ("model", "subgroup") if c in table]
        table = table[front + [c for c in table if c not in front]]
        table.round(4).to_csv(out_dir / name, index=False)

    pd.DataFrame(thresholds, index=list(config.SUPERCLASSES)).to_csv(
        out_dir / "thresholds_from_fold9.csv", index_label="class")
    plot_curves(labels, scores, out_dir, title)
    return main_table


def run(data, *, final: bool, rerun: bool = False, reason: str | None = None,
        checkpoint_dir: Path = CHECKPOINT_DIR, expected: dict = FROZEN,
        fold10_dir: Path = FOLD10_DIR, dry_run_dir: Path = DRY_RUN_DIR,
        reference: Path | None = REFERENCE, score=score_models,
        code_version: str = "unknown", n_resamples: int = 2000):
    """The whole procedure. Returns (output folder, main table, mismatches or None)."""
    # Before anything is loaded or scored.
    verify_checksums(checkpoint_dir, expected)
    number = next_run_number(fold10_dir, final, rerun, reason) if final else None

    # Fold 9 comes first in both modes: it gives the thresholds and proves that the
    # models and the code still produce the reported numbers.
    val = data.split("val")
    val_scores = score(val.signals, checkpoint_dir)
    thresholds = {m: best_f1_thresholds(val.labels, s) for m, s in val_scores.items()}
    # Not inside run{number}/: a folder of that name means fold 10 has been scored.
    val_out = dry_run_dir if not final else fold10_dir / f"fold9_check_run{number}"
    table = evaluate_split(val, val_scores, thresholds, val_out, "fold 9 (dry run)", n_resamples)
    wrong = None
    if reference is not None:
        wrong = mismatches(table, pd.read_csv(reference))
    if not final:
        return val_out, table, wrong
    if wrong is not None and len(wrong) and not rerun:
        raise SystemExit(f"Refusing: fold 9 is not reproduced.\n{wrong.to_string(index=False)}")

    # From here on fold 10 counts as used, even if something below fails.
    append_log(fold10_dir, "started", number,
               f"code {code_version}; reason: {reason or 'first run, per protocol'}")
    test = data.split("test")
    out_dir = fold10_dir / f"run{number}"
    test_scores = score(test.signals, checkpoint_dir)
    # Saved before the metrics, so they survive a failure in the metric code.
    predictions = checkpoint_dir / "final_eval" / f"fold10_run{number}_predictions.npz"
    checksum = save_predictions(predictions, test, test_scores)
    append_log(fold10_dir, "predictions", number, f"{predictions.name} sha256 {checksum}")
    table = evaluate_split(test, test_scores, thresholds, out_dir,
                           f"fold 10 (run {number})", n_resamples)
    append_log(fold10_dir, "completed", number, f"outputs in {out_dir.name}")
    return out_dir, table, wrong


def git_version() -> tuple[str, bool]:
    """Current commit, and whether the code differs from it."""
    def git(*args):
        return subprocess.run(["git", "-C", str(config.REPO_ROOT), *args], check=True,
                              capture_output=True, text=True).stdout.strip()

    return git("rev-parse", "--short", "HEAD"), bool(git("status", "--porcelain", "--", "src"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--final", action="store_true", help="score fold 10")
    parser.add_argument("--rerun", action="store_true", help="allow another fold-10 run")
    parser.add_argument("--reason", help="why fold 10 is being scored again")
    args = parser.parse_args()

    commit, uncommitted = git_version()
    if args.final and uncommitted:
        raise SystemExit("Refusing: commit the code in src/ before a fold-10 run.")

    out_dir, table, wrong = run(load_dataset(), final=args.final, rerun=args.rerun,
                                reason=args.reason, code_version=commit)
    shown = ["metric", "class", "cnn_mean", "cnn_std", "cnn_low", "cnn_high", "gbm",
             "gbm_low", "gbm_high", "difference", "difference_low", "difference_high"]
    print(table[shown].round(3).to_string(index=False))
    if wrong is not None:
        compared = len(table) * (len(pd.read_csv(REFERENCE).columns) - 2)
        print(f"\nFold-9 check against {REFERENCE.name}: {compared - len(wrong)} of "
              f"{compared} numbers match.")
        if len(wrong):
            print(wrong.to_string(index=False))
    print(f"\nOutputs in {out_dir.relative_to(config.REPO_ROOT)}/")


if __name__ == "__main__":
    main()
