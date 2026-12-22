"""Report how often heartbeat detection fails, and the detected heart rates.

Run with: python -m ecg.quality

Uses the signals only: no labels and no model, so nothing here is tuned or evaluated.
"""

import numpy as np
import pandas as pd

from ecg import config
from ecg.data import load_dataset
from ecg.features import BATCH, rhythm_features

PLAUSIBLE_BPM = (30, 200)


def main() -> None:
    data = load_dataset()
    rhythm = np.vstack(
        [
            rhythm_features(data.signals[i : i + BATCH].astype(np.float64))
            for i in range(0, len(data.meta), BATCH)
        ]
    )
    rate, beats = rhythm[:, 0], rhythm[:, 2]
    folds = data.meta["strat_fold"].to_numpy()

    table = pd.DataFrame({"fold": folds, "failed": beats < 2})
    table = table.groupby("fold")["failed"].agg(records="size", failed="sum")
    print("Failed detection (fewer than 2 beats):")
    print(table.to_string())
    config.REPORTS_DIR.mkdir(exist_ok=True)
    table.to_csv(config.REPORTS_DIR / "beat_detection.csv")

    train = np.isin(folds, config.TRAIN_FOLDS)
    detected = rate[train & (beats >= 2)]
    low, high = PLAUSIBLE_BPM
    percentiles = [0, 1, 5, 25, 50, 75, 95, 99, 100]
    print(f"\nHeart rate on folds 1-8, {len(detected)} records with 2 or more beats:")
    for p, value in zip(percentiles, np.percentile(detected, percentiles)):
        print(f"  {p:>3}th percentile: {value:6.1f}")
    print("  counts per range:")
    edges = [0, 30, 40, 60, 80, 100, 120, 150, 200, np.inf]
    counts, _ = np.histogram(detected, edges)
    for start, end, count in zip(edges, edges[1:], counts):
        print(f"  {start:>3} to {end:<4}: {count}")
    print(
        f"  below {low}: {(detected < low).sum()}, above {high}: {(detected > high).sum()}, "
        f"failed detection: {(train & (beats < 2)).sum()}"
    )

    failed = np.flatnonzero(beats < 2)
    print("\nRecords with failed detection:")
    for i in failed:
        largest = np.abs(data.signals[i]).max()
        print(f"  ecg_id {data.meta['ecg_id'][i]}, fold {folds[i]}, beats {int(beats[i])}, "
              f"largest value {largest:.2f} mV")


if __name__ == "__main__":
    main()
