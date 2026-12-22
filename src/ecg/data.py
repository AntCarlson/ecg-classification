"""Load PTB-XL, cache it as NumPy arrays, and split it by the official folds.

Build the cache and print the class counts with: python -m ecg.data
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

from ecg import config
from ecg.labels import code_to_superclass, multi_hot

SPLIT_FOLDS = {
    "train": config.TRAIN_FOLDS,
    "val": config.VAL_FOLDS,
    "test": config.TEST_FOLDS,
}


@dataclass
class Dataset:
    """Records in matching order: row i of each field is the same ECG."""

    signals: np.ndarray  # (n, 12 leads, 1000 samples), float32, millivolts
    labels: np.ndarray  # (n, 5), 0/1, columns ordered as config.SUPERCLASSES
    meta: pd.DataFrame  # ecg_id, patient_id, strat_fold

    def split(self, name: str) -> "Dataset":
        """Return the "train", "val" or "test" part."""
        rows = np.flatnonzero(self.meta["strat_fold"].isin(SPLIT_FOLDS[name]))
        return Dataset(
            self.signals[rows],
            self.labels[rows],
            self.meta.iloc[rows].reset_index(drop=True),
        )


def load_metadata(ptbxl_dir: Path) -> tuple[pd.DataFrame, np.ndarray]:
    """Read the two CSV files and return (metadata, labels) for every record."""
    meta = pd.read_csv(ptbxl_dir / "ptbxl_database.csv")
    statements = pd.read_csv(ptbxl_dir / "scp_statements.csv", index_col=0)
    return meta, multi_hot(meta["scp_codes"], code_to_superclass(statements))


def read_signals(ptbxl_dir: Path, filenames: pd.Series) -> np.ndarray:
    """Read WFDB records into one (n, leads, samples) array."""
    signals = np.empty((len(filenames), config.N_LEADS, config.N_SAMPLES), np.float32)
    lead_names = None
    for i, filename in enumerate(filenames):
        # "uniform": one value per lead per time step.
        record = wfdb.read_record(str(ptbxl_dir / filename), layout="uniform")
        # Every record must have the same leads in the same order.
        names = [lead.name for lead in record.metadata.signals]
        lead_names = lead_names or names
        if names != lead_names or record.metadata.fs != config.SAMPLING_RATE:
            raise ValueError(f"unexpected leads or sampling rate in {filename}")
        signals[i] = record.signals.values.T  # channels first, as Conv1d expects
    if not np.isfinite(signals).all():
        raise ValueError("signals contain missing or infinite values")
    return signals


def build_cache(ptbxl_dir: Path, cache_dir: Path) -> None:
    """Convert the downloaded files to arrays, keeping only labelled records."""
    meta, labels = load_metadata(ptbxl_dir)
    # Records without a diagnostic superclass are unlabelled, not known negatives.
    keep = labels.any(axis=1)
    meta, labels = meta[keep], labels[keep]
    signals = read_signals(ptbxl_dir, meta["filename_lr"])

    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(cache_dir / "signals.npy", signals)
    np.save(cache_dir / "labels.npy", labels)
    # Written last: its presence means the cache is complete.
    meta[["ecg_id", "patient_id", "strat_fold"]].to_csv(cache_dir / "meta.csv", index=False)


def load_dataset(
    ptbxl_dir: Path = config.PTBXL_DIR,
    cache_dir: Path = config.CACHE_DIR,
    rebuild: bool = False,
) -> Dataset:
    """Load the cached arrays, building them first if needed."""
    if rebuild or not (cache_dir / "meta.csv").exists():
        (cache_dir / "meta.csv").unlink(missing_ok=True)
        build_cache(ptbxl_dir, cache_dir)
    return Dataset(
        np.load(cache_dir / "signals.npy"),
        np.load(cache_dir / "labels.npy"),
        pd.read_csv(cache_dir / "meta.csv"),
    )


def shared_patients(meta: pd.DataFrame) -> set:
    """Return patients that appear in more than one split. It should be empty."""
    if meta["patient_id"].isna().any():
        raise ValueError("records without patient_id cannot be checked for leakage")
    fold_to_split = {fold: name for name, folds in SPLIT_FOLDS.items() for fold in folds}
    splits_per_patient = meta["strat_fold"].map(fold_to_split).groupby(meta["patient_id"])
    counts = splits_per_patient.nunique()
    return set(counts[counts > 1].index)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rebuild", action="store_true", help="ignore the existing cache")
    data = load_dataset(rebuild=parser.parse_args().rebuild)

    counts = pd.DataFrame(
        {name: data.split(name).labels.sum(axis=0) for name in SPLIT_FOLDS},
        index=config.SUPERCLASSES,
    ).astype(int)
    counts["total"] = counts.sum(axis=1)
    print(counts.to_string())
    print("records:", {name: len(data.split(name).meta) for name in SPLIT_FOLDS},
          "total", len(data.meta))
    print("patients:", data.meta["patient_id"].nunique(),
          "| in more than one split:", len(shared_patients(data.meta)))


if __name__ == "__main__":
    main()
