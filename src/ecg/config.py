"""Settings shared by the whole project."""

from pathlib import Path

# Assumes an editable install (pip install -e .), so this file stays inside the repo.
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"  # gitignored
REPORTS_DIR = REPO_ROOT / "reports"
PTBXL_DIR = DATA_DIR / "ptb-xl"  # downloaded files
CACHE_DIR = DATA_DIR / "processed"  # arrays built from them

# The 100 Hz version: 12 leads, 10 seconds.
SAMPLING_RATE = 100
N_LEADS = 12
N_SAMPLES = 10 * SAMPLING_RATE

# One seed for everything, so runs can be repeated.
SEED = 42

# Order of the label columns. Every label and prediction array uses this order.
SUPERCLASSES = ("NORM", "MI", "STTC", "CD", "HYP")

# The official patient-wise folds from PTB-XL's strat_fold column.
TRAIN_FOLDS = (1, 2, 3, 4, 5, 6, 7, 8)
VAL_FOLDS = (9,)
TEST_FOLDS = (10,)
