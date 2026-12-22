"""Checks on the real PTB-XL files. Skipped where they are not downloaded, such as CI."""

import pytest

from ecg import config
from ecg.data import load_metadata, shared_patients

pytestmark = pytest.mark.skipif(
    not (config.PTBXL_DIR / "ptbxl_database.csv").exists(),
    reason="PTB-XL not downloaded (python -m ecg.download)",
)

# From the PTB-XL 1.0.3 page on PhysioNet.
PUBLISHED_COUNTS = {"NORM": 9514, "MI": 5469, "STTC": 5235, "CD": 4898, "HYP": 2649}


@pytest.fixture(scope="module")
def metadata():
    return load_metadata(config.PTBXL_DIR)


def test_no_patient_is_in_more_than_one_split(metadata):
    meta, _ = metadata
    assert shared_patients(meta) == set()


def test_dataset_size(metadata):
    meta, _ = metadata
    assert len(meta) == 21799
    assert meta["patient_id"].nunique() == 18869


def test_class_counts_match_the_published_table(metadata):
    _, labels = metadata
    counts = dict(zip(config.SUPERCLASSES, labels.sum(axis=0).astype(int).tolist()))
    assert counts == PUBLISHED_COUNTS
