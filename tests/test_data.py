import numpy as np
import pandas as pd

from ecg.data import load_dataset, shared_patients


def test_load_drops_unlabelled_records_and_keeps_order(ptbxl_dir, tmp_path):
    data = load_dataset(ptbxl_dir, tmp_path / "cache")
    assert data.meta["ecg_id"].tolist() == [1, 2, 4]  # record 3 has no label
    assert data.signals.shape == (3, 12, 1000)
    assert data.signals.dtype == np.float32
    np.testing.assert_allclose(data.signals[:, 0, 0], [0.1, 0.2, 0.4], atol=1e-3)
    assert data.labels.tolist() == [[1, 0, 0, 0, 0], [0, 1, 0, 0, 1], [0, 1, 0, 0, 0]]


def test_second_load_uses_the_cache(ptbxl_dir, tmp_path):
    first = load_dataset(ptbxl_dir, tmp_path / "cache")
    # A missing source folder proves that only the cache is read.
    second = load_dataset(tmp_path / "missing", tmp_path / "cache")
    np.testing.assert_array_equal(first.signals, second.signals)


def test_split_follows_strat_fold(ptbxl_dir, tmp_path):
    data = load_dataset(ptbxl_dir, tmp_path / "cache")
    assert data.split("train").meta["ecg_id"].tolist() == [1]
    assert data.split("val").meta["ecg_id"].tolist() == [2]
    assert data.split("test").meta["ecg_id"].tolist() == [4]
    np.testing.assert_allclose(data.split("test").signals[0, 0, 0], 0.4, atol=1e-3)


def test_leakage_check_finds_a_patient_in_two_splits():
    meta = pd.DataFrame({"patient_id": [1, 1, 2, 2], "strat_fold": [1, 8, 3, 10]})
    # Patient 1 is in two training folds, which is fine. Patient 2 leaks.
    assert shared_patients(meta) == {2}
