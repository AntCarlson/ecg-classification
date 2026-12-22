import hashlib
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ecg import config
from ecg.final_eval import (
    FROZEN,
    GRID,
    best_f1_thresholds,
    class_metrics,
    error_labels,
    mismatches,
    next_run_number,
    pr_on_grid,
    roc_on_grid,
    run,
    subgroups,
    verify_checksums,
)

# --- Metric code on synthetic data ------------------------------------------------------


def one_class_data():
    """Five classes with identical labels and scores, easy to work out by hand."""
    labels = np.tile([[1], [1], [1], [0], [0], [0]], (1, 5))
    scores = np.tile([[0.9], [0.8], [0.3], [0.5], [0.2], [0.1]], (1, 5))
    return labels, scores


def test_threshold_maximises_f1():
    labels, scores = one_class_data()
    # >= 0.3 catches all 3 positives with 1 false positive: F1 = 6/7, the best possible.
    np.testing.assert_allclose(best_f1_thresholds(labels, scores), 0.3)


def test_metrics_at_a_threshold():
    labels, scores = one_class_data()
    table = class_metrics(labels, scores, np.full(5, 0.6)).set_index("class")
    row = table.loc["MI"]  # predicts the two highest: TP 2, FN 1, FP 0, TN 3
    assert row.sensitivity == pytest.approx(2 / 3)
    assert row.specificity == 1 and row.precision == 1
    assert row.f1 == pytest.approx(0.8)
    assert row.auroc == pytest.approx(8 / 9)
    assert table.loc["macro", "f1"] == pytest.approx(0.8)


def test_metrics_are_undefined_without_both_outcomes():
    labels, scores = one_class_data()
    table = class_metrics(labels[:3], scores[:3], np.full(5, 0.6))
    assert table.auroc.isna().all() and table.specificity.isna().all()


def test_subgroups_and_the_5_mv_boundary():
    labels = np.array([[1, 0, 0, 0, 0], [0, 1, 1, 0, 0]])
    groups = subgroups(labels, np.array([5.0, 5.01]))
    assert groups["one label"].tolist() == [True, False]
    assert groups["several labels"].tolist() == [False, True]
    assert groups["amplitude <= 5 mV"].tolist() == [True, False]
    assert groups["amplitude > 5 mV"].tolist() == [False, True]


def test_error_labels_counts_other_labels_of_wrong_records():
    labels = np.array([[0, 1, 1, 0, 0], [0, 1, 0, 0, 0], [1, 0, 0, 0, 0]])
    scores = np.zeros((3, 5))
    scores[2, 1] = 1.0  # a false MI on the NORM record; both real MIs are missed
    table = error_labels(labels, scores, np.full(5, 0.5)).set_index(["class", "error"])
    missed, false = table.loc[("MI", "missed")], table.loc[("MI", "false positive")]
    assert (missed.records, missed.with_STTC, missed.with_no_other) == (2, 1, 1)
    assert (false.records, false.with_NORM, false.with_no_other) == (1, 1, 0)


def test_mismatches_allows_rounding_only():
    reported = pd.DataFrame({"metric": ["auroc"], "class": ["MI"], "gbm": [0.8661]})
    close = reported.assign(gbm=0.86613)
    assert mismatches(close, reported).empty
    assert len(mismatches(reported.assign(gbm=0.8663), reported)) == 1
    assert len(mismatches(reported.assign(gbm=np.nan), reported)) == 1


# --- Checksums --------------------------------------------------------------------------


def test_checksum_check_passes_only_for_the_exact_files(tmp_path):
    (tmp_path / "model").write_bytes(b"weights")
    expected = {"model": hashlib.sha256(b"weights").hexdigest()}
    verify_checksums(tmp_path, expected)

    (tmp_path / "model").write_bytes(b"other weights")
    with pytest.raises(SystemExit, match="checksum"):
        verify_checksums(tmp_path, expected)
    (tmp_path / "model").unlink()
    with pytest.raises(SystemExit, match="missing"):
        verify_checksums(tmp_path, expected)


def test_frozen_checksums_match_the_protocol():
    text = (config.REPO_ROOT / "DECISIONS.md").read_text()
    in_protocol = dict(re.findall(r"`([\w.]+)` \| `([0-9a-f]{64})`", text))
    assert in_protocol == FROZEN


# --- Fold-10 guard ----------------------------------------------------------------------


class FakeData:
    """Records which splits were asked for, so tests can see whether fold 10 was."""

    def __init__(self):
        self.asked = []

    def split(self, name):
        self.asked.append(name)
        n = 40
        labels = (np.arange(n)[:, None] >> np.arange(5) & 1).astype(np.float32)
        return SimpleNamespace(
            signals=np.zeros((n, 12, 10), np.float32),
            labels=labels,
            meta=pd.DataFrame({"ecg_id": np.arange(n) + 100, "patient_id": np.arange(n)}),
        )


def fake_score(signals, checkpoint_dir):
    rng = np.random.default_rng(0)
    return {m: rng.random((len(signals), 5))
            for m in ("gbm", "cnn_seed42", "cnn_seed43", "cnn_seed44")}


def run_fake(tmp_path, data, **kwargs):
    return run(data, checkpoint_dir=tmp_path, expected={}, fold10_dir=tmp_path / "fold10",
               dry_run_dir=tmp_path / "dry", reference=None, score=fake_score,
               n_resamples=20, **kwargs)


def test_without_final_fold_10_is_never_loaded(tmp_path):
    with pytest.raises(SystemExit, match="--final"):
        next_run_number(tmp_path, final=False, rerun=True, reason="x")

    data = FakeData()
    run_fake(tmp_path, data, final=False, rerun=True, reason="x")
    assert data.asked == ["val"]
    assert not (tmp_path / "fold10").exists()


def test_second_run_needs_rerun_and_a_reason(tmp_path):
    out_first, *_ = run_fake(tmp_path, FakeData(), final=True)
    first_metrics = (out_first / "metrics.csv").read_bytes()

    for kwargs in ({}, {"rerun": True}, {"rerun": True, "reason": "  "}, {"reason": "bug"}):
        data = FakeData()
        with pytest.raises(SystemExit, match="already been scored"):
            run_fake(tmp_path, data, final=True, **kwargs)
        assert data.asked == []  # refused before touching any data

    out_second, *_ = run_fake(tmp_path, FakeData(), final=True, rerun=True, reason="a\tbug\nfix")
    assert (out_first.name, out_second.name) == ("run1", "run2")
    assert (out_first / "metrics.csv").read_bytes() == first_metrics  # both runs kept
    log = (tmp_path / "fold10" / "runs.log").read_text().splitlines()
    assert [line.split("\t")[1:3] for line in log] == [
        ["started", "run 1"], ["predictions", "run 1"], ["completed", "run 1"],
        ["started", "run 2"], ["predictions", "run 2"], ["completed", "run 2"],
    ]
    assert log[3].endswith("reason: a bug fix")


def test_deleting_the_log_does_not_reset_the_guard(tmp_path):
    run_fake(tmp_path, FakeData(), final=True)
    (tmp_path / "fold10" / "runs.log").unlink()
    with pytest.raises(SystemExit, match="already been scored"):
        run_fake(tmp_path, FakeData(), final=True)


def test_a_run_that_crashes_on_fold_10_still_counts(tmp_path):
    calls = []

    def crash_on_second_call(signals, checkpoint_dir):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("boom")
        return fake_score(signals, checkpoint_dir)

    with pytest.raises(RuntimeError):
        run(FakeData(), final=True, checkpoint_dir=tmp_path, expected={},
            fold10_dir=tmp_path / "fold10", reference=None, score=crash_on_second_call,
            n_resamples=20)
    with pytest.raises(SystemExit, match="already been scored"):
        run_fake(tmp_path, FakeData(), final=True)


def test_wrong_checksum_stops_before_any_data(tmp_path):
    (tmp_path / "model").write_bytes(b"x")
    data = FakeData()
    with pytest.raises(SystemExit, match="checksum"):
        run(data, final=True, checkpoint_dir=tmp_path, expected={"model": "0" * 64},
            fold10_dir=tmp_path / "fold10")
    assert data.asked == [] and not (tmp_path / "fold10").exists()


def test_refusing_because_fold_9_differs_does_not_count_as_a_run(tmp_path):
    good, *_ = run_fake(tmp_path, FakeData(), final=False)
    reported = pd.read_csv(good / "metrics.csv").drop(columns="prevalence")
    reported["gbm"] += 0.01
    reported.to_csv(tmp_path / "reported.csv", index=False)

    data = FakeData()
    with pytest.raises(SystemExit, match="not reproduced"):
        run(data, final=True, checkpoint_dir=tmp_path, expected={},
            fold10_dir=tmp_path / "fold10", reference=tmp_path / "reported.csv",
            score=fake_score, n_resamples=20)
    assert data.asked == ["val"]
    assert next_run_number(tmp_path / "fold10", True, False, None) == 1


# --- Saved predictions and figures ------------------------------------------------------


def test_fold_10_predictions_are_saved_and_their_checksum_logged(tmp_path):
    out_dir, *_ = run_fake(tmp_path, FakeData(), final=True)
    path = tmp_path / "final_eval" / "fold10_run1_predictions.npz"
    saved = np.load(path)

    assert set(saved.files) == {"ecg_id", "gbm", "cnn_seed42", "cnn_seed43", "cnn_seed44"}
    np.testing.assert_array_equal(saved["ecg_id"], np.arange(40) + 100)
    np.testing.assert_array_equal(saved["gbm"], fake_score(np.zeros(40), tmp_path)["gbm"])
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    assert checksum in (tmp_path / "fold10" / "runs.log").read_text()
    assert (out_dir / "roc.png").exists() and (out_dir / "precision_recall.png").exists()


def test_dry_run_saves_no_predictions(tmp_path):
    run_fake(tmp_path, FakeData(), final=False)
    assert not (tmp_path / "final_eval").exists()


def test_curves_agree_with_the_areas_they_illustrate():
    labels, scores = one_class_data()
    y, s = labels[:, 0], scores[:, 0]
    assert roc_on_grid(y, s).mean() == pytest.approx(8 / 9, abs=0.01)
    # Average precision by hand: (1 + 1 + 3/4) / 3.
    assert pr_on_grid(y, s).mean() == pytest.approx(11 / 12, abs=0.01)
    assert len(GRID) == len(pr_on_grid(y, s))
