import numpy as np
import pandas as pd

from ecg.labels import code_to_superclass, multi_hot


def test_only_diagnostic_codes_are_mapped(statements):
    assert code_to_superclass(statements) == {"NORM": "NORM", "IMI": "MI", "LVH": "HYP"}


def test_multi_hot_columns_follow_superclass_order(statements):
    codes = pd.Series(
        ["{'NORM': 100.0}", "{'IMI': 80.0, 'LVH': 0.0, 'SR': 0.0}", "{'SR': 0.0}"]
    )
    labels = multi_hot(codes, code_to_superclass(statements))
    # Columns: NORM, MI, STTC, CD, HYP
    np.testing.assert_array_equal(
        labels, [[1, 0, 0, 0, 0], [0, 1, 0, 0, 1], [0, 0, 0, 0, 0]]
    )
