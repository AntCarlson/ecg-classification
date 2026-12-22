"""Turn PTB-XL's SCP statements into the five diagnostic superclass labels."""

import ast

import numpy as np
import pandas as pd

from ecg.config import SUPERCLASSES


def code_to_superclass(statements: pd.DataFrame) -> dict[str, str]:
    """Map diagnostic SCP codes to superclasses.

    `statements` is scp_statements.csv indexed by code. Codes that only describe the
    rhythm or the shape of the signal are not diagnostic and are left out.
    """
    diagnostic = statements[statements["diagnostic"] == 1]
    return diagnostic["diagnostic_class"].dropna().to_dict()


def multi_hot(scp_codes: pd.Series, mapping: dict[str, str]) -> np.ndarray:
    """Build an (n_records, 5) array of 0/1 labels, columns ordered as SUPERCLASSES.

    Each entry of `scp_codes` is a dict stored as text, such as
    "{'NORM': 100.0, 'SR': 0.0}", mapping a code to the annotator's likelihood.
    A code counts whatever its likelihood: 0 means "unknown", not "absent".
    """
    labels = np.zeros((len(scp_codes), len(SUPERCLASSES)), dtype=np.float32)
    for row, text in enumerate(scp_codes):
        # literal_eval only parses literals, so file contents are never run as code.
        for code in ast.literal_eval(text):
            if code in mapping:
                labels[row, SUPERCLASSES.index(mapping[code])] = 1
    return labels
