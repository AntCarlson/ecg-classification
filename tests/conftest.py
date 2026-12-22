"""A tiny synthetic dataset laid out like PTB-XL, so tests need no real data."""

import numpy as np
import pandas as pd
import pytest
import wfdb

from ecg import config

LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]


@pytest.fixture
def statements():
    return pd.DataFrame(
        {
            "diagnostic": [1, 1, 1, np.nan],
            "diagnostic_class": ["NORM", "MI", "HYP", np.nan],
        },
        index=["NORM", "IMI", "LVH", "SR"],  # SR (sinus rhythm) is not diagnostic
    )


@pytest.fixture
def ptbxl_dir(tmp_path, statements):
    """Four records. Record 3 has no diagnostic code. Signal i is all i/10 mV."""
    root = tmp_path / "ptb-xl"
    (root / "records100").mkdir(parents=True)
    codes = [
        "{'NORM': 100.0, 'SR': 0.0}",
        "{'IMI': 50.0, 'LVH': 0.0}",
        "{'SR': 0.0}",
        "{'IMI': 100.0}",
    ]
    for i in range(1, 5):
        wfdb.wrsamp(
            f"{i:05d}_lr",
            fs=config.SAMPLING_RATE,
            units=["mV"] * 12,
            sig_name=LEADS,
            p_signal=np.full((config.N_SAMPLES, 12), i / 10),
            fmt=["16"] * 12,
            adc_gain=[1000] * 12,
            baseline=[0] * 12,
            write_dir=str(root / "records100"),
        )
    pd.DataFrame(
        {
            "ecg_id": [1, 2, 3, 4],
            "patient_id": [10, 11, 12, 13],
            "scp_codes": codes,
            "strat_fold": [1, 9, 2, 10],
            "filename_lr": [f"records100/{i:05d}_lr" for i in range(1, 5)],
        }
    ).to_csv(root / "ptbxl_database.csv", index=False)
    statements.to_csv(root / "scp_statements.csv")
    return root
