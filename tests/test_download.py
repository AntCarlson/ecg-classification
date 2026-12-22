from ecg.download import wanted_files


def test_only_metadata_and_100_hz_records_are_selected():
    checksums = "\n".join(
        [
            "a1 ptbxl_database.csv",
            "a2 records100/00000/00001_lr.dat",
            "a3 records500/00000/00001_hr.dat",
            "a4 example_physionet.py",
        ]
    )
    assert wanted_files(checksums) == {
        "ptbxl_database.csv": "a1",
        "records100/00000/00001_lr.dat": "a2",
    }
