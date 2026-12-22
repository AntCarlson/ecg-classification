from ecg import config


def test_folds_are_disjoint_and_cover_all_ten():
    folds = config.TRAIN_FOLDS + config.VAL_FOLDS + config.TEST_FOLDS
    assert sorted(folds) == list(range(1, 11))


def test_five_distinct_superclasses():
    assert len(set(config.SUPERCLASSES)) == 5
