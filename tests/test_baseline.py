import numpy as np

from ecg.baseline import LOGISTIC, candidates


def test_scaler_is_fitted_on_the_training_data_only():
    rng = np.random.default_rng(0)
    x_train, x_other = rng.normal(size=(100, 4)), rng.normal(50, 9, size=(40, 4))
    y_train = rng.integers(0, 2, size=(100, 5))

    model = candidates()[f"{LOGISTIC}, alpha=1"].fit(x_train, y_train)
    model.predict_proba(x_other)  # predicting must not refit anything

    for pipeline in model.estimators_:  # one per class
        scaler = pipeline.named_steps["standardscaler"]
        np.testing.assert_allclose(scaler.mean_, x_train.mean(axis=0))
        np.testing.assert_allclose(scaler.scale_, x_train.std(axis=0))
