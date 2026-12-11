"""Unit tests for model.py (run with: pytest)."""

import numpy as np
import pytest

from model import (
    N_FEATURES,
    baseline_rmse,
    build_model,
    evaluate,
    load_data,
    train_and_evaluate,
)

# Small, fast configuration so the whole suite runs in a few seconds.
FAST_PARAMS = {"n_estimators": 30, "max_depth": 5}


@pytest.fixture(scope="module")
def data():
    return load_data()


@pytest.fixture(scope="module")
def trained(data):
    X_train, X_test, y_train, y_test = data
    return train_and_evaluate(FAST_PARAMS, X_train, X_test, y_train, y_test)


# ---------- Data ----------

def test_split_sizes(data):
    X_train, X_test, y_train, y_test = data
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)
    assert len(X_train) + len(X_test) == 442          # size of the diabetes dataset
    assert len(X_test) == pytest.approx(0.2 * 442, abs=1)


def test_expected_features(data):
    X_train, X_test, _, _ = data
    assert X_train.shape[1] == N_FEATURES
    assert list(X_train.columns) == list(X_test.columns)


def test_no_missing_values(data):
    X_train, X_test, y_train, y_test = data
    for part in (X_train, X_test, y_train, y_test):
        assert not part.isna().to_numpy().any()


def test_train_and_test_do_not_overlap(data):
    X_train, X_test, _, _ = data
    assert set(X_train.index).isdisjoint(X_test.index)


def test_split_is_reproducible():
    a, b = load_data()[1], load_data()[1]
    assert a.index.equals(b.index)


@pytest.mark.parametrize("bad_size", [0, 1, -0.2, 1.5])
def test_invalid_test_size_raises(bad_size):
    with pytest.raises(ValueError):
        load_data(test_size=bad_size)


# ---------- Model ----------

def test_build_model_overrides_defaults():
    model = build_model(n_estimators=7, max_depth=3)
    assert model.n_estimators == 7
    assert model.max_depth == 3
    assert model.random_state == 42                   # default kept


def test_predictions_shape_and_finite(trained, data):
    model, _, _ = trained
    X_test = data[1]
    y_pred = model.predict(X_test)
    assert y_pred.shape == (len(X_test),)
    assert np.all(np.isfinite(y_pred))


def test_training_is_reproducible(data):
    X_train, X_test, y_train, y_test = data
    _, _, m1 = train_and_evaluate(FAST_PARAMS, X_train, X_test, y_train, y_test)
    _, _, m2 = train_and_evaluate(FAST_PARAMS, X_train, X_test, y_train, y_test)
    # approx, not ==: with n_jobs=-1 the trees are averaged in a non-fixed order,
    # so results can differ in the last floating-point digit.
    assert m1 == pytest.approx(m2, rel=1e-9)


def test_wrong_number_of_features_raises(trained, data):
    model, _, _ = trained
    X_test = data[1]
    with pytest.raises(ValueError):
        model.predict(X_test.iloc[:, :5])


# ---------- Metrics / performance ----------

class _PerfectModel:
    """Fake model that returns the true targets, to test evaluate() in isolation."""

    def __init__(self, y):
        self._y = np.asarray(y)

    def predict(self, X):
        return self._y


def test_evaluate_perfect_predictions(data):
    _, X_test, _, y_test = data
    metrics = evaluate(_PerfectModel(y_test), X_test, y_test)
    assert metrics["rmse"] == pytest.approx(0)
    assert metrics["mae"] == pytest.approx(0)
    assert metrics["r2"] == pytest.approx(1)


def test_evaluate_rejects_non_finite_predictions(data):
    _, X_test, _, y_test = data
    bad = np.asarray(y_test, dtype=float).copy()
    bad[0] = np.nan
    with pytest.raises(ValueError):
        evaluate(_PerfectModel(bad), X_test, y_test)


def test_metrics_are_consistent(trained):
    _, _, test_m = trained
    assert set(test_m) == {"rmse", "mae", "r2"}
    assert test_m["rmse"] >= test_m["mae"] >= 0       # always true: RMSE >= MAE


def test_model_beats_baseline(trained, data):
    X_train, X_test, y_train, y_test = data
    _, _, test_m = trained
    assert test_m["rmse"] < baseline_rmse(X_train, y_train, X_test, y_test)


def test_minimum_r2_on_test_set(trained):
    _, _, test_m = trained
    assert test_m["r2"] > 0.3, f"R2 too low: {test_m['r2']:.3f}"
