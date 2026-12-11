"""Unit tests for model.py written with the standard-library `unittest` framework.

Same checks as tests/test_model.py (pytest version), with the same test names,
so the dashboard can compare both frameworks test by test.

Run:
    python -m unittest discover -s tests_unittest -t . -v     # plain unittest
    python run_unittest.py                                    # + JUnit XML report for the dashboard
"""

import unittest
from unittest import mock

import numpy as np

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

DATA = None       # (X_train, X_test, y_train, y_test)
TRAINED = None    # (model, train_metrics, test_metrics)


def setUpModule():
    """Runs once before every test of this module (equivalent of a module-scoped pytest fixture)."""
    global DATA, TRAINED
    DATA = load_data()
    X_train, X_test, y_train, y_test = DATA
    TRAINED = train_and_evaluate(FAST_PARAMS, X_train, X_test, y_train, y_test)


def _fake_model(predictions):
    """Mock object whose predict() returns the given values."""
    model = mock.Mock()
    model.predict.return_value = np.asarray(predictions, dtype=float)
    return model


# ---------------------------------------------------------------- Data

class TestData(unittest.TestCase):

    def test_split_sizes(self):
        X_train, X_test, y_train, y_test = DATA
        self.assertEqual(len(X_train), len(y_train))
        self.assertEqual(len(X_test), len(y_test))
        self.assertEqual(len(X_train) + len(X_test), 442)       # size of the diabetes dataset
        self.assertAlmostEqual(len(X_test), 0.2 * 442, delta=1)

    def test_expected_features(self):
        X_train, X_test, _, _ = DATA
        self.assertEqual(X_train.shape[1], N_FEATURES)
        self.assertListEqual(list(X_train.columns), list(X_test.columns))

    def test_no_missing_values(self):
        for name, part in zip(("X_train", "X_test", "y_train", "y_test"), DATA):
            with self.subTest(part=name):
                self.assertFalse(part.isna().to_numpy().any())

    def test_train_and_test_do_not_overlap(self):
        X_train, X_test, _, _ = DATA
        self.assertTrue(set(X_train.index).isdisjoint(X_test.index))

    def test_split_is_reproducible(self):
        a, b = load_data()[1], load_data()[1]
        self.assertTrue(a.index.equals(b.index))

    def test_invalid_test_size_raises(self):
        # subTest = unittest's way of running one check per value (pytest: @parametrize)
        for bad_size in (0, 1, -0.2, 1.5):
            with self.subTest(test_size=bad_size):
                with self.assertRaises(ValueError):
                    load_data(test_size=bad_size)


# ---------------------------------------------------------------- Model

class TestModel(unittest.TestCase):

    def test_build_model_overrides_defaults(self):
        model = build_model(n_estimators=7, max_depth=3)
        self.assertEqual(model.n_estimators, 7)
        self.assertEqual(model.max_depth, 3)
        self.assertEqual(model.random_state, 42)                 # default kept

    def test_predictions_shape_and_finite(self):
        model, _, _ = TRAINED
        X_test = DATA[1]
        y_pred = model.predict(X_test)
        self.assertEqual(y_pred.shape, (len(X_test),))
        self.assertTrue(np.all(np.isfinite(y_pred)))

    def test_training_is_reproducible(self):
        X_train, X_test, y_train, y_test = DATA
        _, _, m1 = train_and_evaluate(FAST_PARAMS, X_train, X_test, y_train, y_test)
        _, _, m2 = train_and_evaluate(FAST_PARAMS, X_train, X_test, y_train, y_test)
        self.assertEqual(m1.keys(), m2.keys())
        # assertAlmostEqual, not assertEqual: with n_jobs=-1 the trees are averaged
        # in a non-fixed order, so results can differ in the last floating-point digit.
        for metric in m1:
            with self.subTest(metric=metric):
                self.assertAlmostEqual(m1[metric], m2[metric], places=7)

    def test_wrong_number_of_features_raises(self):
        model, _, _ = TRAINED
        X_test = DATA[1]
        with self.assertRaises(ValueError):
            model.predict(X_test.iloc[:, :5])


# ---------------------------------------------------------------- Metrics / performance

class TestMetrics(unittest.TestCase):

    def test_evaluate_perfect_predictions(self):
        _, X_test, _, y_test = DATA
        fake = _fake_model(y_test)
        metrics = evaluate(fake, X_test, y_test)
        fake.predict.assert_called_once()                         # the mock records its calls
        self.assertAlmostEqual(metrics["rmse"], 0)
        self.assertAlmostEqual(metrics["mae"], 0)
        self.assertAlmostEqual(metrics["r2"], 1)

    def test_evaluate_rejects_non_finite_predictions(self):
        _, X_test, _, y_test = DATA
        bad = np.asarray(y_test, dtype=float).copy()
        bad[0] = np.nan
        with self.assertRaises(ValueError):
            evaluate(_fake_model(bad), X_test, y_test)

    def test_metrics_are_consistent(self):
        _, _, test_m = TRAINED
        self.assertSetEqual(set(test_m), {"rmse", "mae", "r2"})
        self.assertGreaterEqual(test_m["rmse"], test_m["mae"])  # always true: RMSE >= MAE
        self.assertGreaterEqual(test_m["mae"], 0)

    def test_model_beats_baseline(self):
        X_train, X_test, y_train, y_test = DATA
        _, _, test_m = TRAINED
        self.assertLess(test_m["rmse"], baseline_rmse(X_train, y_train, X_test, y_test))

    def test_minimum_r2_on_test_set(self):
        _, _, test_m = TRAINED
        self.assertGreater(test_m["r2"], 0.3, f"R2 too low: {test_m['r2']:.3f}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
