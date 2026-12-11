"""Data loading, model building and evaluation.

Kept as small pure functions so they can be unit-tested independently
of MLflow and of the dashboard.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
N_FEATURES = 10


def load_data(test_size: float = 0.2, random_state: int = RANDOM_STATE):
    """Load the sklearn diabetes dataset and split it into train / test sets."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1 (exclusive).")
    X, y = load_diabetes(return_X_y=True, as_frame=True)
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def build_model(**params) -> RandomForestRegressor:
    """Build a RandomForestRegressor; any keyword overrides the defaults."""
    defaults = {"n_estimators": 200, "random_state": RANDOM_STATE, "n_jobs": -1}
    defaults.update(params)
    return RandomForestRegressor(**defaults)


def evaluate(model, X: pd.DataFrame, y: pd.Series) -> dict:
    """Return RMSE, MAE and R2 of a fitted model on (X, y)."""
    y_pred = model.predict(X)
    if not np.all(np.isfinite(y_pred)):
        raise ValueError("The model returned non-finite predictions.")
    return {
        "rmse": float(root_mean_squared_error(y, y_pred)),
        "mae": float(mean_absolute_error(y, y_pred)),
        "r2": float(r2_score(y, y_pred)),
    }


def baseline_metrics(X_train, y_train, X_test, y_test) -> dict:
    """Metrics of a model that always predicts the training mean (the floor to beat)."""
    dummy = DummyRegressor(strategy="mean").fit(X_train, y_train)
    return evaluate(dummy, X_test, y_test)


def baseline_rmse(X_train, y_train, X_test, y_test) -> float:
    """RMSE of the mean-predictor baseline."""
    return baseline_metrics(X_train, y_train, X_test, y_test)["rmse"]


def train_and_evaluate(params: dict, X_train, X_test, y_train, y_test):
    """Fit a model with `params` and return (model, train_metrics, test_metrics)."""
    model = build_model(**params).fit(X_train, y_train)
    return model, evaluate(model, X_train, y_train), evaluate(model, X_test, y_test)
