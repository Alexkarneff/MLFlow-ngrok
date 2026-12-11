"""Run several trainings of the model and log each one as an MLflow run.

Each run = one training. The dashboard then plots how the chosen metric
evolves from one training to the next.

Usage:
    python train.py                 # logs to ./mlflow.db (local SQLite)
    MLFLOW_TRACKING_URI=... python train.py   # logs to another server
"""

import os

import mlflow

from model import baseline_metrics, load_data, train_and_evaluate

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT", "diabetes-random-forest")

# Successive trainings: from a deliberately weak model to tuned ones,
# so the metric curve on the dashboard shows a real evolution.
TRAININGS = [
    {"n_estimators": 10, "max_depth": 2},
    {"n_estimators": 50, "max_depth": 3},
    {"n_estimators": 100, "max_depth": 5},
    {"n_estimators": 200, "max_depth": None},
    {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 5},
    {"n_estimators": 300, "max_depth": 8, "min_samples_leaf": 3, "max_features": 0.5},
    {"n_estimators": 500, "max_depth": None, "min_samples_leaf": 5, "max_features": 0.5},
]


def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    X_train, X_test, y_train, y_test = load_data()
    baseline = baseline_metrics(X_train, y_train, X_test, y_test)

    for i, params in enumerate(TRAININGS, start=1):
        with mlflow.start_run(run_name=f"rf-training-{i:02d}"):
            _, train_m, test_m = train_and_evaluate(params, X_train, X_test, y_train, y_test)

            mlflow.set_tag("model_type", "RandomForestRegressor")
            mlflow.log_params({k: str(v) for k, v in params.items()})
            mlflow.log_metrics({f"train_{k}": v for k, v in train_m.items()})
            mlflow.log_metrics({f"test_{k}": v for k, v in test_m.items()})
            mlflow.log_metrics({f"baseline_{k}": v for k, v in baseline.items()})

            print(f"Training {i:02d}  test_rmse={test_m['rmse']:.2f}  "
                  f"test_r2={test_m['r2']:.3f}  params={params}")

    print(f"\nDone. {len(TRAININGS)} runs logged to {TRACKING_URI} "
          f"(experiment '{EXPERIMENT_NAME}').")


if __name__ == "__main__":
    main()
