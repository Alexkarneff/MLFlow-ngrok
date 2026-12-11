# Testing & Monitoring – Diabetes regression (RandomForest)

Small MLOps project on the scikit-learn **diabetes** dataset:

- **Monitoring** – each training of the model is logged as an MLflow run; a Streamlit
  dashboard plots how the chosen metric (R² by default) evolves across trainings,
  with the train metric overlaid to spot overfitting and the mean-predictor baseline
  as a reference line.
- **Testing** – the same unit tests are written twice, with **pytest** and with the
  standard-library **unittest**; both suites run automatically on every push with
  GitHub Actions, and the dashboard's *Testing* tab shows each suite's results plus a
  side-by-side comparison of the two frameworks.

## Project structure

```
├── model.py                  # data loading, model building, evaluation (pure functions)
├── train.py                  # runs several trainings and logs them to MLflow
├── dashboard.py              # Streamlit dashboard (Monitoring + Testing tabs)
├── tests/test_model.py       # unit tests (pytest)
├── tests_unittest/test_model.py  # the same unit tests (unittest)
├── run_unittest.py           # runs the unittest suite + writes a JUnit XML report
├── pytest.ini
├── requirements.txt
└── .github/workflows/tests.yml   # CI: runs the tests on every push
```

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

pytest -v --junitxml=reports/junit.xml   # 1a. unit tests with pytest   (report used by the dashboard)
python run_unittest.py                   # 1b. same tests with unittest (report used by the dashboard)
python train.py                          # 2.  log 7 trainings to ./mlflow.db
streamlit run dashboard.py               # 3.  open the dashboard (http://localhost:8501)
```

Optional – browse the same runs in the MLflow UI:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

To log to another MLflow server, set `MLFLOW_TRACKING_URI` before `train.py`
(the dashboard lets you change the URI in its sidebar).

## Unit tests

| Area | What is checked |
|------|-----------------|
| Data | split sizes, 10 expected features, no missing values, no train/test overlap, reproducible split, invalid `test_size` rejected |
| Model | parameters override defaults, prediction shape, finite predictions, reproducible training, wrong number of features rejected |
| Metrics | perfect predictions give RMSE = 0 and R² = 1, non-finite predictions rejected, RMSE ≥ MAE |
| Performance | model beats the mean-predictor baseline, test R² > 0.3 |

### pytest vs unittest

Both suites contain the same checks with the same test names
(`tests/test_model.py` and `tests_unittest/test_model.py`).

| | pytest | unittest |
|---|---|---|
| Install | `pip install pytest` | built into Python |
| Structure | plain `test_*` functions | methods of a `unittest.TestCase` class |
| Assertions | plain `assert` | `self.assertEqual`, `self.assertRaises`, … |
| Shared setup | module-scoped fixtures | `setUpModule()` |
| One check per value | `@pytest.mark.parametrize` (1 test per value) | `self.subTest()` (1 test) |
| Float tolerance | `pytest.approx` | `assertAlmostEqual` |
| Fake model | small hand-written class | `unittest.mock.Mock` |
| JUnit XML report | `--junitxml` | custom runner `run_unittest.py` |

Plain unittest commands, without the report:

```bash
python -m unittest discover -s tests_unittest -t . -v
python -m unittest tests_unittest.test_model.TestMetrics -v   # a single class
```

pytest can also run the unittest suite as is: `pytest tests_unittest`.

## Metric choice

**R²** (coefficient of determination) on the test set is the default metric: it is the
default `score` of scikit-learn regressors and reads as the share of the target's variance
explained by the model (1 = perfect, 0 = no better than predicting the mean).
RMSE and MAE are logged too and can be selected in the dashboard; each metric is shown
with its mean-predictor baseline as a reference line.
