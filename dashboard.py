"""Testing & Monitoring dashboard.

- Monitoring tab: evolution of a chosen metric across the successive
  trainings logged in MLflow (one run = one training).
- Testing tab: results of the last unit-test run (pytest JUnit XML report).

Usage:
    streamlit run dashboard.py
"""

import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import mlflow
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DEFAULT_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
FRAMEWORKS = {
    "pytest": {
        "report": Path("reports/junit.xml"),
        "source": Path("tests/test_model.py"),
        "command": "pytest -v --junitxml=reports/junit.xml",
    },
    "unittest": {
        "report": Path("reports/junit_unittest.xml"),
        "source": Path("tests_unittest/test_model.py"),
        "command": "python run_unittest.py",
    },
}

# Colors (validated categorical slots + fixed status colors)
SERIES_TEST = "#257de0"     # slot 1 - blue
SERIES_TRAIN = "#f47230"    # slot 2 - orange
BASELINE = "#8a8a8a"        # neutral reference line
STATUS_ICON = {"passed": "✅ Passed", "failed": "❌ Failed", "skipped": "⏭️ Skipped"}

st.set_page_config(page_title="Testing & Monitoring", page_icon="📈", layout="wide")


# ---------------------------------------------------------------- data access

@st.cache_data(ttl=30)
def list_experiments(tracking_uri: str) -> list[str]:
    mlflow.set_tracking_uri(tracking_uri)
    exps = mlflow.search_experiments()
    return [e.name for e in exps if e.name != "Default"] or [e.name for e in exps]


@st.cache_data(ttl=30)
def load_runs(tracking_uri: str, experiment: str) -> pd.DataFrame:
    mlflow.set_tracking_uri(tracking_uri)
    runs = mlflow.search_runs(experiment_names=[experiment], order_by=["start_time ASC"])
    if runs.empty:
        return runs
    runs = runs[runs["status"] == "FINISHED"].reset_index(drop=True)
    runs.insert(0, "training", range(1, len(runs) + 1))
    runs["run_name"] = runs.get("tags.mlflow.runName", runs["run_id"].str[:8])
    return runs


def load_junit(path: Path):
    """Parse a JUnit XML report -> (one row per test, suite metadata), or (None, None)."""
    if not path.exists():
        return None, None
    root = ET.parse(path).getroot()
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    rows = []
    for case in root.iter("testcase"):
        if case.find("failure") is not None or case.find("error") is not None:
            status = "failed"
        elif case.find("skipped") is not None:
            status = "skipped"
        else:
            status = "passed"
        rows.append({
            "module": case.get("classname", ""),
            "test": case.get("name", ""),
            "status": status,
            "duration (s)": round(float(case.get("time", 0)), 3),
        })
    meta = {
        "time": float(suite.get("time", 0)) if suite is not None else 0.0,
        "updated": pd.Timestamp(path.stat().st_mtime, unit="s"),
    }
    return pd.DataFrame(rows), meta


def code_stats(path: Path) -> dict:
    """Lines of test code (no blanks / comments / docstrings) and number of assertions."""
    if not path.exists():
        return {"lines": None, "assertions": None}
    text = re.sub(r'"""[\s\S]*?"""', "", path.read_text(encoding="utf-8"))
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    assertions = len(re.findall(r"^\s*assert\b|pytest\.raises|self\.assert\w+|\.assert_called\w*",
                                text, flags=re.M))
    return {"lines": len(lines), "assertions": assertions}


def lower_is_better(metric: str) -> bool:
    return not metric.endswith("r2")


# ---------------------------------------------------------------- sidebar

st.sidebar.header("Settings")
tracking_uri = st.sidebar.text_input("MLflow tracking URI", DEFAULT_TRACKING_URI)

try:
    experiments = list_experiments(tracking_uri)
except Exception as exc:  # noqa: BLE001 - show any connection problem to the user
    st.error(f"Cannot reach MLflow at `{tracking_uri}`: {exc}")
    st.stop()

experiment = st.sidebar.selectbox("Experiment", experiments)
runs = load_runs(tracking_uri, experiment)

st.title("Testing & Monitoring")
st.caption(f"Experiment **{experiment}** · tracking URI `{tracking_uri}`")

tab_monitoring, tab_testing = st.tabs(["📈 Monitoring", "🧪 Testing"])

# ---------------------------------------------------------------- monitoring

with tab_monitoring:
    if runs.empty:
        st.info("No finished run in this experiment yet. Run `python train.py` first.")
    else:
        metric_cols = sorted(
            c.removeprefix("metrics.") for c in runs.columns
            if c.startswith("metrics.") and not c.startswith("metrics.baseline_")
        )
        default = metric_cols.index("test_r2") if "test_r2" in metric_cols else 0
        metric = st.sidebar.selectbox("Metric", metric_cols, index=default)
        compare_train = st.sidebar.checkbox(
            "Overlay the train metric (overfitting check)", value=True,
            disabled=not metric.startswith("test_"),
        )

        values = runs[f"metrics.{metric}"]
        best_idx = values.idxmin() if lower_is_better(metric) else values.idxmax()
        last, prev = values.iloc[-1], (values.iloc[-2] if len(values) > 1 else None)

        k1, k2, k3 = st.columns(3)
        k1.metric("Trainings logged", len(runs))
        k2.metric(f"Best {metric}", f"{values[best_idx]:.3f}",
                  help=f"Training {runs.loc[best_idx, 'training']} – {runs.loc[best_idx, 'run_name']}")
        k3.metric(
            f"Last {metric}", f"{last:.3f}",
            delta=None if prev is None else f"{last - prev:+.3f} vs previous",
            delta_color="inverse" if lower_is_better(metric) else "normal",
        )

        # --- metric evolution curve
        fig = go.Figure()
        hover = "<b>%{customdata[0]}</b><br>Training %{x}<br>%{fullData.name}: %{y:.3f}<extra></extra>"
        fig.add_trace(go.Scatter(
            x=runs["training"], y=values, name=metric, mode="lines+markers",
            line=dict(color=SERIES_TEST, width=2), marker=dict(size=9),
            customdata=runs[["run_name"]], hovertemplate=hover,
        ))

        train_metric = metric.replace("test_", "train_", 1)
        show_train = compare_train and metric.startswith("test_") and f"metrics.{train_metric}" in runs
        if show_train:
            fig.add_trace(go.Scatter(
                x=runs["training"], y=runs[f"metrics.{train_metric}"], name=train_metric,
                mode="lines+markers", line=dict(color=SERIES_TRAIN, width=2),
                marker=dict(size=9, symbol="diamond"),
                customdata=runs[["run_name"]], hovertemplate=hover,
            ))

        base_col = "metrics.baseline_" + metric.split("_", 1)[-1]
        if base_col in runs:
            base = runs[base_col].iloc[-1]
            fig.add_hline(y=base, line=dict(color=BASELINE, width=1.5, dash="dash"),
                          annotation_text=f"Baseline (predict mean) = {base:.3f}",
                          annotation_position="top left")

        fig.add_annotation(x=runs.loc[best_idx, "training"], y=values[best_idx],
                           text=f"Best: {values[best_idx]:.2f}", showarrow=True,
                           arrowhead=0, ay=-30 if lower_is_better(metric) else 30)
        fig.update_layout(
            title=f"Evolution of {metric} across trainings",
            xaxis=dict(title="Training #", dtick=1, showgrid=False),
            yaxis=dict(title=metric.removeprefix("test_").removeprefix("train_").upper()),
            hovermode="closest", height=450,
            legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom"),
            showlegend=show_train,
        )
        st.plotly_chart(fig, width="stretch")

        if show_train:
            gap = (runs[f"metrics.{train_metric}"] - runs[f"metrics.{metric}"]).iloc[-1]
            st.caption(f"Train − test gap on the last training: {gap:+.3f}. "
                       "A large gap means the model memorises the training set (overfitting).")

        # --- run table
        st.subheader("All trainings")
        param_cols = [c for c in runs.columns if c.startswith("params.")]
        shown = ["training", "run_name", "start_time", *param_cols,
                 *[f"metrics.{m}" for m in metric_cols]]
        table = runs[shown].rename(columns=lambda c: c.split(".", 1)[-1])
        st.dataframe(table, hide_index=True, width="stretch")

# ---------------------------------------------------------------- testing

def render_results(name: str) -> None:
    cfg = FRAMEWORKS[name]
    tests, meta = load_junit(cfg["report"])
    if tests is None:
        st.info(f"No {name} report found at `{cfg['report']}`. Generate it with:\n\n"
                f"```bash\n{cfg['command']}\n```")
        return
    counts = tests["status"].value_counts()
    n_pass, n_fail, n_skip = (int(counts.get(s, 0)) for s in ("passed", "failed", "skipped"))

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Tests", len(tests))
    c2.metric("✅ Passed", n_pass)
    c3.metric("❌ Failed", n_fail)
    c4.metric("⏭️ Skipped", n_skip)
    c5.metric("Run time", f"{meta['time']:.2f} s")

    if n_fail:
        st.error(f"❌ {n_fail} {name} test(s) failing – the model must not be deployed.")
    else:
        st.success(f"✅ All {name} tests pass.")
    st.caption(f"Report `{cfg['report']}` · updated {meta['updated']:%Y-%m-%d %H:%M} UTC · "
               f"command `{cfg['command']}`")
    shown = tests.assign(status=tests["status"].map(STATUS_ICON))
    st.dataframe(shown, hide_index=True, width="stretch")


def render_comparison() -> None:
    results = {name: load_junit(cfg["report"]) for name, cfg in FRAMEWORKS.items()}
    missing = [n for n, (t, _) in results.items() if t is None]
    if missing:
        st.info("Run both suites to compare them:\n\n```bash\n"
                + "\n".join(FRAMEWORKS[n]["command"] for n in FRAMEWORKS) + "\n```")
        return

    # --- 1. figures
    st.subheader("Same checks, two frameworks")
    rows = {}
    for name, (tests, meta) in results.items():
        stats = code_stats(FRAMEWORKS[name]["source"])
        counts = tests["status"].value_counts()
        rows[name] = {
            "Tests reported": str(len(tests)),
            "Passed": str(int(counts.get("passed", 0))),
            "Failed": str(int(counts.get("failed", 0))),
            "Run time, as measured by the tool": f"{meta['time']:.2f} s",
            "Lines of test code": str(stats["lines"]),
            "Assertions written": str(stats["assertions"]),
        }
    summary = pd.DataFrame(rows)
    summary.index.name = "Measure"
    st.dataframe(summary, width="stretch")
    st.caption(
        "pytest reports 18 tests and unittest 15: pytest's `@parametrize` turns each value into its "
        "own test, while unittest's `subTest` keeps them inside one test. Run times are measured by "
        "each tool: pytest's includes test collection (importing scikit-learn), the unittest runner's "
        "starts after discovery, like unittest's own `Ran N tests in X s`."
    )

    # --- 2. test by test
    st.subheader("Test by test")
    per_fw = []
    for name, (tests, _) in results.items():
        t = tests.assign(base=tests["test"].str.replace(r"\[.*\]$", "", regex=True))
        agg = t.groupby("base").agg(
            status=("status", lambda x: "failed" if (x == "failed").any()
                    else "skipped" if (x == "skipped").all() else "passed"),
            cases=("status", "size"),
            duration=("duration (s)", "sum"),
        )
        agg["status"] = agg["status"].map(STATUS_ICON)
        agg.columns = [f"{name} {c}" for c in ("status", "cases", "duration (s)")]
        per_fw.append(agg)
    mapping = pd.concat(per_fw, axis=1).reset_index(names="test")
    mapping = mapping.fillna({c: "— missing" for c in mapping.columns if c.endswith("status")})
    st.dataframe(mapping, hide_index=True, width="stretch")

    # --- 3. features
    st.subheader("Framework features")
    features = pd.DataFrame([
        ("Installation", "`pip install pytest`", "Built into Python (standard library)"),
        ("Test structure", "Plain functions `def test_...()`", "Methods of a `unittest.TestCase` subclass"),
        ("Assertions", "Plain `assert` with detailed diff on failure", "`self.assertEqual`, `assertLess`, `assertRaises`… (30+ methods)"),
        ("Shared setup", "Fixtures with a scope (`@pytest.fixture(scope=\"module\")`), injected by name", "`setUp` / `setUpClass` / `setUpModule` + module or class attributes"),
        ("One test per value", "`@pytest.mark.parametrize` → one reported test per value", "`with self.subTest(...)` inside a loop → one reported test"),
        ("Float comparison", "`pytest.approx(...)` (also works on dicts and lists)", "`assertAlmostEqual(a, b, places=7)` (one value at a time)"),
        ("Expected exception", "`with pytest.raises(ValueError):`", "`with self.assertRaises(ValueError):`"),
        ("Mocking", "Via `unittest.mock` or the `monkeypatch` fixture", "`unittest.mock` built in"),
        ("XML report for CI", "Built in: `--junitxml`", "Not built in: custom runner (`run_unittest.py`) or `unittest-xml-reporting`"),
        ("Interoperability", "Runs unittest tests too (`pytest tests_unittest`)", "Cannot run pytest-style tests"),
        ("Plugins", "Large ecosystem (coverage, xdist for parallel runs, html reports…)", "None; extend by subclassing runners/results"),
    ], columns=["Feature", "pytest", "unittest"])
    table_md = "| Feature | pytest | unittest |\n|---|---|---|\n" + "\n".join(
        f"| **{f}** | {p} | {u} |" for f, p, u in features.itertuples(index=False))
    st.markdown(table_md)

    # --- 4. same test, two syntaxes
    st.subheader("Same test, two syntaxes")
    examples = {
        "Invalid values must raise an error": (
            '@pytest.mark.parametrize("bad_size", [0, 1, -0.2, 1.5])\n'
            "def test_invalid_test_size_raises(bad_size):\n"
            "    with pytest.raises(ValueError):\n"
            "        load_data(test_size=bad_size)",
            "def test_invalid_test_size_raises(self):\n"
            "    for bad_size in (0, 1, -0.2, 1.5):\n"
            "        with self.subTest(test_size=bad_size):\n"
            "            with self.assertRaises(ValueError):\n"
            "                load_data(test_size=bad_size)",
        ),
        "Shared trained model": (
            '@pytest.fixture(scope="module")\n'
            "def trained(data):\n"
            "    X_train, X_test, y_train, y_test = data\n"
            "    return train_and_evaluate(FAST_PARAMS, X_train, X_test, y_train, y_test)\n\n"
            "def test_minimum_r2_on_test_set(trained):\n"
            "    _, _, test_m = trained\n"
            '    assert test_m["r2"] > 0.3',
            "def setUpModule():\n"
            "    global DATA, TRAINED\n"
            "    DATA = load_data()\n"
            "    TRAINED = train_and_evaluate(FAST_PARAMS, *DATA)  # simplified\n\n"
            "class TestMetrics(unittest.TestCase):\n"
            "    def test_minimum_r2_on_test_set(self):\n"
            "        _, _, test_m = TRAINED\n"
            '        self.assertGreater(test_m["r2"], 0.3)',
        ),
        "Reproducibility with float tolerance": (
            "assert m1 == pytest.approx(m2, rel=1e-9)",
            "for metric in m1:\n"
            "    with self.subTest(metric=metric):\n"
            "        self.assertAlmostEqual(m1[metric], m2[metric], places=7)",
        ),
    }
    choice = st.selectbox("Example", list(examples))
    left, right = st.columns(2)
    left.markdown("**pytest**")
    left.code(examples[choice][0], language="python", wrap_lines=True)
    right.markdown("**unittest**")
    right.code(examples[choice][1], language="python", wrap_lines=True)

    st.info(
        "**In short:** both frameworks check exactly the same things here. pytest is shorter to write "
        "and reads better on failure; unittest needs no installation and is the standard library's "
        "reference. In practice many projects write pytest-style tests, and pytest can still run "
        "existing unittest suites."
    )


with tab_testing:
    sub_pytest, sub_unittest, sub_compare = st.tabs(["pytest", "unittest", "⚖️ pytest vs unittest"])
    with sub_pytest:
        render_results("pytest")
    with sub_unittest:
        render_results("unittest")
    with sub_compare:
        render_comparison()
