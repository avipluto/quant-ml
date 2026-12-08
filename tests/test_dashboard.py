"""Dashboard helpers, plus a smoke test that renders the Streamlit app on the committed results."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantml import dashboard as dash

ROOT = Path(__file__).resolve().parents[1]
DATES = pd.bdate_range("2020-01-01", periods=600)


def test_growth_starts_at_one_and_compounds():
    g = dash.growth(pd.Series([0.10, 0.10, -0.50], index=DATES[:3]))
    assert g.tolist() == pytest.approx([1.0, 1.10, 0.55])


def test_growth_of_empty_series_is_empty():
    assert dash.growth(pd.Series(dtype=float)).empty


def test_drawdown_is_the_fall_from_the_running_peak():
    dd = dash.drawdown(pd.Series([0.10, -0.50, 0.20], index=DATES[:3]))
    assert dd.tolist() == pytest.approx([0.0, -0.50, 0.5 * 1.2 - 1])


def test_window_stats_match_a_hand_computation():
    r = pd.Series(np.random.default_rng(0).normal(0.0005, 0.01, len(DATES)), index=DATES)
    s = dash.window_stats(r)
    assert s["days"] == len(DATES)
    assert s["ann_return"] == pytest.approx(r.mean() * 252)
    assert s["ann_vol"] == pytest.approx(r.std() * math.sqrt(252))
    assert s["sharpe"] == pytest.approx(r.mean() / r.std() * math.sqrt(252))
    assert s["max_drawdown"] == pytest.approx(dash.drawdown(r).min())


def test_window_stats_on_too_short_a_window_are_nan():
    s = dash.window_stats(pd.Series([0.01]))
    assert s["days"] == 1 and math.isnan(s["sharpe"])


def test_rolling_sharpe_needs_a_full_year_and_some_volatility():
    flat = pd.Series(0.001, index=DATES)
    assert dash.rolling_sharpe(flat).isna().all()
    noisy = pd.Series(np.random.default_rng(1).normal(0, 0.01, len(DATES)), index=DATES)
    rs = dash.rolling_sharpe(noisy)
    assert rs.iloc[:251].isna().all() and rs.iloc[251:].notna().all()


def test_label():
    assert dash.label("lightgbm:long_short") == "LightGBM"
    assert dash.label("some_new_model:long_only") == "some new model"


def test_find_runs_puts_published_first_then_newest(tmp_path):
    for i, name in enumerate(["results", "runs/old", "runs/new"]):
        (tmp_path / name).mkdir(parents=True)
        metrics = tmp_path / name / "metrics.json"
        metrics.write_text("{}")
        os.utime(metrics, (1_700_000_000 + i, 1_700_000_000 + i))
    (tmp_path / "runs/unfinished").mkdir()  # no metrics.json: not listed
    assert list(dash.find_runs(tmp_path)) == ["Published results (results/)", "runs/new", "runs/old"]
    assert dash.find_runs(tmp_path / "nowhere") == {}


def test_data_cache_status(tmp_path):
    tickers = ["AAA", "BBB"]
    assert dash.data_cache_status(tmp_path, "2004-01-01", "2026-11-30", tickers) == "missing"
    (tmp_path / "close.parquet").write_bytes(b"")
    meta = {"start": "2004-01-01", "end": "2026-11-30", "tickers": ["BBB", "AAA"]}
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    assert dash.data_cache_status(tmp_path, "2004-01-01", "2026-11-30", tickers) == "mismatch"  # unsorted list
    meta["tickers"] = sorted(meta["tickers"])
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    assert dash.data_cache_status(tmp_path, "2004-01-01", "2026-11-30", tickers) == "ready"
    assert dash.data_cache_status(tmp_path, "2004-01-01", "2025-12-31", tickers) == "mismatch"


def test_published_results_load_with_every_strategy():
    run = dash.load_run(ROOT / "results")
    assert run.strategies("long_short") == dash.MODELS
    assert run.strategies("long_only") == dash.MODELS + dash.BENCHMARKS
    assert list(run.ic.columns) == dash.MODELS
    assert isinstance(run.daily.index, pd.DatetimeIndex) and run.daily.index.is_monotonic_increasing


def test_app_renders_the_published_results():
    pytest.importorskip("streamlit")
    pytest.importorskip("plotly")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=120).run()
    assert not at.exception, at.exception
    assert at.title[0].value.startswith("Can a model rank stocks")

    # The headline tiles show the saved numbers, not recomputed ones.
    saved = json.loads((ROOT / "results" / "metrics.json").read_text())
    ls = saved["strategies"]["lightgbm:long_short"]
    assert at.metric[0].value == f"{ls['sharpe']:.2f}"
    assert at.metric[3].value == f"{saved['signals']['lightgbm']['ic_mean']:.4f}"

    at.radio(key="perf_book").set_value("long_only").run()
    assert not at.exception, at.exception
    assert any("survivors" in w.value for w in at.warning)
