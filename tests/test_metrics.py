import numpy as np
import pandas as pd
import pytest

from quantml.metrics import (
    ic_summary,
    information_coefficient,
    max_drawdown,
    performance,
    pick_hit_rate,
    sharpe,
    sharpe_ci,
)


def _panel_index(n_dates: int = 3, n_stocks: int = 10) -> pd.MultiIndex:
    tickers = [f"T{i}" for i in range(n_stocks)]
    return pd.MultiIndex.from_product(
        [pd.bdate_range("2020-01-01", periods=n_dates), tickers], names=["date", "ticker"]
    )


def test_ic_perfect_and_inverted():
    idx = _panel_index()
    real = pd.Series(np.random.default_rng(0).normal(size=len(idx)), index=idx)
    assert information_coefficient(real, real).to_numpy() == pytest.approx([1.0] * 3)
    assert information_coefficient(-real, real).to_numpy() == pytest.approx([-1.0] * 3)


def test_ic_summary_t_stat():
    ic = pd.Series([0.1, 0.0, 0.05, 0.05])
    s = ic_summary(ic)
    assert s["ic_mean"] == pytest.approx(0.05)
    assert s["ic_t_stat"] == pytest.approx(0.05 / ic.std(ddof=1) * 2)
    assert s["ic_pct_positive"] == pytest.approx(0.75)


def test_pick_hit_rate_perfect_scores():
    idx = _panel_index()
    real = pd.Series(np.random.default_rng(0).normal(size=len(idx)), index=idx)
    assert pick_hit_rate(real, real, 0.2) == pytest.approx(1.0)
    assert pick_hit_rate(-real, real, 0.2) == pytest.approx(0.0)


def test_max_drawdown():
    assert max_drawdown(pd.Series([0.1, -0.5, 0.2])) == pytest.approx(-0.5)
    assert max_drawdown(pd.Series([0.01, 0.02])) == pytest.approx(0.0)


def test_sharpe_and_interval():
    r = pd.Series(np.random.default_rng(1).normal(0.0005, 0.01, 2520))
    sr = sharpe(r)
    assert sr == pytest.approx(r.mean() / r.std() * np.sqrt(252))
    lo, hi = sharpe_ci(r)
    assert lo < sr < hi
    # ten years of daily data: the 95% interval is roughly +/- 0.62 in annualised Sharpe
    assert hi - lo == pytest.approx(2 * 1.96 * np.sqrt(252 / 2520), rel=0.05)


def test_performance_keys():
    idx = pd.bdate_range("2020-01-01", periods=300)
    r = pd.Series(np.random.default_rng(2).normal(0.0004, 0.01, len(idx)), index=idx)
    daily = pd.DataFrame({"total": r, "excess": r - 0.0001, "cost": 0.0})
    perf = performance(daily)
    for k in ("cagr", "sharpe", "max_drawdown", "ann_vol", "sharpe_ci_low"):
        assert k in perf
    assert perf["cagr"] == pytest.approx((1 + r).prod() ** (252 / 300) - 1)
