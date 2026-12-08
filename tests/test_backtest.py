import numpy as np
import pandas as pd
import pytest

from quantml.backtest import equal_weight, simulate, target_weights


def _prices(rets: dict[str, list[float]], start="2020-01-01") -> pd.DataFrame:
    r = pd.DataFrame(rets, index=pd.bdate_range(start, periods=len(next(iter(rets.values())))))
    return 100 * (1 + r).cumprod()


def test_target_weights_long_short():
    scores = pd.Series(np.arange(10.0), index=[f"T{i}" for i in range(10)])
    w = target_weights(scores, quantile=0.2, long_short=True)
    assert w[w > 0].index.tolist() == ["T8", "T9"]
    assert w[w < 0].index.tolist() == ["T0", "T1"]
    assert w.sum() == pytest.approx(0.0)
    assert w.abs().sum() == pytest.approx(2.0)
    lo = target_weights(scores, quantile=0.2, long_short=False)
    assert lo.sum() == pytest.approx(1.0) and (lo >= 0).all()


def test_target_weights_ignores_missing_scores():
    scores = pd.Series([3.0, np.nan, 1.0, 2.0, 0.0], index=list("abcde"))
    w = target_weights(scores, quantile=0.25, long_short=True)
    assert "b" not in w.index
    assert w["a"] == 1.0 and w["e"] == -1.0


def test_buy_and_hold_single_stock_matches_returns_and_charges_entry_cost():
    rets = [0.0, 0.01, -0.02, 0.03, 0.005]
    close = _prices({"A": rets})
    rf = pd.Series(0.0, index=close.index)
    bt = simulate(close, rf, {close.index[0]: pd.Series({"A": 1.0})}, cost_bps=10.0)
    assert bt.daily["cost"].iloc[0] == pytest.approx(0.001)
    np.testing.assert_allclose(bt.daily["total"].iloc[1:], rets[1:], atol=1e-12)
    assert bt.rebalances["traded"].iloc[0] == pytest.approx(1.0)


def test_unchanged_target_costs_only_the_drift():
    close = _prices({"A": [0.0, 0.0, 0.0, 0.0], "B": [0.0, 0.0, 0.0, 0.0]})
    rf = pd.Series(0.0, index=close.index)
    w = pd.Series({"A": 0.5, "B": 0.5})
    bt = simulate(close, rf, {close.index[0]: w, close.index[2]: w}, cost_bps=10.0)
    assert bt.daily["cost"].iloc[2] == pytest.approx(0.0)


def test_full_switch_is_100pct_turnover():
    close = _prices({"A": [0.0] * 5, "B": [0.0] * 5})
    rf = pd.Series(0.0, index=close.index)
    targets = {close.index[0]: pd.Series({"A": 1.0}), close.index[2]: pd.Series({"B": 1.0})}
    bt = simulate(close, rf, targets, cost_bps=20.0)
    assert bt.rebalances["traded"].iloc[1] == pytest.approx(2.0)
    assert bt.rebalances["turnover"].iloc[1] == pytest.approx(1.0)
    assert bt.daily["cost"].iloc[2] == pytest.approx(0.004)


def test_long_short_cash_earns_rf_and_pays_borrow():
    close = _prices({"A": [0.0, 0.02, 0.01], "B": [0.0, -0.01, 0.01]})
    rf = pd.Series(0.0002, index=close.index)
    targets = {close.index[0]: pd.Series({"A": 1.0, "B": -1.0})}
    bt = simulate(close, rf, targets, cost_bps=0.0, borrow_bps_annual=252.0)  # 1 bp/day on 1.0 short
    # day 1: long +2%, short -(-1%) = +3% spread, plus T-bill on the cash, minus 1 bp borrow
    assert bt.daily["total"].iloc[1] == pytest.approx(0.03 + 0.0002 - 0.0001)
    assert bt.daily["excess"].iloc[1] == pytest.approx(0.03 - 0.0001)


def test_weights_drift_between_rebalances():
    close = _prices({"A": [0.0, 0.10, 0.0], "B": [0.0, 0.0, 0.10]})
    rf = pd.Series(0.0, index=close.index)
    bt = simulate(close, rf, {close.index[0]: pd.Series({"A": 0.5, "B": 0.5})}, cost_bps=0.0)
    # after day 1, A is 0.55/1.05 of the book; day 2 return = B's weight * 10%
    assert bt.daily["total"].iloc[2] == pytest.approx(0.5 / 1.05 * 0.10)


def test_period_returns_compound_daily_returns():
    rets = {"A": [0.0, 0.01, 0.02, -0.01, 0.03, 0.0]}
    close = _prices(rets)
    rf = pd.Series(0.0, index=close.index)
    w = pd.Series({"A": 1.0})
    bt = simulate(close, rf, {close.index[0]: w, close.index[3]: w}, cost_bps=0.0)
    assert bt.period_excess.iloc[0] == pytest.approx(1.01 * 1.02 * 0.99 - 1)
    assert bt.period_excess.iloc[1] == pytest.approx(1.03 * 1.0 - 1)


def test_equal_weight():
    w = equal_weight(pd.Series([True, False, True, True], index=list("abcd")))
    assert w.index.tolist() == ["a", "c", "d"]
    assert w.sum() == pytest.approx(1.0)
