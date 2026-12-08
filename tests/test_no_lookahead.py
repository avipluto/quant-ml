"""Leakage tests: features, labels, splits and execution timing."""

import numpy as np
import pandas as pd

from quantml.backtest import simulate
from quantml.features import FEATURES, compute_features
from quantml.labels import forward_returns
from quantml.pipeline import make_targets
from quantml.splits import schedule, walk_forward
from tests.synthetic import make_panel


def test_features_do_not_use_future_prices():
    panel = make_panel(n_stocks=12, n_days=700, seed=1)
    cut = panel.close.index[500]
    before = compute_features(panel)

    rng = np.random.default_rng(99)
    future = panel.close.index > cut
    shocked_close = panel.close.copy()
    shocked_close.loc[future] *= rng.uniform(0.5, 2.0, size=shocked_close.loc[future].shape)
    shocked_vol = panel.volume.copy()
    shocked_vol.loc[future] *= 10
    shocked_mkt = panel.market.copy()
    shocked_mkt.loc[future] *= 3
    after = compute_features(
        type(panel)(close=shocked_close, volume=shocked_vol, market=shocked_mkt, rf_daily=panel.rf_daily)
    )
    for name in FEATURES:
        a, b = before[name].loc[:cut], after[name].loc[:cut]
        pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-12, obj=name)
        # and the shock is visible after the cut, so the test is not vacuous
    assert not before["rev_5d"].loc[future].equals(after["rev_5d"].loc[future])


def test_label_is_return_from_execution_close_over_horizon():
    panel = make_panel(n_stocks=5, n_days=200, seed=2)
    close = panel.close
    fwd = forward_returns(close, horizon=21, lag=1)
    t = 50
    expected = close.iloc[t + 1 + 21] / close.iloc[t + 1] - 1
    pd.testing.assert_series_equal(fwd.iloc[t], expected, check_names=False)
    # the label at t does not depend on the price at t or earlier
    bumped = close.copy()
    bumped.iloc[: t + 1] *= 1.7
    pd.testing.assert_series_equal(forward_returns(bumped, 21, 1).iloc[t], fwd.iloc[t])
    # the last lag + horizon rows have no label
    assert fwd.iloc[-22:].isna().all().all()
    assert fwd.iloc[-23].notna().all()


def test_walk_forward_purges_overlapping_labels():
    cal = pd.bdate_range("2005-01-03", periods=2000)
    horizon, lag, embargo = 21, 1, 5
    train = schedule(cal, cal[0], 5, last_offset=lag + horizon)
    test = schedule(cal, "2008-01-01", 21, last_offset=lag)
    folds = walk_forward(cal, train, test, horizon, lag, embargo, first_test_year=2008)
    assert len(folds) >= 4
    pos = pd.Series(np.arange(len(cal)), index=cal)
    seen = []
    for f in folds:
        p0 = pos[f.fit_date]
        assert f.fit_date == f.test_dates[0]
        # every training label ends (plus embargo) on or before the fit date
        assert (pos[f.train_dates].to_numpy() + lag + horizon + embargo <= p0).all()
        # and the purge is tight: the next sampled date would have been leaky
        nxt = train[train > f.train_dates[-1]]
        if len(nxt):
            assert pos[nxt[0]] + lag + horizon + embargo > p0
        seen.extend(f.test_dates)
    # test blocks do not overlap and cover every test date from the first fold on
    assert len(seen) == len(set(seen))
    assert pd.DatetimeIndex(seen).equals(test[test >= folds[0].fit_date])


def test_backtest_earns_the_label_window():
    """Scoring with the true forward label must make money: the P&L window equals the label window."""
    panel = make_panel(n_stocks=20, n_days=600, seed=3)
    fwd = forward_returns(panel.close, 21, 1)
    dates = schedule(panel.close.index, panel.close.index[300], 21, last_offset=22)
    scores = fwd.loc[dates].stack(future_stack=True)
    scores.index.names = ["date", "ticker"]
    targets = make_targets(scores, panel.close.index, lag=1, quantile=0.2, long_short=True)
    bt = simulate(panel.close, panel.rf_daily, targets, cost_bps=0.0)
    assert (bt.period_excess.iloc[:-1] > 0).all()


def test_return_before_execution_is_not_earned():
    """A score equal to the day-(t+1) return is known only after the execution close, so it must earn ~nothing."""
    panel = make_panel(n_stocks=40, n_days=1500, seed=4)
    gap = panel.close.shift(-1) / panel.close - 1  # close t -> close t+1, i.e. before we trade
    fwd = forward_returns(panel.close, 21, 1)
    dates = schedule(panel.close.index, panel.close.index[260], 21, last_offset=22)
    cheat_gap = gap.loc[dates].stack(future_stack=True)
    cheat_fwd = fwd.loc[dates].stack(future_stack=True)
    for s in (cheat_gap, cheat_fwd):
        s.index.names = ["date", "ticker"]

    def ann(scores):
        targets = make_targets(scores, panel.close.index, lag=1, quantile=0.2, long_short=True)
        return simulate(panel.close, panel.rf_daily, targets, cost_bps=0.0).daily["excess"].mean() * 252

    assert abs(ann(cheat_gap)) < 0.05
    assert ann(cheat_fwd) > 1.0
