"""Daily portfolio simulation with drifting weights, transaction costs and borrow fees.

Conventions
-----------
* Weights are fractions of NAV. Long-only books sum to 1; long-short books are
  +1 long / -1 short (dollar neutral, 2x gross).
* Signals are formed at the close of day t and traded at the close of t+lag
  (the schedule passed in is already keyed by execution date).
* Uninvested cash, including short-sale proceeds, earns the T-bill rate.
  So a long-short book's return is spread + T-bill - borrow fee, and its
  return in excess of T-bills is the spread minus the fee.
* Costs: `cost_bps` per unit of traded notional, charged on every rebalance
  (including the first build) as cost_bps/1e4 * sum(|w_target - w_drifted|).
* Borrow: `borrow_bps_annual` on the short book, charged daily.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BacktestResult:
    daily: pd.DataFrame  # columns: total, excess, gross_excess, cost, borrow, rf, gross_exposure
    rebalances: pd.DataFrame  # one row per execution date: turnover, traded, n_long, n_short
    period_excess: pd.Series  # compounded excess return over each holding period


def target_weights(scores: pd.Series, quantile: float, long_short: bool) -> pd.Series:
    """Equal-weight the top (and, for long-short, bottom) `quantile` of stocks by score."""
    s = scores.dropna()
    n = max(1, int(np.floor(len(s) * quantile)))
    order = s.sort_values(kind="mergesort")  # stable, so ties resolve the same way every run
    w = pd.Series(0.0, index=s.index)
    w[order.index[-n:]] = 1.0 / n
    if long_short:
        w[order.index[:n]] = -1.0 / n
    return w


def equal_weight(eligible: pd.Series) -> pd.Series:
    names = eligible.index[eligible.to_numpy(dtype=bool)]
    return pd.Series(1.0 / len(names), index=names)


def simulate(
    close: pd.DataFrame,
    rf_daily: pd.Series,
    targets: dict[pd.Timestamp, pd.Series],
    cost_bps: float,
    borrow_bps_annual: float = 0.0,
    end: pd.Timestamp | None = None,
) -> BacktestResult:
    if not targets:
        raise ValueError("no rebalances to simulate")
    exec_dates = sorted(targets)
    tickers = list(close.columns)
    col = {t: i for i, t in enumerate(tickers)}
    start = exec_dates[0]
    end = end or close.index[-1]
    dates = close.loc[start:end].index
    # daily returns over the simulated window; a missing return (data gap) counts as 0
    rets = close.pct_change(fill_method=None).loc[dates].fillna(0.0).to_numpy()
    rf = rf_daily.reindex(dates).fillna(0.0).to_numpy()
    tgt_pos = {dates.get_loc(d): targets[d] for d in exec_dates if d in dates}

    n = len(tickers)
    w = np.zeros(n)
    fee_daily = borrow_bps_annual / 1e4 / 252.0
    c = cost_bps / 1e4
    out = np.zeros((len(dates), 7))
    rebal_rows = []
    for i in range(len(dates)):
        gross_ret = 0.0
        borrow = 0.0
        if i > 0:
            cash = 1.0 - w.sum()
            gross_ret = float(w @ rets[i]) + cash * rf[i]
            borrow = fee_daily * float(-w[w < 0].sum())
            w = w * (1.0 + rets[i]) / (1.0 + gross_ret)
        cost = 0.0
        if i in tgt_pos:
            target = np.zeros(n)
            tw = tgt_pos[i]
            target[[col[t] for t in tw.index]] = tw.to_numpy()
            traded = float(np.abs(target - w).sum())
            cost = c * traded
            gross_target = float(np.abs(target).sum())
            rebal_rows.append(
                {
                    "date": dates[i],
                    "traded": traded,
                    "turnover": 0.5 * traded / gross_target if gross_target else 0.0,
                    "n_long": int((target > 0).sum()),
                    "n_short": int((target < 0).sum()),
                }
            )
            w = target
        rf_i = rf[i] if i > 0 else 0.0  # nothing is held before the first close
        total = gross_ret - borrow - cost
        out[i] = [total, total - rf_i, gross_ret - rf_i, cost, borrow, rf_i, np.abs(w).sum()]

    daily = pd.DataFrame(
        out, index=dates, columns=["total", "excess", "gross_excess", "cost", "borrow", "rf", "gross_exposure"]
    )
    rebalances = pd.DataFrame(rebal_rows).set_index("date")
    return BacktestResult(daily=daily, rebalances=rebalances, period_excess=_period_returns(daily, rebalances))


def _period_returns(daily: pd.DataFrame, rebalances: pd.DataFrame) -> pd.Series:
    """Compounded net excess return of each holding period (execution close to next execution close).

    The trading cost paid at an execution is charged to the period it starts.
    """
    starts = rebalances.index.to_numpy()
    # day d's return was earned by the weights set at the last execution strictly before d
    pid = np.searchsorted(starts, daily.index.to_numpy(), side="left") - 1
    before_cost = (daily["excess"] + daily["cost"]).to_numpy()
    held = pd.Series(1.0 + before_cost[pid >= 0]).groupby(pid[pid >= 0]).prod()
    entry_cost = daily["cost"].reindex(rebalances.index).to_numpy()
    out = pd.Series(np.nan, index=rebalances.index)
    out.iloc[held.index.to_numpy()] = held.to_numpy() * (1.0 - entry_cost[held.index.to_numpy()]) - 1.0
    return out.dropna()
