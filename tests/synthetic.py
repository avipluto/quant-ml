"""Synthetic market data for offline tests. No network access is needed anywhere in the test suite."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantml.data import Panel


def make_returns(
    n_stocks: int = 30,
    n_days: int = 1600,
    seed: int = 0,
    reversal: float = 0.0,
    start: str = "2005-01-03",
) -> tuple[pd.DataFrame, pd.Series]:
    """Daily stock and market returns. With reversal > 0, a stock's past 21-day return
    (relative to the cross-section) predicts its next returns with the opposite sign."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n_days)
    m = rng.normal(0.0003, 0.01, n_days)
    beta = rng.uniform(0.6, 1.4, n_stocks)
    eps = rng.normal(0.0, 0.015, (n_days, n_stocks))
    r = m[:, None] * beta + eps
    if reversal:
        for d in range(21, n_days):
            past = r[d - 21 : d].sum(axis=0)
            r[d] += -reversal * (past - past.mean()) / 21.0
    tickers = [f"S{i:03d}" for i in range(n_stocks)]
    return pd.DataFrame(r, index=dates, columns=tickers), pd.Series(m, index=dates, name="SPY")


def make_panel(n_stocks: int = 30, n_days: int = 1600, seed: int = 0, reversal: float = 0.0) -> Panel:
    rets, m = make_returns(n_stocks, n_days, seed, reversal)
    rng = np.random.default_rng(seed + 1)
    close = 50.0 * (1 + rets).cumprod()
    volume = pd.DataFrame(rng.lognormal(14, 0.5, close.shape), index=close.index, columns=close.columns).round()
    market = 100.0 * (1 + m).cumprod()
    rf = pd.Series(0.0001, index=close.index, name="rf")
    return Panel(close=close, volume=volume, market=market, rf_daily=rf)
