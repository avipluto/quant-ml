"""Signal and portfolio metrics. Everything is computed from realised out-of-sample data."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

TRADING_DAYS = 252


def information_coefficient(pred: pd.Series, realized: pd.Series) -> pd.Series:
    """Spearman rank correlation between scores and realised forward returns, one value per date."""
    df = pd.concat({"pred": pred, "real": realized}, axis=1).dropna()

    def _ic(g: pd.DataFrame) -> float:
        if len(g) < 5 or g["pred"].nunique() < 2:
            return np.nan
        return stats.spearmanr(g["pred"], g["real"]).statistic

    return df.groupby(level="date").apply(_ic).dropna().rename("ic")


def ic_summary(ic: pd.Series) -> dict:
    n = len(ic)
    mean, std = float(ic.mean()), float(ic.std(ddof=1))
    return {
        "ic_mean": mean,
        "ic_std": std,
        "icir": mean / std if std > 0 else float("nan"),
        # Rebalances are spaced one horizon apart, so the IC observations do not overlap.
        "ic_t_stat": mean / std * math.sqrt(n) if std > 0 else float("nan"),
        "ic_pct_positive": float((ic > 0).mean()),
        "n_periods": n,
    }


def pick_hit_rate(pred: pd.Series, realized: pd.Series, quantile: float) -> float:
    """Share of top-quantile picks that beat the cross-sectional median forward return,
    pooled with bottom-quantile picks that lagged it."""
    df = pd.concat({"pred": pred, "real": realized}, axis=1).dropna()
    hits, total = 0, 0
    for _, g in df.groupby(level="date"):
        n = max(1, int(np.floor(len(g) * quantile)))
        med = g["real"].median()
        order = g.sort_values("pred", kind="mergesort")
        hits += int((order["real"].iloc[-n:] > med).sum()) + int((order["real"].iloc[:n] < med).sum())
        total += 2 * n
    return hits / total if total else float("nan")


def max_drawdown(returns: pd.Series) -> float:
    wealth = (1 + returns).cumprod()
    return float((wealth / wealth.cummax() - 1).min())


def sharpe(excess: pd.Series, periods: int = TRADING_DAYS) -> float:
    sd = excess.std(ddof=1)
    return float(excess.mean() / sd * math.sqrt(periods)) if sd > 0 else float("nan")


def sharpe_ci(excess: pd.Series, periods: int = TRADING_DAYS, z: float = 1.96) -> tuple[float, float]:
    """Approximate 95% interval from Lo (2002), assuming i.i.d. daily returns."""
    sd = excess.std(ddof=1)
    if sd == 0 or len(excess) < 2:
        return (float("nan"), float("nan"))
    sr = excess.mean() / sd
    se = math.sqrt((1 + 0.5 * sr**2) / len(excess))
    k = math.sqrt(periods)
    return (float((sr - z * se) * k), float((sr + z * se) * k))


def performance(
    daily: pd.DataFrame,
    rebalances: pd.DataFrame | None = None,
    period_excess: pd.Series | None = None,
    rebalances_per_year: float | None = None,
) -> dict:
    """Summary of a backtest's daily `total` and `excess` (over T-bills) returns."""
    total, excess = daily["total"], daily["excess"]
    years = len(total) / TRADING_DAYS
    wealth = float((1 + total).prod())
    lo, hi = sharpe_ci(excess)
    out = {
        "start": str(total.index[0].date()),
        "end": str(total.index[-1].date()),
        "years": years,
        "cagr": wealth ** (1 / years) - 1 if years > 0 else float("nan"),
        "ann_excess_return": float(excess.mean() * TRADING_DAYS),
        "ann_vol": float(excess.std(ddof=1) * math.sqrt(TRADING_DAYS)),
        "sharpe": sharpe(excess),
        "sharpe_ci_low": lo,
        "sharpe_ci_high": hi,
        "max_drawdown": max_drawdown(total),
        "max_drawdown_excess": max_drawdown(excess),
        "ann_cost_drag": float(daily["cost"].sum() / years) if "cost" in daily else 0.0,
    }
    if rebalances is not None and len(rebalances) > 1:
        # skip the first rebalance: building the initial book is not turnover
        avg = float(rebalances["turnover"].iloc[1:].mean())
        out["turnover_per_rebalance"] = avg
        if rebalances_per_year:
            out["turnover_annual"] = avg * rebalances_per_year
    if period_excess is not None and len(period_excess):
        out["hit_rate_periods"] = float((period_excess > 0).mean())
        out["n_holding_periods"] = int(len(period_excess))
    return out
