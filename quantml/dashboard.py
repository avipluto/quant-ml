"""Data helpers for the Streamlit app (no Streamlit imports here, so they can be unit-tested)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from quantml.metrics import TRADING_DAYS

MODELS = ["lightgbm", "ridge", "momentum_12_1"]
BENCHMARKS = ["equal_weight_universe", "spy_buy_and_hold"]

LABELS = {
    "lightgbm": "LightGBM",
    "ridge": "Ridge (linear)",
    "momentum_12_1": "12-1 momentum",
    "equal_weight_universe": "Equal-weight universe",
    "spy_buy_and_hold": "SPY buy-and-hold",
}

# Each strategy keeps its colour whatever is selected (colour follows the entity, never its rank).
# Slots 1-5 of the validated categorical palette, in order.
COLORS = {
    "lightgbm": "#257de0",
    "ridge": "#f47230",
    "momentum_12_1": "#00b894",
    "equal_weight_universe": "#f2a600",
    "spy_buy_and_hold": "#ee7fac",
}


@dataclass
class Run:
    path: Path
    metrics: dict
    daily: pd.DataFrame  # daily net returns in excess of T-bills, one column per "<name>:<book>"
    ic: pd.DataFrame  # IC per rebalance, one column per model

    @property
    def config(self) -> dict:
        return self.metrics.get("config", {})

    def strategies(self, book: str) -> list[str]:
        """Strategy names available for a book ('long_short' or 'long_only'), in display order."""
        names = [c.split(":")[0] for c in self.daily.columns if c.endswith(f":{book}")]
        order = MODELS + BENCHMARKS
        return sorted(names, key=lambda n: order.index(n) if n in order else len(order))


def find_runs(root: Path) -> dict[str, Path]:
    """Result folders under `root`: the published `results/` first, then `runs/*`, newest first."""
    found: dict[str, Path] = {}
    published = root / "results"
    if (published / "metrics.json").exists():
        found["Published results (results/)"] = published
    runs_dir = root / "runs"
    if runs_dir.exists():
        runs = [p for p in runs_dir.iterdir() if (p / "metrics.json").exists()]
        for p in sorted(runs, key=lambda p: (p / "metrics.json").stat().st_mtime, reverse=True):
            found[f"runs/{p.name}"] = p
    return found


def load_run(path: Path) -> Run:
    metrics = json.loads((path / "metrics.json").read_text())
    daily = pd.read_csv(path / "daily_excess_returns.csv", index_col=0, parse_dates=True)
    ic = pd.read_csv(path / "ic_by_rebalance.csv", index_col=0, parse_dates=True)
    return Run(path=path, metrics=metrics, daily=daily, ic=ic)


def label(key: str) -> str:
    name, _, book = key.partition(":")
    return LABELS.get(name, name.replace("_", " "))


def growth(returns: pd.Series) -> pd.Series:
    """Growth of $1 invested at the close of the first date (so the curve starts at exactly 1.0)."""
    r = returns.dropna()
    if r.empty:
        return r
    return (1 + r).cumprod() / (1 + r.iloc[0])


def drawdown(returns: pd.Series) -> pd.Series:
    wealth = (1 + returns.dropna()).cumprod()
    return wealth / wealth.cummax() - 1


def rolling_sharpe(returns: pd.Series, window: int = TRADING_DAYS) -> pd.Series:
    mean = returns.rolling(window).mean()
    sd = returns.rolling(window).std(ddof=1)
    return (mean / sd * math.sqrt(TRADING_DAYS)).where(sd > 1e-12)


def window_stats(returns: pd.Series) -> dict:
    """Stats of daily excess returns over whatever window is passed in."""
    r = returns.dropna()
    if len(r) < 2:
        return {"ann_return": np.nan, "ann_vol": np.nan, "sharpe": np.nan, "max_drawdown": np.nan, "days": len(r)}
    sd = r.std(ddof=1)
    return {
        "ann_return": float(r.mean() * TRADING_DAYS),
        "ann_vol": float(sd * math.sqrt(TRADING_DAYS)),
        "sharpe": float(r.mean() / sd * math.sqrt(TRADING_DAYS)) if sd > 0 else np.nan,
        "max_drawdown": float(drawdown(r).min()),
        "days": len(r),
    }


def rolling_ic(ic: pd.Series, periods: int = 12) -> pd.Series:
    return ic.rolling(periods, min_periods=periods).mean()


def data_cache_status(data_dir: Path, start: str, end: str, tickers: list[str]) -> str:
    """'ready' if the cache matches the request, 'mismatch' if a different cache exists, else 'missing'."""
    meta_path = data_dir / "meta.json"
    if not (meta_path.exists() and (data_dir / "close.parquet").exists()):
        return "missing"
    meta = json.loads(meta_path.read_text())
    want = {"start": start, "end": end, "tickers": sorted(set(tickers))}
    return "ready" if {k: meta.get(k) for k in want} == want else "mismatch"
