"""End-to-end experiment: features -> labels -> purged walk-forward -> backtests -> metrics."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from quantml.backtest import equal_weight, simulate, target_weights
from quantml.config import Config
from quantml.data import Panel
from quantml.features import FEATURE_GROUPS, FEATURES, compute_features, eligibility, feature_matrix
from quantml.labels import forward_returns
from quantml.metrics import TRADING_DAYS, ic_summary, information_coefficient, performance, pick_hit_rate
from quantml.models import FactorModel, LightGBMModel, RidgeModel
from quantml.splits import Fold, schedule, walk_forward

log = logging.getLogger(__name__)


@dataclass
class Dataset:
    calendar: pd.DatetimeIndex
    elig: pd.DataFrame
    fwd: pd.DataFrame  # forward returns aligned at signal date (wide)
    X_train: pd.DataFrame  # ranked features on training-candidate dates (long)
    y_train: pd.Series  # cross-sectional rank of the forward return
    X_test: pd.DataFrame  # ranked features on test signal dates (long)
    fwd_test: pd.Series  # realised forward return on test signal dates (long; NaN at the very end)
    folds: list[Fold]


@dataclass
class Results:
    summary: dict
    daily: dict[str, pd.DataFrame] = field(default_factory=dict)  # strategy -> daily backtest frame
    ic: dict[str, pd.Series] = field(default_factory=dict)  # model -> IC per test date
    predictions: dict[str, pd.Series] = field(default_factory=dict)


def prepare(panel: Panel, cfg: Config) -> Dataset:
    cal = panel.close.index
    feats = compute_features(panel)
    elig = eligibility(panel, cfg.min_history)
    fwd = forward_returns(panel.close, cfg.horizon, cfg.execution_lag)

    train_dates = schedule(cal, cal[0], cfg.train_sample_every, last_offset=cfg.execution_lag + cfg.horizon)
    test_dates = schedule(cal, f"{cfg.first_test_year}-01-01", cfg.rebalance_every, last_offset=cfg.execution_lag)

    X_train = feature_matrix(feats, elig, train_dates)
    fwd_train = fwd.loc[train_dates].where(elig.loc[train_dates])
    y_rank = (fwd_train.rank(axis=1, pct=True) - 0.5).stack(future_stack=True).rename("y")
    y_rank.index.names = ["date", "ticker"]
    y_train = y_rank.reindex(X_train.index)
    keep = y_train.notna()
    X_train, y_train = X_train[keep], y_train[keep]

    X_test = feature_matrix(feats, elig, test_dates)
    fwd_test = fwd.loc[test_dates].stack(future_stack=True).rename("fwd")
    fwd_test.index.names = ["date", "ticker"]
    fwd_test = fwd_test.reindex(X_test.index)

    folds = walk_forward(
        cal,
        pd.DatetimeIndex(X_train.index.get_level_values("date").unique()),
        test_dates,
        horizon=cfg.horizon,
        lag=cfg.execution_lag,
        embargo=cfg.embargo,
        first_test_year=cfg.first_test_year,
        retrain_every_years=cfg.retrain_every_years,
        max_train_years=cfg.max_train_years,
    )
    return Dataset(cal, elig, fwd, X_train, y_train, X_test, fwd_test, folds)


def predict_walk_forward(
    ds: Dataset, make_model: Callable[[], object], features: list[str]
) -> tuple[pd.Series, pd.DataFrame]:
    """Fit one model per fold on purged past data, score that fold's test dates."""
    train_dates = ds.X_train.index.get_level_values("date")
    test_dates = ds.X_test.index.get_level_values("date")
    preds, importances = [], {}
    for fold in ds.folds:
        model = make_model()
        if getattr(model, "trainable", True):
            tr = train_dates.isin(fold.train_dates)
            model.fit(ds.X_train.loc[tr, features], ds.y_train[tr])
        te = test_dates.isin(fold.test_dates)
        Xte = ds.X_test.loc[te, features]
        preds.append(pd.Series(model.predict(Xte), index=Xte.index, name="score"))
        if hasattr(model, "feature_importance"):
            importances[fold.fit_date] = model.feature_importance(features)
    return pd.concat(preds), pd.DataFrame(importances).T


def make_targets(
    scores: pd.Series, calendar: pd.DatetimeIndex, lag: int, quantile: float, long_short: bool
) -> dict[pd.Timestamp, pd.Series]:
    """Signal-date scores -> target weights keyed by execution date (signal + lag)."""
    pos = pd.Series(np.arange(len(calendar)), index=calendar)
    out = {}
    for date, s in scores.groupby(level="date"):
        exec_date = calendar[pos[date] + lag]
        out[exec_date] = target_weights(s.droplevel("date"), quantile, long_short)
    return out


def market_buy_and_hold(panel: Panel, start: pd.Timestamp) -> pd.DataFrame:
    r = panel.market.pct_change(fill_method=None).loc[start:].fillna(0.0)
    r.iloc[0] = 0.0  # bought at the first close
    rf = panel.rf_daily.reindex(r.index).fillna(0.0)
    rf.iloc[0] = 0.0
    return pd.DataFrame(
        {
            "total": r,
            "excess": r - rf,
            "gross_excess": r - rf,
            "cost": 0.0,
            "borrow": 0.0,
            "rf": rf,
            "gross_exposure": 1.0,
        }
    )


def book_exposures(pred: pd.Series, X: pd.DataFrame, quantile: float) -> dict[str, float]:
    """Average feature rank of the long leg minus the short leg (ranks are in (-0.5, 0.5], so -1..1).

    Shows what a signal is really betting on, e.g. +0.4 on log_dollar_vol_63 = long the biggest stocks.
    """
    df = X.join(pred.rename("score"), how="inner")
    rows = []
    for _, g in df.groupby(level="date"):
        n = max(1, int(np.floor(len(g) * quantile)))
        g = g.sort_values("score", kind="mergesort")
        rows.append(g[X.columns].iloc[-n:].mean() - g[X.columns].iloc[:n].mean())
    return {k: float(v) for k, v in pd.DataFrame(rows).mean().items()}


def market_exposure(excess: pd.Series, market_excess: pd.Series) -> dict:
    """CAPM regression of daily excess returns on the market's: beta, correlation, annualised alpha and its t-stat."""
    both = pd.concat({"s": excess, "m": market_excess}, axis=1).dropna()
    var_m = both["m"].var(ddof=1)
    if len(both) < 3 or var_m == 0:
        return {
            "beta_to_market": float("nan"),
            "corr_to_market": float("nan"),
            "alpha_ann": float("nan"),
            "alpha_t_stat": float("nan"),
        }
    beta = both["s"].cov(both["m"]) / var_m
    resid = both["s"] - beta * both["m"]
    alpha, sd = resid.mean(), resid.std(ddof=1)
    return {
        "beta_to_market": float(beta),
        "corr_to_market": float(both["s"].corr(both["m"])),
        "alpha_ann": float(alpha * TRADING_DAYS),
        "alpha_t_stat": float(alpha / sd * np.sqrt(len(resid))) if sd > 1e-12 else float("nan"),
    }


def _signal_stats(pred: pd.Series, ds: Dataset, quantile: float) -> tuple[dict, pd.Series]:
    ic = information_coefficient(pred, ds.fwd_test)
    s = ic_summary(ic)
    s["pick_hit_rate"] = pick_hit_rate(pred, ds.fwd_test, quantile)
    return s, ic


def run(panel: Panel, cfg: Config, progress: Callable[[str], None] = print) -> Results:
    t_start, cpu_start = time.time(), time.process_time()

    def say(msg: str) -> None:
        progress(f"[{time.time() - t_start:5.0f}s] {msg}")

    say("building features and labels")
    ds = prepare(panel, cfg)
    if not ds.folds:
        raise RuntimeError("no walk-forward folds; check the date range and first_test_year")
    say(
        f"{len(ds.X_train):,} training rows, {len(ds.X_test):,} test rows, "
        f"{len(ds.folds)} walk-forward folds ({ds.folds[0].fit_date.date()} .. {ds.folds[-1].fit_date.date()})"
    )
    rpy = TRADING_DAYS / cfg.rebalance_every

    models: dict[str, Callable[[], object]] = {
        "lightgbm": lambda: LightGBMModel(cfg.lgbm, cfg.seed),
        "ridge": lambda: RidgeModel(cfg.ridge_alpha),
        "momentum_12_1": lambda: FactorModel("mom_12_1", 1.0, "momentum_12_1"),
    }

    res = Results(summary={})
    signals, strategies, cost_sens, ic_by_year, exposures = {}, {}, {}, {}, {}
    importance = None
    first_exec = None
    for name, make in models.items():
        say(f"walk-forward: {name}")
        pred, imp = predict_walk_forward(ds, make, FEATURES)
        res.predictions[name] = pred
        if name == "lightgbm":
            importance = imp
        stats, ic = _signal_stats(pred, ds, cfg.quantile)
        signals[name] = stats
        exposures[name] = book_exposures(pred, ds.X_test, cfg.quantile)
        res.ic[name] = ic
        ic_by_year[name] = {int(y): float(v) for y, v in ic.groupby(ic.index.year).mean().items()}

        for book, long_short in (("long_short", True), ("long_only", False)):
            targets = make_targets(pred, ds.calendar, cfg.execution_lag, cfg.quantile, long_short)
            first_exec = first_exec or min(targets)
            borrow = cfg.borrow_bps_annual if long_short else 0.0
            bt = simulate(panel.close, panel.rf_daily, targets, cfg.cost_bps, borrow)
            key = f"{name}:{book}"
            strategies[key] = performance(bt.daily, bt.rebalances, bt.period_excess, rpy)
            res.daily[key] = bt.daily
            cost_sens[key] = {}
            for bps in cfg.cost_grid_bps:
                bt_c = simulate(panel.close, panel.rf_daily, targets, bps, borrow)
                perf = performance(bt_c.daily)
                cost_sens[key][str(bps)] = {"sharpe": perf["sharpe"], "ann_excess_return": perf["ann_excess_return"]}

    # Benchmarks
    say("benchmarks: equal-weight universe, SPY buy-and-hold")
    test_signal_dates = pd.DatetimeIndex(ds.X_test.index.get_level_values("date").unique())
    pos = pd.Series(np.arange(len(ds.calendar)), index=ds.calendar)
    ew_targets = {ds.calendar[pos[d] + cfg.execution_lag]: equal_weight(ds.elig.loc[d]) for d in test_signal_dates}
    bt_ew = simulate(panel.close, panel.rf_daily, ew_targets, cfg.cost_bps)
    strategies["equal_weight_universe:long_only"] = performance(bt_ew.daily, bt_ew.rebalances, bt_ew.period_excess, rpy)
    res.daily["equal_weight_universe:long_only"] = bt_ew.daily
    spy = market_buy_and_hold(panel, first_exec)
    strategies[f"{cfg.market_ticker.lower()}_buy_and_hold:long_only"] = performance(spy)
    res.daily[f"{cfg.market_ticker.lower()}_buy_and_hold:long_only"] = spy

    # Long-only books are also judged against the equal-weight universe they pick from.
    ew_ex = bt_ew.daily["total"]
    for key in list(strategies):
        if key.endswith(":long_only") and key in res.daily and not key.startswith("equal_weight"):
            active = (res.daily[key]["total"] - ew_ex.reindex(res.daily[key].index)).dropna()
            te = float(active.std(ddof=1) * np.sqrt(TRADING_DAYS))
            strategies[key]["active_return_vs_ew"] = float(active.mean() * TRADING_DAYS)
            strategies[key]["tracking_error_vs_ew"] = te
            ir = float(active.mean() * TRADING_DAYS / te) if te else float("nan")
            strategies[key]["information_ratio_vs_ew"] = ir

    # Market exposure: is a "market-neutral" book quietly a bet on (or against) the market?
    mkt = spy["excess"]
    for key, daily in res.daily.items():
        strategies[key].update(market_exposure(daily["excess"], mkt))

    def long_short_check(pred: pd.Series) -> dict:
        stats, _ = _signal_stats(pred, ds, cfg.quantile)
        targets = make_targets(pred, ds.calendar, cfg.execution_lag, cfg.quantile, True)
        bt = simulate(panel.close, panel.rf_daily, targets, cfg.cost_bps, cfg.borrow_bps_annual)
        perf = performance(bt.daily)
        expo = market_exposure(bt.daily["excess"], mkt)
        return {
            "ic_mean": stats["ic_mean"],
            "ic_t_stat": stats["ic_t_stat"],
            "long_short_sharpe": perf["sharpe"],
            "long_short_ann_excess_return": perf["ann_excess_return"],
            "beta_to_market": expo["beta_to_market"],
            "alpha_ann": expo["alpha_ann"],
            "alpha_t_stat": expo["alpha_t_stat"],
        }

    ablations, seeds, univariate = {}, {}, {}
    if cfg.run_ablations:
        for group, cols in FEATURE_GROUPS.items():
            feats = [f for f in FEATURES if f not in cols]
            say(f"ablation: lightgbm without '{group}' features")
            pred, _ = predict_walk_forward(ds, lambda: LightGBMModel(cfg.lgbm, cfg.seed), feats)
            ablations[f"without_{group}"] = long_short_check(pred)
        for seed in cfg.robustness_seeds:
            say(f"robustness: lightgbm with seed {seed}")
            pred, _ = predict_walk_forward(ds, lambda s=seed: LightGBMModel(cfg.lgbm, s), FEATURES)
            seeds[str(seed)] = long_short_check(pred)
        say("baselines: every feature on its own")
        for f in FEATURES:
            pred, _ = predict_walk_forward(ds, lambda f=f: FactorModel(f, 1.0), FEATURES)
            univariate[f] = long_short_check(pred)

    # Stability: split the out-of-sample rebalances into two equal halves (a neutral split, not a chosen date).
    mid = test_signal_dates[len(test_signal_dates) // 2]
    mid_exec = ds.calendar[pos[mid] + cfg.execution_lag]
    subperiods = {"split_signal_date": str(mid.date()), "models": {}}
    for name in models:
        ic, daily = res.ic[name], res.daily[f"{name}:long_short"]
        halves = {
            "first_half": (ic[ic.index < mid], daily[daily.index < mid_exec]),
            "second_half": (ic[ic.index >= mid], daily[daily.index >= mid_exec]),
        }
        subperiods["models"][name] = {}
        for half, (ic_h, d_h) in halves.items():
            perf = performance(d_h)
            subperiods["models"][name][half] = {
                "start": perf["start"],
                "end": perf["end"],
                "ic_mean": float(ic_h.mean()),
                "ic_t_stat": ic_summary(ic_h)["ic_t_stat"],
                "long_short_sharpe": perf["sharpe"],
                "long_short_ann_excess_return": perf["ann_excess_return"],
            }

    imp_share = (importance.div(importance.sum(axis=1), axis=0)).mean().sort_values(ascending=False)
    res.summary = {
        "signals": signals,
        "ic_by_year": ic_by_year,
        "strategies": strategies,
        "cost_sensitivity": cost_sens,
        "ablations": ablations,
        "seed_robustness": seeds,
        "subperiods": subperiods,
        "single_feature_baselines": univariate,
        "long_minus_short_exposures": exposures,
        "feature_importance_gain_share": {k: float(v) for k, v in imp_share.items()},
        "folds": [
            {
                "fit_date": str(f.fit_date.date()),
                "train_first": str(f.train_dates[0].date()),
                "train_last": str(f.train_dates[-1].date()),
                "n_train_dates": len(f.train_dates),
                "n_test_dates": len(f.test_dates),
            }
            for f in ds.folds
        ],
        "sample_sizes": {
            "train_rows_total": int(len(ds.X_train)),
            "test_rows": int(len(ds.X_test)),
            "test_signal_dates": int(len(test_signal_dates)),
            "avg_stocks_per_test_date": float(ds.X_test.groupby(level="date").size().mean()),
        },
        "runtime_seconds": round(time.time() - t_start, 1),
        "cpu_seconds": round(time.process_time() - cpu_start, 1),
    }
    return res
