"""Run configuration.

Every choice that affects results lives here so a run can be reproduced from the
``config`` block saved in ``metrics.json``. The model hyperparameters were fixed
before the first out-of-sample run and were not tuned on test results.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class LGBMParams:
    n_estimators: int = 300
    learning_rate: float = 0.03
    num_leaves: int = 15
    min_child_samples: int = 200
    subsample: float = 0.8
    subsample_freq: int = 1
    colsample_bytree: float = 0.8
    reg_lambda: float = 1.0


@dataclass
class Config:
    # Data
    universe: str = "sp100"
    market_ticker: str = "SPY"
    rate_ticker: str = "^IRX"  # 13-week T-bill yield, used as the risk-free rate
    data_start: str = "2004-01-01"
    # Fixed end date so the published numbers can be reproduced; pass --end to extend.
    data_end: str = "2026-11-30"
    data_dir: Path = Path("data")

    # Labels and schedule (all in trading days)
    horizon: int = 21  # forward-return horizon; equals the holding period
    rebalance_every: int = 21  # trade once every `rebalance_every` trading days
    train_sample_every: int = 5  # training rows are sampled weekly (labels overlap; purging handles it)
    execution_lag: int = 1  # signal at close t, trade at close t+1
    embargo: int = 5  # extra trading days dropped between the last training label and the test start
    min_history: int = 252  # a stock needs this many days of prices before it is eligible

    # Walk-forward
    first_test_year: int = 2010
    retrain_every_years: int = 1
    max_train_years: int | None = None  # None = expanding window

    # Portfolio and costs
    quantile: float = 0.2  # long the top 20%, short the bottom 20%
    cost_bps: float = 10.0  # one-way cost per unit of traded notional (spread + impact + fees)
    borrow_bps_annual: float = 50.0  # stock-borrow fee on the short book
    cost_grid_bps: tuple[float, ...] = (0.0, 5.0, 10.0, 20.0, 40.0)

    # Models
    seed: int = 7
    ridge_alpha: float = 1.0
    lgbm: LGBMParams = field(default_factory=LGBMParams)

    # Extras (diagnostics only; none of them feed back into the headline model)
    run_ablations: bool = True  # feature-group ablation, seed robustness, single-feature baselines
    robustness_seeds: tuple[int, ...] = (1, 2, 3, 4, 5)

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["data_dir"] = str(self.data_dir)
        d["cost_grid_bps"] = list(self.cost_grid_bps)
        d["robustness_seeds"] = list(self.robustness_seeds)
        return d
