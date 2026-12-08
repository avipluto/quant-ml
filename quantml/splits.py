"""Walk-forward splits with purging and an embargo.

Training rows are signal dates whose labels overlap in time (weekly samples,
21-day labels). For a test block starting at signal date t0, a training row at
date s is kept only if its label is fully observed by t0 plus an embargo:

    pos(s) + lag + horizon + embargo <= pos(t0)

so no training label uses a price the model could not have seen when it was fit.
Because every training row is earlier than every test row, there is no leakage
from the future into training; the embargo is an extra safety margin.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Fold:
    fit_date: pd.Timestamp  # first test signal date; the model only knows prices up to here
    train_dates: pd.DatetimeIndex
    test_dates: pd.DatetimeIndex


def schedule(calendar: pd.DatetimeIndex, start: pd.Timestamp | str, every: int, last_offset: int = 0):
    """Every `every`-th trading day from `start`, keeping dates with `last_offset` days of data after them."""
    start_pos = int(calendar.searchsorted(pd.Timestamp(start)))
    pos = np.arange(start_pos, len(calendar) - last_offset, every)
    return calendar[pos]


def walk_forward(
    calendar: pd.DatetimeIndex,
    train_candidates: pd.DatetimeIndex,
    test_dates: pd.DatetimeIndex,
    horizon: int,
    lag: int,
    embargo: int,
    first_test_year: int,
    retrain_every_years: int = 1,
    max_train_years: int | None = None,
) -> list[Fold]:
    pos = pd.Series(np.arange(len(calendar)), index=calendar)
    train_pos = pos.loc[train_candidates].to_numpy()
    folds: list[Fold] = []
    last_year = test_dates[-1].year
    for year in range(first_test_year, last_year + 1, retrain_every_years):
        block = test_dates[(test_dates.year >= year) & (test_dates.year < year + retrain_every_years)]
        if len(block) == 0:
            continue
        t0 = block[0]
        p0 = pos.loc[t0]
        ok = train_pos + lag + horizon + embargo <= p0
        if max_train_years is not None:
            ok &= train_candidates >= t0 - pd.DateOffset(years=max_train_years)
        train = train_candidates[ok]
        if len(train) == 0:
            continue
        folds.append(Fold(fit_date=t0, train_dates=train, test_dates=block))
    return folds
