"""Forward-return labels.

A signal formed at the close of day t is traded at the close of day t+lag and
held for `horizon` days, so the label at t is close[t+lag+horizon] / close[t+lag] - 1.
The label's last input is day t+lag+horizon; the walk-forward splitter purges
any training row whose label is not fully known at the test start.
"""

from __future__ import annotations

import pandas as pd


def forward_returns(close: pd.DataFrame, horizon: int, lag: int = 1) -> pd.DataFrame:
    entry = close.shift(-lag)
    exit_ = close.shift(-(lag + horizon))
    return exit_ / entry - 1


def label_end_offset(horizon: int, lag: int) -> int:
    """Trading days from the signal date to the last price the label depends on."""
    return lag + horizon
