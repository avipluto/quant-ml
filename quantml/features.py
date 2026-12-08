"""Price and volume features.

Every feature at date t uses only closes and volumes up to and including t
(rolling windows and backward shifts only). ``tests/test_no_lookahead.py``
checks this by changing future prices and asserting the features do not move.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantml.data import Panel

FEATURE_GROUPS: dict[str, list[str]] = {
    "momentum": ["mom_3m", "mom_6m", "mom_12_1"],
    "reversal": ["rev_5d", "rev_21d"],
    "risk": ["vol_21d", "vol_63d", "beta_252", "idio_vol_63", "max_ret_21", "skew_63"],
    "liquidity": ["log_dollar_vol_63", "amihud_21", "volume_trend"],
    "trend": ["dist_52w_high", "ma_ratio_50_200"],
}
FEATURES: list[str] = [f for group in FEATURE_GROUPS.values() for f in group]


def _rolling_cov(x: pd.DataFrame, m: pd.Series, window: int) -> pd.DataFrame:
    """Rolling population covariance of each column of x with m."""
    xm = x.mul(m, axis=0).rolling(window).mean()
    return xm - x.rolling(window).mean().mul(m.rolling(window).mean(), axis=0)


def compute_features(panel: Panel) -> dict[str, pd.DataFrame]:
    close, volume = panel.close, panel.volume
    r = close.pct_change(fill_method=None)
    m = panel.market.reindex(close.index).pct_change(fill_method=None)
    dollar_vol = close * volume

    var_m_252 = m.rolling(252).var(ddof=0)
    var_m_63 = m.rolling(63).var(ddof=0)
    cov_63 = _rolling_cov(r, m, 63)
    var_r_63 = r.rolling(63).var(ddof=0)
    idio_var_63 = (var_r_63 - cov_63.pow(2).div(var_m_63, axis=0)).clip(lower=0)

    feats = {
        # Momentum (skipping the most recent month for 12-1, the classic definition)
        "mom_3m": close / close.shift(63) - 1,
        "mom_6m": close / close.shift(126) - 1,
        "mom_12_1": close.shift(21) / close.shift(252) - 1,
        # Short-term reversal
        "rev_5d": close / close.shift(5) - 1,
        "rev_21d": close / close.shift(21) - 1,
        # Risk
        "vol_21d": r.rolling(21).std(),
        "vol_63d": r.rolling(63).std(),
        "beta_252": _rolling_cov(r, m, 252).div(var_m_252, axis=0),
        "idio_vol_63": np.sqrt(idio_var_63),
        "max_ret_21": r.rolling(21).max(),
        "skew_63": r.rolling(63).skew(),
        # Liquidity / size proxy
        "log_dollar_vol_63": np.log(dollar_vol.rolling(63).mean().where(lambda d: d > 0)),
        "amihud_21": (r.abs() / dollar_vol.where(dollar_vol > 0)).rolling(21).mean(),
        "volume_trend": volume.rolling(5).mean() / volume.rolling(63).mean().where(lambda v: v > 0),
        # Trend
        "dist_52w_high": close / close.rolling(252).max() - 1,
        "ma_ratio_50_200": close.rolling(50).mean() / close.rolling(200).mean() - 1,
    }
    assert list(feats) == FEATURES
    return {k: v.replace([np.inf, -np.inf], np.nan) for k, v in feats.items()}


def eligibility(panel: Panel, min_history: int) -> pd.DataFrame:
    """A stock can be traded at t if it has a price today, `min_history` days of
    price history, and some volume in the last month."""
    has_px = panel.close.notna()
    history = has_px.cumsum() >= min_history
    traded = panel.volume.fillna(0).rolling(21, min_periods=1).sum() > 0
    return has_px & history & traded


def cross_sectional_rank(df: pd.DataFrame, mask: pd.DataFrame) -> pd.DataFrame:
    """Rank each row among eligible stocks, scaled to (-0.5, 0.5]. Ineligible -> NaN."""
    return df.where(mask).rank(axis=1, pct=True) - 0.5


def feature_matrix(
    feats: dict[str, pd.DataFrame],
    elig: pd.DataFrame,
    dates: pd.DatetimeIndex,
    names: list[str] | None = None,
) -> pd.DataFrame:
    """Long table indexed by (date, ticker) of cross-sectionally ranked features.

    Missing values among eligible stocks are set to 0 (the cross-sectional median).
    """
    names = names or FEATURES
    mask = elig.loc[dates]
    cols = {}
    for name in names:
        ranked = cross_sectional_rank(feats[name].loc[dates], mask)
        cols[name] = ranked.fillna(0.0).where(mask).stack(future_stack=True)
    X = pd.concat(cols, axis=1)
    X.index.names = ["date", "ticker"]
    keep = mask.stack(future_stack=True)
    return X[keep.reindex(X.index).fillna(False).astype(bool)]
