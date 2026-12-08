"""Free daily price data from Yahoo Finance (via yfinance), cached locally as parquet."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


@dataclass
class Panel:
    """Wide daily data on one trading calendar (the market ETF's)."""

    close: pd.DataFrame  # split- and dividend-adjusted close, index=date, columns=ticker
    volume: pd.DataFrame  # shares traded
    market: pd.Series  # adjusted close of the market ETF (SPY)
    rf_daily: pd.Series  # daily risk-free return, from the 13-week T-bill yield
    corrections: list[dict] = field(default_factory=list)  # data fixes applied, see apply_corrections

    @property
    def tickers(self) -> list[str]:
        return list(self.close.columns)

    def fingerprint(self) -> str:
        """Short hash of the price data, so two runs can be checked for identical inputs."""
        h = hashlib.sha256()
        h.update(",".join(self.close.index.strftime("%Y-%m-%d")).encode())
        h.update(",".join(self.close.columns).encode())
        h.update(np.nan_to_num(self.close.to_numpy(dtype=float).round(4)).tobytes())
        return h.hexdigest()[:16]


def load_universe(name: str = "sp100") -> pd.DataFrame:
    """Ticker list shipped with the package. See README: this is today's membership (survivorship bias)."""
    with resources.files("quantml.universe").joinpath(f"{name}.csv").open("r", encoding="utf-8") as f:
        return pd.read_csv(f)


def load_corrections() -> pd.DataFrame:
    """Known errors in the free data, fixed explicitly and listed in every report."""
    with resources.files("quantml.universe").joinpath("corrections.csv").open("r", encoding="utf-8") as f:
        return pd.read_csv(f, parse_dates=["date"])


def apply_corrections(close: pd.DataFrame, corrections: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Set the return on each listed (ticker, date) to zero by rescaling that ticker's earlier prices.

    Every other daily return is unchanged. Used for bad split/spin-off adjustments in Yahoo's series.
    """
    close = close.copy()
    applied = []
    for row in corrections.itertuples(index=False):
        if row.ticker not in close.columns or row.date not in close.index:
            continue
        i = close.index.get_loc(row.date)
        prev = close[row.ticker].iloc[:i].last_valid_index()
        if prev is None or pd.isna(close.at[row.date, row.ticker]):
            continue
        factor = close.at[row.date, row.ticker] / close.at[prev, row.ticker]
        close.loc[:prev, row.ticker] *= factor
        applied.append(
            {"ticker": row.ticker, "date": str(row.date.date()), "raw_return": float(factor - 1), "reason": row.reason}
        )
    return close, applied


def _download_chunk(tickers: list[str], start: str, end_exclusive: str) -> pd.DataFrame:
    import yfinance as yf

    df = yf.download(
        tickers,
        start=start,
        end=end_exclusive,
        auto_adjust=True,
        actions=False,
        group_by="column",
        threads=True,
        progress=False,
    )
    if df is None or df.empty:
        return pd.DataFrame()
    if not isinstance(df.columns, pd.MultiIndex):  # single ticker
        df.columns = pd.MultiIndex.from_product([df.columns, tickers])
    return df


def download(
    tickers: list[str],
    start: str,
    end: str,
    chunk_size: int = 25,
    retries: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Download adjusted close and volume. Returns (close, volume, missing_tickers)."""
    end_exclusive = (pd.Timestamp(end) + timedelta(days=1)).strftime("%Y-%m-%d")
    closes, volumes = [], []
    pending = list(dict.fromkeys(tickers))
    for attempt in range(1, retries + 1):
        failed: list[str] = []
        for i in range(0, len(pending), chunk_size):
            chunk = pending[i : i + chunk_size]
            try:
                df = _download_chunk(chunk, start, end_exclusive)
            except Exception as exc:  # network errors, rate limits
                log.warning("download failed for %s: %s", chunk, exc)
                failed.extend(chunk)
                continue
            for t in chunk:
                if df.empty or ("Close", t) not in df.columns or df[("Close", t)].dropna().empty:
                    failed.append(t)
                    continue
                closes.append(df[("Close", t)].rename(t))
                volumes.append(df[("Volume", t)].rename(t))
        if not failed:
            break
        log.warning("attempt %d: %d tickers failed, retrying: %s", attempt, len(failed), failed)
        pending = failed
        time.sleep(5 * attempt)
    else:
        log.warning("giving up on %s", failed)
    missing = failed
    close = pd.concat(closes, axis=1) if closes else pd.DataFrame()
    volume = pd.concat(volumes, axis=1) if volumes else pd.DataFrame()
    for df in (close, volume):
        if not df.empty:
            df.index = pd.to_datetime(df.index).tz_localize(None)
    return close, volume, missing


def _cache_paths(data_dir: Path) -> dict[str, Path]:
    return {
        "close": data_dir / "close.parquet",
        "volume": data_dir / "volume.parquet",
        "meta": data_dir / "meta.json",
    }


def fetch_raw(
    tickers: list[str],
    start: str,
    end: str,
    data_dir: Path,
    refresh: bool = False,
    offline: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return cached raw data if it matches the request, else download and cache it."""
    paths = _cache_paths(data_dir)
    want = {"start": start, "end": end, "tickers": sorted(set(tickers))}
    if not refresh and all(p.exists() for p in paths.values()):
        meta = json.loads(paths["meta"].read_text())
        if {k: meta.get(k) for k in want} == want:
            log.info("using cached data in %s (downloaded %s)", data_dir, meta.get("downloaded_at"))
            return pd.read_parquet(paths["close"]), pd.read_parquet(paths["volume"]), meta
        if offline:
            raise RuntimeError(f"cache in {data_dir} does not match the requested range/tickers")
        log.info("cache does not match the request; downloading again")
    elif offline:
        raise RuntimeError(f"no cached data in {data_dir}; run without --offline first")

    import yfinance as yf

    log.info("downloading %d tickers from Yahoo Finance (%s to %s)", len(want["tickers"]), start, end)
    close, volume, missing = download(want["tickers"], start, end)
    if close.empty:
        raise RuntimeError("no data downloaded; check your internet connection or try again later")
    data_dir.mkdir(parents=True, exist_ok=True)
    close.to_parquet(paths["close"])
    volume.to_parquet(paths["volume"])
    meta = {
        **want,
        "missing": missing,
        "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "Yahoo Finance via yfinance",
        "yfinance_version": getattr(yf, "__version__", "unknown"),
        "adjusted": "auto_adjust=True (splits and dividends)",
    }
    paths["meta"].write_text(json.dumps(meta, indent=2))
    return close, volume, meta


def build_panel(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    stock_tickers: list[str],
    market_ticker: str,
    rate_ticker: str | None,
    corrections: pd.DataFrame | None = None,
) -> Panel:
    """Align everything on the market ETF's trading calendar and apply listed data corrections."""
    if market_ticker not in close.columns:
        raise RuntimeError(f"market ticker {market_ticker} is missing from the data")
    market = close[market_ticker].dropna()
    cal = market.index
    stocks = [t for t in stock_tickers if t in close.columns]
    px, applied = apply_corrections(
        close.reindex(cal)[stocks],
        corrections if corrections is not None else pd.DataFrame(columns=["ticker", "date", "reason"]),
    )
    vol = volume.reindex(cal)[stocks]
    if rate_ticker and rate_ticker in close.columns:
        # ^IRX is quoted as an annualised yield in percent; bond-market holidays are forward-filled.
        yld = close[rate_ticker].reindex(cal).ffill().bfill()
        rf = (yld / 100.0 / 252.0).fillna(0.0)
    else:
        log.warning("no risk-free series; using 0")
        rf = pd.Series(0.0, index=cal)
    return Panel(close=px, volume=vol, market=market, rf_daily=rf.rename("rf"), corrections=applied)


def load_panel(cfg, refresh: bool = False, offline: bool = False) -> tuple[Panel, dict]:
    universe = load_universe(cfg.universe)
    stock_tickers = universe["ticker"].tolist()
    extra = [cfg.market_ticker] + ([cfg.rate_ticker] if cfg.rate_ticker else [])
    close, volume, meta = fetch_raw(
        stock_tickers + extra, cfg.data_start, cfg.data_end, Path(cfg.data_dir), refresh, offline
    )
    panel = build_panel(close, volume, stock_tickers, cfg.market_ticker, cfg.rate_ticker, load_corrections())
    return panel, meta


def data_quality(panel: Panel) -> dict:
    """Simple checks reported alongside results. Only the corrections listed in corrections.csv are applied."""
    rets = panel.close.pct_change(fill_method=None)
    big = (rets.abs() > 0.4).sum()
    return {
        "n_stocks": int(panel.close.shape[1]),
        "first_date": str(panel.close.index[0].date()),
        "last_date": str(panel.close.index[-1].date()),
        "n_days": int(panel.close.shape[0]),
        "first_valid_date": {t: str(panel.close[t].first_valid_index().date()) for t in panel.tickers},
        "daily_moves_over_40pct": {t: int(n) for t, n in big.items() if n > 0},
        "zero_volume_days": int((panel.volume == 0).sum().sum()),
        "corrections_applied": panel.corrections,
    }
