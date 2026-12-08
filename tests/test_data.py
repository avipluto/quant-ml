import json

import pandas as pd
import pytest

from quantml.data import apply_corrections, build_panel, fetch_raw, load_corrections, load_universe


def test_universe_has_100_unique_yahoo_tickers():
    u = load_universe("sp100")
    assert len(u) == 100
    assert u["ticker"].is_unique
    assert "BRK-B" in set(u["ticker"])  # Yahoo spelling of BRK.B
    assert not ({"GOOG", "GOOGL"} <= set(u["ticker"]))  # one share class per company


def test_build_panel_aligns_to_market_calendar_and_converts_rates():
    idx = pd.bdate_range("2021-01-01", periods=5)
    close = pd.DataFrame(
        {"SPY": [1, 2, 3, 4, 5.0], "AAA": [1, 1, 1, 1, 1.0], "^IRX": [5.0, None, 5.0, 5.0, 5.0]}, index=idx
    )
    close.loc[idx[2], "SPY"] = None  # a day the market ETF did not trade is dropped from the calendar
    volume = close * 0 + 100
    panel = build_panel(close, volume, ["AAA", "MISSING"], "SPY", "^IRX")
    assert list(panel.close.columns) == ["AAA"]
    assert idx[2] not in panel.close.index
    assert panel.rf_daily.iloc[0] == pytest.approx(0.05 / 252)
    assert panel.rf_daily.iloc[1] == pytest.approx(0.05 / 252)  # forward-filled


def test_fetch_raw_uses_matching_cache_offline(tmp_path):
    idx = pd.bdate_range("2021-01-01", periods=3)
    pd.DataFrame({"A": [1.0, 2, 3]}, index=idx).to_parquet(tmp_path / "close.parquet")
    pd.DataFrame({"A": [5.0, 5, 5]}, index=idx).to_parquet(tmp_path / "volume.parquet")
    (tmp_path / "meta.json").write_text(json.dumps({"start": "2021-01-01", "end": "2021-01-05", "tickers": ["A"]}))
    close, volume, meta = fetch_raw(["A"], "2021-01-01", "2021-01-05", tmp_path, offline=True)
    assert close["A"].tolist() == [1.0, 2.0, 3.0]
    with pytest.raises(RuntimeError, match="does not match"):
        fetch_raw(["A", "B"], "2021-01-01", "2021-01-05", tmp_path, offline=True)


def test_apply_corrections_zeroes_one_return_and_keeps_the_rest():
    idx = pd.bdate_range("2021-01-01", periods=5)
    close = pd.DataFrame({"A": [10.0, 11.0, 22.0, 23.1, 23.1], "B": [1.0, 1, 1, 1, 1]}, index=idx)
    fixes = pd.DataFrame({"ticker": ["A", "ZZZ"], "date": [idx[2], idx[2]], "reason": ["bad adj", "unknown"]})
    fixed, applied = apply_corrections(close, fixes)
    r_old, r_new = close["A"].pct_change(), fixed["A"].pct_change()
    assert r_new.iloc[2] == pytest.approx(0.0)
    assert r_new.iloc[1] == pytest.approx(r_old.iloc[1]) and r_new.iloc[3] == pytest.approx(r_old.iloc[3])
    assert fixed["A"].iloc[2:].tolist() == close["A"].iloc[2:].tolist()  # later prices untouched
    assert [a["ticker"] for a in applied] == ["A"] and applied[0]["raw_return"] == pytest.approx(1.0)
    assert close["A"].iloc[0] == 10.0  # input not modified


def test_shipped_corrections_file_parses():
    c = load_corrections()
    assert {"ticker", "date", "reason"} <= set(c.columns) and len(c) >= 1
