"""End-to-end checks on synthetic data: a planted signal is found, pure noise is not."""

import json

import numpy as np
import pandas as pd
import pytest

from quantml import pipeline, report
from quantml.cli import main
from quantml.config import Config, LGBMParams
from quantml.data import load_universe
from quantml.features import FEATURES
from quantml.models import LightGBMModel
from tests.synthetic import make_panel, make_returns


def _small_cfg(**kw) -> Config:
    cfg = Config(first_test_year=2008, lgbm=LGBMParams(n_estimators=60), run_ablations=False, robustness_seeds=(1,))
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def test_planted_reversal_is_detected():
    panel = make_panel(n_stocks=40, n_days=1600, seed=10, reversal=0.5)
    res = pipeline.run(panel, _small_cfg(run_ablations=True), progress=lambda _: None)
    sig = res.summary["signals"]
    assert sig["lightgbm"]["ic_mean"] > 0.05
    assert sig["ridge"]["ic_mean"] > 0.05
    assert res.summary["strategies"]["lightgbm:long_short"]["sharpe"] > 0
    # the reversal features should dominate the model
    top = list(res.summary["feature_importance_gain_share"])[:2]
    assert "rev_21d" in top
    # the long leg holds recent losers (low rev_21d rank), the short leg recent winners
    assert res.summary["long_minus_short_exposures"]["lightgbm"]["rev_21d"] < -0.3
    # diagnostics ran: one extra seed, and every feature alone (recent winners do worse here)
    assert set(res.summary["seed_robustness"]) == {"1"}
    assert res.summary["single_feature_baselines"]["rev_21d"]["ic_mean"] < -0.05
    # removing the reversal group should hurt
    assert res.summary["ablations"]["without_reversal"]["ic_mean"] < sig["lightgbm"]["ic_mean"]


def test_pure_noise_has_no_skill():
    panel = make_panel(n_stocks=40, n_days=1600, seed=11, reversal=0.0)
    res = pipeline.run(panel, _small_cfg(), progress=lambda _: None)
    for name in ("lightgbm", "ridge", "momentum_12_1"):
        assert abs(res.summary["signals"][name]["ic_mean"]) < 0.1


def test_walk_forward_predictions_are_deterministic():
    panel = make_panel(n_stocks=20, n_days=1300, seed=12)
    ds = pipeline.prepare(panel, _small_cfg())
    make = lambda: LightGBMModel(LGBMParams(n_estimators=30), seed=3)  # noqa: E731
    a, _ = pipeline.predict_walk_forward(ds, make, FEATURES)
    b, _ = pipeline.predict_walk_forward(ds, make, FEATURES)
    pd.testing.assert_series_equal(a, b)


def test_report_writes_files(tmp_path):
    panel = make_panel(n_stocks=25, n_days=1400, seed=13)
    cfg = _small_cfg()
    res = pipeline.run(panel, cfg, progress=lambda _: None)
    res.summary.update(config=cfg.to_dict(), feature_groups={}, generated_at="test")
    meta = {
        "data": {"first_date": "a", "last_date": "b", "n_stocks": 25, "fingerprint": "x", "daily_moves_over_40pct": {}},
        "download": {},
    }
    written = report.write(res, tmp_path, meta, charts=True)
    for f in written["files"]:
        assert (tmp_path / f).stat().st_size > 0
    md = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "Signal quality" in md and "LightGBM" in md and "Stability" in md


def _write_fake_cache(data_dir, start: str, end: str):
    tickers = load_universe("sp100")["ticker"].tolist()
    dates = pd.bdate_range(start, end)
    rets, m = make_returns(n_stocks=len(tickers), n_days=len(dates), seed=21, reversal=0.3, start=str(dates[0].date()))
    close = 40.0 * (1 + rets).cumprod()
    close.columns = tickers
    close["SPY"] = 100.0 * (1 + m.to_numpy()).cumprod()
    close["^IRX"] = 2.0
    volume = pd.DataFrame(1e6, index=close.index, columns=close.columns)
    data_dir.mkdir(parents=True)
    close.to_parquet(data_dir / "close.parquet")
    volume.to_parquet(data_dir / "volume.parquet")
    meta = {
        "start": start,
        "end": end,
        "tickers": sorted(set(tickers + ["SPY", "^IRX"])),
        "missing": [],
        "downloaded_at": "synthetic",
        "source": "synthetic",
    }
    (data_dir / "meta.json").write_text(json.dumps(meta))


def test_cli_run_end_to_end_offline(tmp_path, capsys):
    data_dir, out = tmp_path / "data", tmp_path / "results"
    _write_fake_cache(data_dir, Config().data_start, "2009-12-31")
    code = main(
        [
            "run",
            "--offline",
            "--data-dir",
            str(data_dir),
            "--end",
            "2009-12-31",
            "--first-test-year",
            "2008",
            "--no-ablations",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["config"]["data_end"] == "2009-12-31"
    assert metrics["data"]["n_stocks"] == 100
    assert np.isfinite(metrics["signals"]["lightgbm"]["ic_mean"])
    assert (out / "long_short_equity.png").exists()
    assert "out-of-sample summary" in capsys.readouterr().out
    # re-rendering from metrics.json alone reproduces the same report
    before = (out / "report.md").read_text(encoding="utf-8")
    (out / "report.md").unlink()
    assert main(["report", "--out", str(out)]) == 0
    assert (out / "report.md").read_text(encoding="utf-8") == before


def test_cli_offline_without_cache_fails_cleanly(tmp_path):
    with pytest.raises(RuntimeError, match="no cached data"):
        main(["run", "--offline", "--data-dir", str(tmp_path / "empty"), "--no-ablations"])


def test_market_exposure_recovers_beta_and_alpha():
    idx = pd.bdate_range("2020-01-01", periods=500)
    m = pd.Series(np.random.default_rng(5).normal(0, 0.01, len(idx)), index=idx)
    noise = pd.Series(np.random.default_rng(6).normal(0, 0.001, len(idx)), index=idx)
    out = pipeline.market_exposure(0.5 * m + 0.0004 + noise, m)
    assert out["beta_to_market"] == pytest.approx(0.5, abs=0.02)
    assert out["alpha_ann"] == pytest.approx(0.0004 * 252, rel=0.1)
    assert out["alpha_t_stat"] > 3
