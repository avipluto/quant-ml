"""Command line: `quantml run` downloads (or reuses cached) data, trains, backtests and writes a report."""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

from quantml.config import Config


def _config_from_args(args: argparse.Namespace) -> Config:
    cfg = Config()
    if args.data_dir:
        cfg.data_dir = Path(args.data_dir)
    if getattr(args, "end", None):
        cfg.data_end = datetime.now().strftime("%Y-%m-%d") if args.end == "today" else args.end
    for name in ("cost_bps", "first_test_year", "quantile", "seed"):
        value = getattr(args, name, None)
        if value is not None:
            setattr(cfg, name, value)
    if getattr(args, "no_ablations", False):
        cfg.run_ablations = False
    return cfg


def cmd_download(args: argparse.Namespace) -> int:
    from quantml.data import data_quality, load_panel

    cfg = _config_from_args(args)
    panel, meta = load_panel(cfg, refresh=args.refresh)
    q = data_quality(panel)
    print(f"{q['n_stocks']} stocks, {q['n_days']} trading days, {q['first_date']} to {q['last_date']}")
    print(f"cached in {cfg.data_dir.resolve()}; missing tickers: {meta.get('missing') or 'none'}")
    print(f"data fingerprint: {panel.fingerprint()}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from quantml.experiment import run_and_write

    cfg = _config_from_args(args)
    out = Path(args.out)
    s = run_and_write(
        cfg,
        out,
        refresh=args.refresh,
        offline=args.offline,
        charts=not args.no_charts,
        progress=lambda msg: print(msg, flush=True),
    )
    print("\nout-of-sample summary (net of costs)")
    for name, sig in s["signals"].items():
        ls = s["strategies"][f"{name}:long_short"]
        print(
            f"  {name:<15} IC {sig['ic_mean']:+.4f} (t {sig['ic_t_stat']:+.2f})  "
            f"long-short Sharpe {ls['sharpe']:+.2f}  ann. {ls['ann_excess_return'] * 100:+.1f}%  "
            f"max DD {ls['max_drawdown_excess'] * 100:.1f}%"
        )
    print(f"\nreport: {out.resolve() / 'report.md'}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    """Re-render report.md from an existing metrics.json (no data download, no retraining)."""
    import json

    from quantml.report import render_markdown

    out = Path(args.out)
    metrics = json.loads((out / "metrics.json").read_text())
    (out / "report.md").write_text(render_markdown(metrics, metrics), encoding="utf-8")
    print(f"re-rendered {(out / 'report.md').resolve()}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="quantml", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-dir", help="where price data is cached (default: ./data)")
    common.add_argument("--end", help="last date of data, YYYY-MM-DD or 'today' (default: the pinned 2026-11-30)")
    common.add_argument("--refresh", action="store_true", help="download again even if cached")
    common.add_argument("-v", "--verbose", action="store_true")

    d = sub.add_parser("download", parents=[common], help="download and cache price data")
    d.set_defaults(func=cmd_download)

    rep = sub.add_parser("report", help="re-render report.md from an existing metrics.json")
    rep.add_argument("--out", default="results", help="folder holding metrics.json (default: results)")
    rep.add_argument("-v", "--verbose", action="store_true")
    rep.set_defaults(func=cmd_report)

    r = sub.add_parser("run", parents=[common], help="download if needed, train, backtest, write the report")
    r.add_argument("--out", default="results", help="output folder (default: results)")
    r.add_argument("--offline", action="store_true", help="fail instead of downloading")
    r.add_argument("--cost-bps", type=float, help="one-way cost in bps per unit traded (default 10)")
    r.add_argument("--first-test-year", type=int, help="first out-of-sample year (default 2010)")
    r.add_argument("--quantile", type=float, help="fraction of stocks in each leg (default 0.2)")
    r.add_argument("--seed", type=int, help="LightGBM seed (default 7)")
    r.add_argument("--no-ablations", action="store_true", help="skip the feature-group ablation")
    r.add_argument("--no-charts", action="store_true")
    r.set_defaults(func=cmd_run)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s"
    )
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
