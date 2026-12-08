"""One full experiment: load data, run the pipeline, write the results folder.

Shared by the CLI (`quantml run`) and the Streamlit app's "Run a backtest" panel.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from quantml.config import Config


def run_and_write(
    cfg: Config,
    out_dir: Path,
    refresh: bool = False,
    offline: bool = False,
    charts: bool = True,
    progress: Callable[[str], None] = print,
) -> dict:
    """Run everything for `cfg` and write the results to `out_dir`. Returns the metrics written."""
    from quantml import pipeline, report
    from quantml.data import data_quality, load_panel
    from quantml.features import FEATURE_GROUPS

    progress(f"loading data ({cfg.data_start} to {cfg.data_end}) ...")
    panel, dl_meta = load_panel(cfg, refresh=refresh, offline=offline)
    quality = data_quality(panel)
    quality["fingerprint"] = panel.fingerprint()
    progress(
        f"  {quality['n_stocks']} stocks, {quality['first_date']} to {quality['last_date']}, "
        f"fingerprint {quality['fingerprint']}"
    )

    res = pipeline.run(panel, cfg, progress=progress)
    res.summary["config"] = cfg.to_dict()
    res.summary["feature_groups"] = FEATURE_GROUPS
    res.summary["generated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    meta = {"data": quality, "download": dl_meta}
    report.write(res, Path(out_dir), meta, charts=charts)
    return {**res.summary, **meta}
