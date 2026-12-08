"""quant-ml dashboard: explore the walk-forward results and, locally, run new backtests.

    pip install -e ".[app]"
    streamlit run streamlit_app.py

Every number shown is read from a results folder written by `quantml run` (the published one is
`results/`). The only things computed here are statistics over the date range you pick, from the
same daily net returns.
"""

from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from quantml import dashboard as dash
from quantml.config import Config
from quantml.data import load_universe

ROOT = Path(__file__).resolve().parent
REPO_URL = "https://github.com/avipluto/quant-ml"

INK, INK_MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# Diverging scale for signed exposures: red (negative), neutral grey at zero, blue (positive).
DIVERGING = [[0.0, "#c8372d"], [0.5, "#efefef"], [1.0, "#1d63b8"]]
BOOKS = {"long_short": "Long-short (top 20% vs bottom 20%)", "long_only": "Long-only (top 20%)"}
NUMBER_FORMATS = {"pct": "%.1f%%", "pct+": "%+.1f%%", "2": "%.2f", "2+": "%+.2f", "4": "%.4f", "int": "%d"}

st.set_page_config(page_title="quant-ml: S&P 100 stock ranking", layout="wide")


# ---------------------------------------------------------------- helpers
def _ok(x) -> bool:
    return x is not None and not (isinstance(x, float) and math.isnan(x))


def pct(x, signed: bool = True, digits: int = 1) -> str:
    if not _ok(x):
        return "n/a"
    return f"{x * 100:+.{digits}f}%" if signed else f"{x * 100:.{digits}f}%"


def num(x, digits: int = 2) -> str:
    return f"{x:.{digits}f}" if _ok(x) else "n/a"


def style(fig: go.Figure, height: int = 380, y_title: str = "", y_format: str | None = None) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=30, b=10),
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(color=INK, size=13),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=None),
    )
    fig.update_xaxes(showgrid=False, linecolor=AXIS, ticks="outside", tickcolor=AXIS, tickfont=dict(color=INK_MUTED))
    fig.update_yaxes(
        gridcolor=GRID,
        zerolinecolor=AXIS,
        linecolor=AXIS,
        tickfont=dict(color=INK_MUTED),
        title=dict(text=y_title, font=dict(color=INK_MUTED, size=12)),
        tickformat=y_format,
    )
    return fig


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def table(df: pd.DataFrame, formats: dict[str, str], **kwargs) -> None:
    """Show a table whose numbers stay numeric (so columns sort); 'pct' columns are scaled to % for display."""
    out = df.copy()
    config = {}
    for col, kind in formats.items():
        if col not in out:
            continue
        out[col] = pd.to_numeric(out[col], errors="coerce")
        if kind.startswith("pct"):
            out[col] = out[col] * 100
        config[col] = st.column_config.NumberColumn(col, format=NUMBER_FORMATS[kind])
    st.dataframe(out, column_config=config, width="stretch", **kwargs)


def line(fig: go.Figure, series: pd.Series, name: str, width: float = 2, fmt: str = ".2f") -> None:
    fig.add_trace(
        go.Scatter(
            x=series.index,
            y=series,
            name=dash.label(name),
            line=dict(color=dash.COLORS.get(name, INK), width=width),
            hovertemplate=f"%{{y:{fmt}}}",
        )
    )


@st.cache_data(show_spinner=False)
def _load(path: str, stamp: float) -> dash.Run:  # `stamp` refreshes the cache when a run is rewritten
    return dash.load_run(Path(path))


def load(path: Path) -> dash.Run:
    return _load(str(path), (path / "metrics.json").stat().st_mtime)


ROBUST_COLS = {
    "ic_mean": "Mean IC",
    "ic_t_stat": "IC t-stat",
    "long_short_sharpe": "Sharpe",
    "long_short_ann_excess_return": "Ann. excess return",
    "alpha_ann": "CAPM alpha",
    "alpha_t_stat": "Alpha t-stat",
}
ROBUST_FORMATS = {
    "Mean IC": "4",
    "IC t-stat": "2",
    "Sharpe": "2",
    "Ann. excess return": "pct+",
    "CAPM alpha": "pct+",
    "Alpha t-stat": "2",
}

# ---------------------------------------------------------------- sidebar
runs = dash.find_runs(ROOT)
if not runs:
    st.error("No results found. Run `quantml run` first; it writes `results/metrics.json`.")
    st.stop()
if "select_next" in st.session_state:  # set after a backtest from this page finishes
    st.session_state["results_choice"] = st.session_state.pop("select_next")
if st.session_state.get("results_choice") not in runs:
    st.session_state.pop("results_choice", None)

with st.sidebar:
    st.markdown("### quant-ml")
    st.caption("Ranking today's S&P 100 stocks by next-month return with LightGBM, tested walk-forward.")
    choice = st.selectbox(
        "Results folder",
        list(runs),
        key="results_choice",
        help="`results/` is the published run; new runs go to `runs/`.",
    )
    run = load(runs[choice])
    cfg, data = run.config, run.metrics.get("data", {})
    lgb_ls = run.metrics["strategies"].get("lightgbm:long_short", {})
    details = {
        "Generated": run.metrics.get("generated_at", "n/a"),
        "Out of sample": f"{lgb_ls.get('start', '?')} to {lgb_ls.get('end', '?')}",
        "Stocks": data.get("n_stocks", "?"),
        "Costs": f"{num(cfg.get('cost_bps'), 0)} bps per trade, {num(cfg.get('borrow_bps_annual'), 0)} bps/yr borrow",
        "Leg size": f"{pct(cfg.get('quantile'), signed=False, digits=0)} of stocks",
        "LightGBM seed": cfg.get("seed"),
        "Data fingerprint": f"`{data.get('fingerprint', 'n/a')}`",
    }
    st.markdown("  \n".join(f"**{k}:** {v}" for k, v in details.items()))
    st.markdown(f"[Code, method and full report on GitHub]({REPO_URL})")

# ---------------------------------------------------------------- header
st.title("Can a model rank stocks by next month's return?")
if flash := st.session_state.pop("flash", None):
    st.success(flash)
st.markdown(
    "Each month the models score the S&P 100 on 16 price and volume features. The portfolio buys the "
    "top-ranked 20% and shorts the bottom 20%, trading the day after the signal. Models are retrained "
    "once a year on past data only (walk-forward, with a purge and embargo so no training label overlaps "
    "the test period). All returns are **out of sample, net of costs, and in excess of T-bills**."
)

signals = run.metrics["signals"]
ic_lgb = signals.get("lightgbm", {})
k1, k2, k3, k4 = st.columns(4)
k1.metric(
    "LightGBM long-short Sharpe",
    num(lgb_ls.get("sharpe")),
    help=f"95% confidence interval {num(lgb_ls.get('sharpe_ci_low'))} to "
    f"{num(lgb_ls.get('sharpe_ci_high'))} (Lo 2002).",
    border=True,
)
k2.metric(
    "Annual excess return", pct(lgb_ls.get("ann_excess_return")), help="Mean daily excess return x 252.", border=True
)
k3.metric(
    "Max drawdown",
    pct(lgb_ls.get("max_drawdown_excess")),
    help="Worst peak-to-trough fall of the cumulative excess return.",
    border=True,
)
k4.metric(
    "Rank IC (mean)",
    num(ic_lgb.get("ic_mean"), 4),
    help=f"Spearman correlation between the score and next month's return, averaged over "
    f"{ic_lgb.get('n_periods')} rebalances; t-stat {num(ic_lgb.get('ic_t_stat'))}.",
    border=True,
)

seeds = run.metrics.get("seed_robustness", {})
seed_sharpes = [s for s in [v["long_short_sharpe"] for v in seeds.values()] + [lgb_ls.get("sharpe")] if _ok(s)]
sub = run.metrics.get("subperiods", {})
halves = sub.get("models", {}).get("lightgbm", {})
notes = [
    "**Read this first.** The universe is *today's* S&P 100, so every stock in it survived; "
    "long-only and benchmark returns are inflated by survivorship bias."
]
if len(seed_sharpes) > 1:
    notes.append(
        f"LightGBM's Sharpe ranges from {min(seed_sharpes):.2f} to {max(seed_sharpes):.2f} across "
        f"{len(seed_sharpes)} random seeds, so the second decimal is noise."
    )
if halves:
    notes.append(
        f"The signal weakened: mean IC {num(halves['first_half']['ic_mean'], 3)} up to "
        f"{sub['split_signal_date']} and {num(halves['second_half']['ic_mean'], 3)} after."
    )
if _ok(lgb_ls.get("alpha_t_stat")):
    other_t = [v["alpha_t_stat"] for v in seeds.values() if _ok(v.get("alpha_t_stat"))]
    all_t = [lgb_ls["alpha_t_stat"], *other_t]
    n_sig = sum(t >= 1.96 for t in all_t)
    verdict = (
        "not statistically significant"
        if n_sig == 0
        else "significant at 5% for every seed"
        if n_sig == len(all_t)
        else f"{n_sig} of {len(all_t)} seeds clear the usual t = 1.96 cut-off, so the evidence is mixed"
    )
    spread = f" (t from {min(other_t):.2f} to {max(other_t):.2f} for the other seeds)" if other_t else ""
    notes.append(
        f"CAPM alpha is {pct(lgb_ls.get('alpha_ann'))} a year with t = {num(lgb_ls.get('alpha_t_stat'))}"
        f"{spread}: {verdict}."
    )
st.info(" ".join(notes))

tabs = st.tabs(["Performance", "Signal quality", "Costs", "What drives it", "Robustness", "Run a backtest", "About"])

# ---------------------------------------------------------------- performance
with tabs[0]:
    c1, c2 = st.columns([2, 3])
    book = c1.radio("Portfolio", list(BOOKS), format_func=BOOKS.get, key="perf_book")
    available = run.strategies(book)
    picked = c2.multiselect("Strategies", available, default=available, format_func=dash.label, key=f"picked_{book}")
    if book == "long_only":
        st.warning(
            "Long-only books and both benchmarks hold today's survivors, so their absolute returns are "
            "flattering. Compare them with each other, not with the market's history.",
            icon=":material/warning:",
        )
    if not picked:
        st.info("Pick at least one strategy.")
    else:
        cols = {name: f"{name}:{book}" for name in picked}
        first, last = run.daily.index.min().date(), run.daily.index.max().date()
        start, end = st.slider("Date range", min_value=first, max_value=last, value=(first, last), format="YYYY-MM")
        window = run.daily.loc[str(start) : str(end), list(cols.values())]

        rows = []
        for name, col in cols.items():
            s = dash.window_stats(window[col])
            full = run.metrics["strategies"].get(col, {})
            rows.append(
                {
                    "Strategy": dash.label(name),
                    "Ann. excess return": s["ann_return"],
                    "Volatility": s["ann_vol"],
                    "Sharpe": s["sharpe"],
                    "Max drawdown": s["max_drawdown"],
                    "Full-period Sharpe": full.get("sharpe"),
                    "95% CI low": full.get("sharpe_ci_low"),
                    "95% CI high": full.get("sharpe_ci_high"),
                    "Turnover / rebalance": full.get("turnover_per_rebalance"),
                    "Beta to SPY": full.get("beta_to_market"),
                }
            )
        st.caption(
            f"First four columns: {start:%b %Y} to {end:%b %Y} ({len(window)} trading days). "
            "The rest: the full test period, from the saved metrics."
        )
        table(
            pd.DataFrame(rows).set_index("Strategy"),
            {
                "Ann. excess return": "pct+",
                "Volatility": "pct",
                "Sharpe": "2",
                "Max drawdown": "pct",
                "Full-period Sharpe": "2",
                "95% CI low": "2",
                "95% CI high": "2",
                "Turnover / rebalance": "pct",
                "Beta to SPY": "2",
            },
        )

        st.markdown("**Growth of $1 above T-bills, net of costs**")
        log_scale = st.toggle("Log scale", value=False)
        fig = go.Figure()
        for name, col in cols.items():
            line(fig, dash.growth(window[col]), name, fmt="$.2f")
        style(fig, height=420, y_title="Value of $1", y_format="$.2f")
        if log_scale:
            fig.update_yaxes(type="log")
        show(fig)

        d1, d2 = st.columns(2)
        with d1:
            st.markdown("**Drawdown from the previous peak**")
            fig = go.Figure()
            for name, col in cols.items():
                line(fig, dash.drawdown(window[col]), name, width=1.5, fmt=".1%")
            show(style(fig, height=320, y_format=".0%"))
        with d2:
            st.markdown("**Rolling 12-month Sharpe ratio**")
            fig = go.Figure()
            for name, col in cols.items():
                line(fig, dash.rolling_sharpe(window[col]).dropna(), name, width=1.5)
            fig.add_hline(y=0, line_color=AXIS, line_width=1)
            show(style(fig, height=320))

# ---------------------------------------------------------------- signal quality
with tabs[1]:
    st.markdown(
        "The **information coefficient (IC)** is the Spearman rank correlation between a model's scores and "
        "the stocks' actual next-month returns, measured at every rebalance. Above zero means the ranking helped."
    )
    sig = pd.DataFrame(
        {
            dash.label(m): {
                "Mean IC": v["ic_mean"],
                "IC t-stat": v["ic_t_stat"],
                "ICIR": v["icir"],
                "Rebalances with IC > 0": v["ic_pct_positive"],
                "Pick hit rate": v["pick_hit_rate"],
                "Rebalances": v["n_periods"],
            }
            for m, v in signals.items()
        }
    ).T
    table(
        sig,
        {
            "Mean IC": "4",
            "IC t-stat": "2",
            "ICIR": "2",
            "Rebalances with IC > 0": "pct",
            "Pick hit rate": "pct",
            "Rebalances": "int",
        },
    )
    st.caption(
        "Pick hit rate: the share of picks (long or short) that landed on the right side of that month's "
        "median return. 50% is a coin flip."
    )

    model = st.selectbox("Model", list(run.ic.columns), format_func=dash.label)
    ic = run.ic[model].dropna()
    roll = dash.rolling_ic(ic)
    color = dash.COLORS.get(model, INK)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=ic.index, y=ic, name="IC at each rebalance", marker_color=color, opacity=0.35, hovertemplate="%{y:.3f}"
        )
    )
    fig.add_trace(
        go.Scatter(
            x=roll.index,
            y=roll,
            name="12-rebalance average",
            line=dict(color=color, width=2.5),
            hovertemplate="%{y:.3f}",
        )
    )
    fig.add_hline(y=0, line_color=AXIS, line_width=1)
    st.markdown(f"**{dash.label(model)}: IC at each monthly rebalance**")
    show(style(fig, height=360, y_title="Rank IC"))

    by_year = pd.DataFrame(run.metrics["ic_by_year"])
    fig = go.Figure()
    for m in by_year.columns:
        fig.add_trace(
            go.Bar(
                x=by_year.index,
                y=by_year[m],
                name=dash.label(m),
                marker_color=dash.COLORS.get(m, INK),
                hovertemplate="%{y:.3f}",
            )
        )
    fig.add_hline(y=0, line_color=AXIS, line_width=1)
    fig.update_layout(barmode="group", bargap=0.25)
    st.markdown("**Mean IC by calendar year**")
    show(style(fig, height=360, y_title="Mean rank IC"))

# ---------------------------------------------------------------- costs
with tabs[2]:
    st.markdown(
        "Every trade pays a one-way cost per unit of notional traded, and shorts also pay "
        f"{num(cfg.get('borrow_bps_annual'), 0)} bps a year to borrow. The headline numbers use "
        f"**{num(cfg.get('cost_bps'), 0)} bps**. Here the same trades are re-priced at other cost levels."
    )
    cost_book = st.radio("Portfolio", list(BOOKS), format_func=BOOKS.get, horizontal=True, key="cost_book")
    grid = run.metrics.get("cost_sensitivity", {})
    fig = go.Figure()
    rows = {}
    for m in dash.MODELS:
        key = f"{m}:{cost_book}"
        if key not in grid:
            continue
        pts = sorted((float(k), v["sharpe"]) for k, v in grid[key].items())
        fig.add_trace(
            go.Scatter(
                x=[p[0] for p in pts],
                y=[p[1] for p in pts],
                name=dash.label(m),
                mode="lines+markers",
                line=dict(color=dash.COLORS[m], width=2),
                marker=dict(size=8),
                hovertemplate="%{y:.2f}",
            )
        )
        rows[dash.label(m)] = {f"{bps:g} bps": sharpe for bps, sharpe in pts}
    fig.add_hline(y=0, line_color=AXIS, line_width=1)
    fig.add_vline(x=cfg.get("cost_bps", 10), line_dash="dot", line_color=INK_MUTED, annotation_text="headline")
    fig.update_xaxes(title=dict(text="One-way cost (bps per unit traded)", font=dict(color=INK_MUTED, size=12)))
    st.markdown("**Sharpe ratio after costs**")
    show(style(fig, height=380, y_title="Sharpe ratio"))
    if rows:
        cost_table = pd.DataFrame(rows).T
        table(cost_table, {c: "2" for c in cost_table.columns})
    turnover = {
        dash.label(m): run.metrics["strategies"].get(f"{m}:{cost_book}", {}).get("turnover_annual") for m in dash.MODELS
    }
    st.caption(
        "Annual turnover (traded notional / capital): "
        + ", ".join(f"{k} {v:.1f}x" for k, v in turnover.items() if _ok(v))
    )

# ---------------------------------------------------------------- what drives it
with tabs[3]:
    st.markdown(
        "**What each long-short book is betting on.** For every feature: its average cross-sectional rank in "
        "the long leg minus the short leg (ranks run from -0.5 to 0.5, so this runs from -1 to 1). Positive "
        "means the model buys stocks that score high on that feature."
    )
    expo = pd.DataFrame(run.metrics.get("long_minus_short_exposures", {}))
    if not expo.empty:
        groups = run.metrics.get("feature_groups", {})
        order = [f for fs in groups.values() for f in fs if f in expo.index] or list(expo.index)
        group_of = {f: g for g, fs in groups.items() for f in fs}
        expo = expo.loc[order]
        lim = float(expo.abs().max().max()) or 1.0
        fig = go.Figure(
            go.Heatmap(
                z=expo.values,
                x=[dash.label(c) for c in expo.columns],
                y=[f"{f} ({group_of.get(f, '')})" for f in expo.index],
                colorscale=DIVERGING,
                zmin=-lim,
                zmax=lim,
                zmid=0,
                text=expo.values,
                texttemplate="%{text:+.2f}",
                hovertemplate="%{y}<br>%{x}: %{z:+.3f}<extra></extra>",
                colorbar=dict(title="long minus short"),
            )
        )
        fig.update_yaxes(autorange="reversed")
        fig = style(fig, height=560)
        fig.update_layout(hovermode="closest")
        show(fig)

    c1, c2 = st.columns(2)
    imp = pd.Series(run.metrics.get("feature_importance_gain_share", {})).sort_values()
    if not imp.empty:
        with c1:
            st.markdown("**LightGBM: share of split gain by feature** (averaged over the yearly refits)")
            fig = go.Figure(
                go.Bar(
                    x=imp.values,
                    y=imp.index,
                    orientation="h",
                    marker_color=dash.COLORS["lightgbm"],
                    text=[f"{v:.1%}" for v in imp.values],
                    textposition="outside",
                    hovertemplate="%{y}: %{x:.1%}<extra></extra>",
                )
            )
            fig = style(fig, height=560)
            fig.update_layout(hovermode="closest")
            fig.update_xaxes(tickformat=".0%", showgrid=True, gridcolor=GRID, range=[0, float(imp.max()) * 1.25])
            show(fig)
    single = pd.DataFrame(run.metrics.get("single_feature_baselines", {})).T
    if not single.empty:
        with c2:
            st.markdown("**Each feature on its own as a ranking rule** (same long-short backtest)")
            single = single.rename(columns=ROBUST_COLS)[["Mean IC", "IC t-stat", "Sharpe", "Ann. excess return"]]
            table(single.sort_values("Sharpe", ascending=False), ROBUST_FORMATS, height=560)

# ---------------------------------------------------------------- robustness
with tabs[4]:
    if sub:
        st.markdown(f"**The two halves of the test period** (split at {sub['split_signal_date']})")
        rows = [
            {
                "Model": dash.label(m),
                "Half": f"{half.replace('_', ' ')} ({v['start'][:4]} to {v['end'][:4]})",
                "Mean IC": v["ic_mean"],
                "IC t-stat": v["ic_t_stat"],
                "Sharpe": v["long_short_sharpe"],
                "Ann. excess return": v["long_short_ann_excess_return"],
            }
            for m, by_half in sub["models"].items()
            for half, v in by_half.items()
        ]
        table(pd.DataFrame(rows), ROBUST_FORMATS, hide_index=True)

    headline = {
        "ic_mean": ic_lgb.get("ic_mean"),
        "ic_t_stat": ic_lgb.get("ic_t_stat"),
        "long_short_sharpe": lgb_ls.get("sharpe"),
        "long_short_ann_excess_return": lgb_ls.get("ann_excess_return"),
        "alpha_ann": lgb_ls.get("alpha_ann"),
        "alpha_t_stat": lgb_ls.get("alpha_t_stat"),
    }
    abl = run.metrics.get("ablations", {})
    if seeds:
        st.markdown("**LightGBM with other random seeds** (same data and features)")
        df = pd.DataFrame(
            {f"seed {cfg.get('seed')} (headline)": headline, **{f"seed {k}": v for k, v in seeds.items()}}
        )
        table(df.T[list(ROBUST_COLS)].rename(columns=ROBUST_COLS), ROBUST_FORMATS)
    if abl:
        st.markdown("**LightGBM with one feature group removed**")
        df = pd.DataFrame({"all features (headline)": headline, **{k.replace("_", " "): v for k, v in abl.items()}})
        table(df.T[list(ROBUST_COLS)].rename(columns=ROBUST_COLS), ROBUST_FORMATS)
        st.caption(
            "Diagnostics only. The headline model was fixed before these ran and was not changed to chase "
            "a better test score."
        )
    if not seeds and not abl:
        st.info("This run skipped the diagnostics (seed checks and ablations).")

# ---------------------------------------------------------------- run a backtest
with tabs[5]:
    base = Config()
    base.data_dir = ROOT / "data"
    tickers = load_universe(base.universe)["ticker"].tolist() + [base.market_ticker, base.rate_ticker]
    status = dash.data_cache_status(base.data_dir, base.data_start, base.data_end, tickers)
    if status != "ready":
        reason = (
            "there is no price data cached in `data/` here"
            if status == "missing"
            else "the price cache in `data/` is for a different date range or ticker list"
        )
        st.info(
            f"Running a backtest needs the cached price data, and {reason}. This page never downloads data "
            "itself. To run backtests, clone the repo and run:\n\n"
            '```\npip install -e ".[app]"\nquantml download\nstreamlit run streamlit_app.py\n```\n\n'
            "The data is free (Yahoo Finance through yfinance)."
        )
    else:
        st.markdown(
            "Re-run the whole walk-forward on the cached data with different settings. Results go to `runs/` "
            "and open here when the run finishes. Picking settings by looking at test results is the "
            "overfitting the walk-forward exists to prevent, so treat these as sensitivity checks, not "
            "improvements."
        )
        with st.form("backtest"):
            c1, c2, c3 = st.columns(3)
            cost = c1.number_input("One-way cost (bps)", min_value=0.0, max_value=100.0, value=base.cost_bps, step=5.0)
            quantile = c1.select_slider(
                "Stocks in each leg",
                options=[0.1, 0.2, 0.3, 0.4, 0.5],
                value=base.quantile,
                format_func="{:.0%}".format,
            )
            first_year = c2.number_input(
                "First test year", min_value=2007, max_value=2020, value=base.first_test_year, step=1
            )
            seed = c2.number_input("LightGBM seed", min_value=0, max_value=10_000, value=base.seed, step=1)
            diagnostics = c3.checkbox(
                "Also run seed checks and ablations",
                value=False,
                help="About 6 to 7 minutes of compute instead of about 1 minute.",
            )
            submitted = c3.form_submit_button("Run backtest", type="primary")
        if submitted:
            new = Config()
            new.data_dir = base.data_dir
            new.cost_bps = float(cost)
            new.quantile = float(quantile)
            new.first_test_year = int(first_year)
            new.seed = int(seed)
            new.run_ablations = bool(diagnostics)
            out = ROOT / "runs" / f"app-{datetime.now():%Y%m%d-%H%M%S}"
            from quantml.experiment import run_and_write

            st.caption("Keep this tab open until the run finishes: changing a setting elsewhere on the page stops it.")
            with st.status("Running the walk-forward backtest...", expanded=True) as box:
                try:
                    s = run_and_write(new, out, offline=True, charts=False, progress=box.write)
                except Exception as exc:  # show the failure on the page rather than a bare traceback
                    box.update(label="Backtest failed", state="error")
                    st.exception(exc)
                    st.stop()
            res, sig_new = s["strategies"]["lightgbm:long_short"], s["signals"]["lightgbm"]
            st.session_state["flash"] = (
                f"Backtest finished, now showing runs/{out.name}. LightGBM long-short Sharpe {num(res['sharpe'])}, "
                f"annual excess return {pct(res['ann_excess_return'])}, mean IC {num(sig_new['ic_mean'], 4)}."
            )
            st.session_state["select_next"] = f"runs/{out.name}"
            st.rerun()

# ---------------------------------------------------------------- about
with tabs[6]:
    st.markdown(
        f"""
**Data.** Daily adjusted closes and volumes for the 100 stocks in today's S&P 100, plus SPY and the
13-week T-bill rate, from Yahoo Finance through `yfinance` ({cfg.get("data_start")} to {cfg.get("data_end")}).
One known bad price (DHR on 2016-07-05, a spin-off adjustment) is corrected and listed in the report.

**Features.** 16 signals computed only from data up to the signal date: momentum (3, 6 and 12-1 months),
short-term reversal (5 and 21 days), risk (volatility, beta, idiosyncratic volatility, largest daily
return, skew), liquidity (dollar volume, Amihud illiquidity, volume trend) and trend (distance from the
52-week high, 50/200-day moving-average ratio). Each is ranked across stocks on every date.

**Label.** The return from the close after the signal to {cfg.get("horizon")} trading days later, ranked
across stocks.

**Validation.** Yearly expanding-window walk-forward from {cfg.get("first_test_year")}. Training rows whose
label window reaches the refit date are purged, with a further {cfg.get("embargo")}-day embargo.

**Models.** LightGBM (hyperparameters fixed before the first test run), ridge regression on the same
features, and plain 12-1 momentum as the classic factor baseline.

**Portfolio.** Every {cfg.get("rebalance_every")} trading days, go long the top {pct(cfg.get("quantile"), False, 0)}
and short the bottom {pct(cfg.get("quantile"), False, 0)}, equal-weighted and traded one day after the signal.
Weights drift with prices between rebalances.

**Caveats.** Survivorship bias (today's members only); a single 100-stock universe; Sharpe ratios that
move with the random seed and the download date; CAPM alphas that are at best marginally significant; and an
IC that fell in the second half of the test period. The full write-up is in the [README]({REPO_URL}#readme).
"""
    )
