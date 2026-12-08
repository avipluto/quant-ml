# quant-ml: ranking S&P 100 stocks with gradient boosting, tested honestly

A cross-sectional equity model in the style of a quant research desk. About once a month (every 21
trading days) it scores 100 large US stocks on 16 price and volume features, goes long the top fifth and
short the bottom fifth, and pays transaction costs and borrow fees. It is evaluated out of sample from 2010 to 2026 with a purged
walk-forward. LightGBM is compared with a linear model, a classic momentum factor and buy-and-hold, and
every number below comes from `quantml run` on free Yahoo Finance data.

## Results at a glance

Out of sample from January 2010 to November 2026: 202 rebalances, 17 annual refits. Figures are
net of 10 bps per unit traded and a 50 bps/yr borrow fee. Full tables are in
[`results/report.md`](results/report.md).

| Signal | Mean IC (t-stat) | Long-short Sharpe [95% CI] | Ann. return | Max drawdown | Turnover / rebalance | Beta | CAPM alpha (t) |
|---|---|---|---|---|---|---|---|
| **LightGBM** | **0.0425 (4.09)** | 0.58 [0.11, 1.06] | 7.6% | -20.0% | 49% | 0.28 | 4.0% (1.35) |
| Ridge (linear) | 0.0362 (2.89) | 0.64 [0.16, 1.11] | 10.1% | -28.8% | 36% | 0.41 | 4.9% (1.40) |
| 12-1 momentum | 0.0230 (1.37) | 0.14 [-0.33, 0.62] | 3.1% | -51.2% | 28% | 0.12 | 1.5% (0.30) |

**What the numbers say, without spin:**

- **LightGBM ranks stocks best.** It has the highest IC (t = 4.1), a positive IC at 61% of rebalances and the
  best pick hit rate (52.4%). Ridge has t = 2.9 and momentum t = 1.4. Before costs its long-short Sharpe
  is the highest (0.77 vs 0.75 for ridge).
- **Costs take back its edge.** LightGBM turns over 49% of the book per rebalance against ridge's 36%,
  so after costs the two Sharpes are well within each other's noise (0.58 vs 0.64, with 95% intervals
  about ±0.5 wide). The LightGBM figure also ranges from 0.52 to 0.75 across random seeds, and it
  was 0.68 on data re-downloaded a day later.
- **No reliable alpha once market beta is removed.** The long-short books are not market neutral
  (beta 0.28 to 0.41). CAPM alpha is about 4–5% a year with t ≈ 1.4. Across the five other LightGBM
  seeds, t ranges from 1.07 to 2.10; four of them sit just above the usual 1.96 cut-off, which is weak
  evidence after this many comparisons.
- **The edge has faded.** LightGBM's IC was 0.069 (t = 5.1) in the first half of the test period and
  0.016 (t = 1.0) in the second.
- **Most of the signal is a known tilt.** Within the index, both ML models go long the more volatile,
  less liquid names. Idiosyncratic volatility alone reaches a long-short Sharpe of 0.74. In a universe
  chosen with hindsight (today's S&P 100), that is the tilt survivorship bias rewards, so **treat every
  number here as an upper bound**. The equal-weight universe itself beats SPY by 4.7% a year of CAPM
  alpha (t = 5.5), which measures the bias directly.

So the main result is a clean, leak-tested pipeline that shows where a promising-looking ML signal comes
from. It is not a strategy to trade.

![Long-short equity curves](results/long_short_equity.png)

## Run it

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
quantml run
```

`quantml run` downloads daily prices from Yahoo Finance (free; about 8 MB, cached in `data/`), builds
features and labels, runs the walk-forward for every model, backtests, runs the diagnostics, and writes
`results/`. The published run took 386 s of compute on a laptop. Output:

| File | Contents |
|---|---|
| `report.md` | every table below, plus IC by year, feature importance, exposures, folds, data notes |
| `metrics.json` | all metrics, the full config, data fingerprint and download metadata |
| `daily_excess_returns.csv` | daily net returns (over T-bills) of every strategy |
| `ic_by_rebalance.csv` | the IC of every model at every rebalance |
| `*.png` | the charts in this README |

Useful flags: `--offline` (never download), `--end today` (extend the data), `--cost-bps 20`,
`--no-ablations` (skips ablation, seed and single-feature diagnostics; about a minute), `--out runs/x`
(write elsewhere). `quantml report` re-renders `report.md` from `metrics.json` without recomputing.
`pytest` runs the offline test suite in about a minute.

## Dashboard

`streamlit_app.py` is an interactive view of any results folder. It shows:

- equity curves, drawdowns and rolling Sharpe over a date range you pick
- IC at every rebalance and by year
- Sharpe at each cost level
- what each long-short book is betting on (feature exposures, LightGBM split gain, single-feature baselines)
- the robustness checks: two halves of the test period, other seeds, and feature groups removed

Every number comes from the saved metrics, except the statistics for the date range you pick, which are
computed from the same daily returns.

```powershell
pip install -e ".[app]"
streamlit run streamlit_app.py
```

The **Run a backtest** tab re-runs the walk-forward with a different cost, leg size, first test year or
seed. It needs the price cache in `data/` (from `quantml download` or an earlier `quantml run`) and never
downloads anything itself. Its runs are written to `runs/`, which git ignores, and can be opened from
the sidebar.

**Hosting it for free.** The dashboard only needs the committed `results/` folder, so it runs on
Streamlit Community Cloud. Sign in at share.streamlit.io with GitHub, choose *Create app*, then pick this
repository, branch `main` and file `streamlit_app.py`. The cloud installs the slim `requirements.txt`.
There is no price cache there, so the backtest tab explains how to run backtests locally instead.

## Method

### Data and universe
- **Universe:** the 100 companies in the S&P 100 as of December 2026 (Alphabet once, as GOOGL), listed in
  [`quantml/universe/sp100.csv`](quantml/universe/sp100.csv). A stock is eligible once it has 252 days of
  prices, so late listings (Tesla 2010, Meta 2012, Uber 2019, GE Vernova 2024...) join later.
  **This is today's membership, so the backtest has survivorship bias** (see caveats).
- **Prices:** daily split- and dividend-adjusted closes and volumes from Yahoo Finance via `yfinance`,
  2004-01-02 to 2026-11-30 (end date pinned so the results reproduce). SPY is the market; the 13-week
  T-bill yield (`^IRX`) is the risk-free rate.
- **One correction**, listed in [`corrections.csv`](quantml/universe/corrections.csv) and in every
  report: Yahoo's adjusted DHR series jumps +61% on 2016-07-05, the Fortive spin-off date. A holder's
  real return that day was roughly flat, so that single day's return is set to 0. Every other move over
  40% in a day was checked and left alone (AMD's +52% on earnings, Morgan Stanley in October 2008, ...).

### Features (16, computed from data up to the signal date only)

| Group | Features |
|---|---|
| Momentum | 3- and 6-month return; 12-month return skipping the last month (12-1) |
| Reversal | 5-day and 21-day return |
| Risk | 21- and 63-day volatility; 252-day beta to SPY; 63-day idiosyncratic volatility; largest daily return in 21 days; 63-day skewness |
| Liquidity | log 63-day average dollar volume (a size proxy); Amihud illiquidity; 5-day / 63-day volume |
| Trend | distance from the 52-week high; 50-day / 200-day moving-average ratio |

On each date every feature is converted to its cross-sectional rank in (-0.5, 0.5], which removes market-wide
moves and outliers. The same ranked inputs go to every model.

### Labels, timing and leakage control

```
signal at close of day t ── 1 day ──> trade at close of t+1 ── hold 21 days ──> close of t+22
                                      |<------------ label = return over this window ------------>|
```

- **Label:** the return from the close of t+1 to the close of t+22. The model is trained on its
  cross-sectional rank. Trading one day after the signal means the model never trades on the close it
  just observed.
- **Walk-forward:** the models are refit every January on all data before it (an expanding window from
  2005) and score that year's rebalances. Out of sample runs from 2010 to November 2026: 17 fits and
  202 rebalances.
- **Purge and embargo:** training rows are sampled weekly, so their 21-day labels overlap. A training row
  at date s is used for a fit at date T only if `s + 1 + 21 + 5 <= T` in trading days: its label must be
  fully known by T, plus a 5-day embargo. The tests check that this holds and that it is tight.
- **No tuning on the test period:** model settings were fixed before the first out-of-sample run.
  LightGBM uses 300 trees, learning rate 0.03, 15 leaves, at least 200 rows per leaf, 80% row and
  feature subsampling and L2 1.0. Ridge uses alpha 1. The ablation below is a diagnostic, not a model
  selection step.

### Models compared
- **LightGBM** gradient-boosted trees (regression on the label rank).
- **Ridge regression** on the same features: the linear baseline.
- **12-1 momentum**: rank stocks by their 12-1 return, with nothing fitted. This is the classic factor baseline.
- **Equal-weight universe** and **SPY buy-and-hold**: the long-only benchmarks.

### Portfolio and costs
- Rebalance every 21 trading days at the close. Long-short holds the top 20% at +1/n each and the bottom
  20% at -1/n each (about 19 names per side, dollar neutral, 2x gross). Long-only holds the top 20%.
- **Costs:** 10 bps per unit of notional traded (spread, impact and fees) at every rebalance, including
  the first. Short positions also pay a 50 bps/yr borrow fee. Weights drift with prices between rebalances,
  so turnover and costs are measured against drifted weights. Cash and short proceeds earn the T-bill rate.
- **Metrics:** IC is the Spearman correlation of scores with realised 21-day returns at each rebalance.
  Sharpe is annualised from daily returns in excess of T-bills, with a 95% interval from Lo (2002).
  Also reported: max drawdown, one-way turnover per rebalance, hit rate (the share of holding periods
  with a positive net return) and pick hit rate (the share of picks on the correct side of the median).

## Results in detail

All figures come from the published run in [`results/`](results/): data downloaded on 2026-12-07,
fingerprint `9548650cc6b3da1c`, 386 s of compute on a laptop. Running `quantml run` again on the same
cached data gives identical numbers: LightGBM is seeded and deterministic, and this was checked across
three full runs. **A fresh download will not match exactly**; see "Re-downloading the data" below.

### Signal quality

| Model | Mean IC | IC std | ICIR | t-stat | IC > 0 | Pick hit rate |
|---|---|---|---|---|---|---|
| LightGBM | 0.0425 | 0.148 | 0.288 | 4.09 | 60.9% | 52.35% |
| Ridge (linear) | 0.0362 | 0.178 | 0.203 | 2.89 | 54.5% | 51.86% |
| 12-1 momentum | 0.0230 | 0.238 | 0.097 | 1.37 | 54.5% | 50.44% |

An IC of 0.04 is a typical size for a real equity signal; 0.10 would be suspicious. The rebalances are
21 trading days apart and so are the labels, so the IC observations do not overlap and the t-stat is a
plain one.

### Transaction costs

![Sharpe vs cost](results/cost_sensitivity.png)

| Long-short Sharpe at one-way cost of | 0 bps | 5 bps | 10 bps | 20 bps | 40 bps |
|---|---|---|---|---|---|
| LightGBM | 0.77 | 0.68 | 0.58 | 0.40 | 0.04 |
| Ridge (linear) | 0.75 | 0.69 | 0.64 | 0.53 | 0.30 |
| 12-1 momentum | 0.21 | 0.18 | 0.14 | 0.08 | -0.05 |

LightGBM's higher turnover makes it the most cost-sensitive. At 20 bps, a realistic level for a smaller
fund, ridge is clearly better.

### Long-only books vs benchmarks (read with the survivorship warning)

![Long-only equity curves](results/long_only_equity.png)

| Strategy | CAGR | Ann. vol | Sharpe | Max DD | Active return vs equal weight | IR vs equal weight |
|---|---|---|---|---|---|---|
| LightGBM top 20% | 25.4% | 21.8% | 1.08 | -37.1% | 6.3% | 0.75 |
| Ridge top 20% | 26.1% | 23.2% | 1.05 | -35.4% | 7.2% | 0.70 |
| 12-1 momentum top 20% | 23.7% | 23.0% | 0.97 | -33.4% | 5.2% | 0.41 |
| Equal-weight universe | 18.8% | 17.3% | 1.00 | -33.9% | | |
| SPY buy-and-hold | 13.7% | 17.1% | 0.75 | -33.7% | | |

These CAGRs are not achievable. An equal-weight portfolio of today's S&P 100 "earned" 18.8% a year
against SPY's 13.7% only because we already know which companies would become the 100 largest. The fair
comparisons are strategy against equal-weight universe (the IR column) and strategy against strategy.

### What the long-short books are betting on

Average feature rank of the long leg minus the short leg (-1 to 1; 0 = neutral):

| | LightGBM | Ridge | 12-1 momentum |
|---|---|---|---|
| Amihud illiquidity | +0.32 | +0.50 | -0.07 |
| 63-day idiosyncratic volatility | +0.22 | +0.44 | +0.01 |
| 63-day volatility | +0.22 | +0.39 | +0.05 |
| log dollar volume (size) | -0.23 | -0.37 | +0.08 |
| distance from 52-week high | -0.21 | -0.28 | +0.36 |
| 12-1 momentum | +0.05 | +0.20 | +0.80 |

Both ML models buy the smaller, more volatile, less liquid names in the index and short the largest, most
liquid ones. To check how much of their result that tilt explains, every feature was also run alone as a
score, all 16 of them so none is cherry-picked (full table in the report). The strongest single features:

| Single feature as the score | Mean IC (t) | Long-short Sharpe | Beta |
|---|---|---|---|
| idiosyncratic volatility | 0.0440 (2.77) | 0.74 | 0.53 |
| 63-day volatility | 0.0435 (2.13) | 0.63 | 0.82 |
| 21-day volatility | 0.0406 (2.14) | 0.59 | 0.76 |
| Amihud illiquidity | 0.0352 (3.15) | 0.56 | -0.00 |

LightGBM matches the best single feature's IC with a steadier signal (a higher t-stat) and less market
beta, but it does not find much beyond these tilts.

### Robustness

![IC by year](results/ic_by_year.png)

**First half against second half** (the 202 rebalances split into equal halves):

| Model | IC 2010-01 to 2018-06 (t) | L/S Sharpe | IC 2018-06 to 2026-11 (t) | L/S Sharpe |
|---|---|---|---|---|
| LightGBM | 0.0691 (5.06) | 1.08 | 0.0159 (1.04) | 0.28 |
| Ridge (linear) | 0.0566 (3.23) | 0.93 | 0.0158 (0.89) | 0.50 |
| 12-1 momentum | 0.0403 (1.81) | 0.45 | 0.0056 (0.23) | -0.02 |

**Random seed** (the same LightGBM; only the subsampling seed changes):

| Seed | 7 (headline, fixed in advance) | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Mean IC | 0.0425 | 0.0445 | 0.0434 | 0.0448 | 0.0429 | 0.0421 |
| L/S Sharpe | 0.58 | 0.75 | 0.73 | 0.75 | 0.72 | 0.52 |

The IC is stable. The Sharpe of a 19-stocks-per-side book is not, so a Sharpe difference of 0.1 between
models means nothing here.

**Re-downloading the data.** The data was downloaded again on 2026-12-08 and the run repeated
without the extra diagnostics. Yahoo's numbers had barely changed: daily returns differed by at most
0.0000023 (rounding), GOOGL and UNH were rescaled by a constant for a new dividend, and volumes were
identical. The results:

| Model | Mean IC (t), 7 Dec data | Mean IC (t), 8 Dec data | L/S Sharpe, 7 Dec | L/S Sharpe, 8 Dec |
|---|---|---|---|---|
| LightGBM | 0.0425 (4.09) | 0.0429 (4.13) | 0.58 | 0.68 |
| Ridge (linear) | 0.0362 (2.89) | 0.0362 (2.89) | 0.64 | 0.63 |
| 12-1 momentum | 0.0230 (1.37) | 0.0230 (1.37) | 0.14 | 0.14 |

Near-ties in the cross-sectional ranks flip, a few borderline stocks change legs, and the trees grow
differently. The linear model and the single factor barely notice. That is the same lesson as the seed
check: LightGBM's IC is a stable measurement, but its Sharpe is only known to within about ±0.1, even
before the ±0.5 sampling error.

**Feature-group ablation** (LightGBM retrained without each group):

| Variant | Mean IC | IC t-stat | L/S Sharpe |
|---|---|---|---|
| all features | 0.0425 | 4.09 | 0.58 |
| without momentum | 0.0400 | 3.74 | 0.53 |
| without reversal | 0.0440 | 4.24 | 0.64 |
| without risk | 0.0373 | 3.60 | 0.60 |
| without liquidity | 0.0247 | 2.28 | 0.45 |
| without trend | 0.0497 | 4.77 | 0.91 |

Liquidity carries the most information. Dropping the trend features scores better on the test period,
but adopting that would be selecting on the test set, so the headline model keeps all 16 features.

### Research log: what changed after the first run

The model, features, hyperparameters, costs and portfolio rules are as they were fixed before the first
out-of-sample run. After that run:

1. **Data correction.** The first run used Yahoo's raw DHR series with the fake +61% spin-off day. With
   it, LightGBM's long-short Sharpe was 0.73 (9.8% a year) and its IC 0.0432. Correcting that one data
   point moved them to 0.58 and 0.0425, while ridge and momentum barely changed. A single bad price
   shifting a tree model's Sharpe by 0.15 is itself a finding: these Sharpe ratios are fragile.
2. **Diagnostics added, not tuning.** Beta, CAPM alpha, the long-minus-short exposures, the seed check,
   the single-feature baselines and the half-sample split were added to understand the result. None of
   them feeds back into the model.

## Caveats

- **Survivorship and look-ahead bias in the universe (the big one).** The stocks are today's S&P 100, so
  the backtest only holds companies that we know survived and grew. Long-only returns are clearly
  inflated: the equal-weight universe has 4.7% a year of CAPM alpha over SPY. The long-short result is
  probably inflated too, because the model's favourite tilt (smaller, more volatile names) is exactly
  where today's winners were hiding ten years ago. The fix is point-in-time index membership including
  delisted stocks (CRSP, Compustat or Norgate data), which is not free.
- **Weak statistics.** The Sharpe intervals are wide. CAPM alphas are at best marginally significant (t
  between 1.07 and 2.10 across LightGBM seeds). Several models and
  variants were compared, so the best of them is biased upward. The Lo (2002) interval assumes i.i.d.
  daily returns.
- **Signal decay.** Most of the IC comes from 2010–2018.
- **Simple cost model.** A flat 10 bps per unit traded with no market-impact scaling, trading at the
  close, all S&P 100 names assumed easy to borrow at 50 bps. That is reasonable for large caps at small
  size, not for a large fund.
- **Free data.** Yahoo's adjusted prices are back-adjusted and occasionally wrong (see the DHR
  correction). Another bad adjustment smaller than the 15% screen used here could remain. Yahoo also
  re-adjusts history, for example for new dividends, so a fresh download changes the fingerprint and
  moves LightGBM's Sharpe (see "Re-downloading the data").
- **No risk model.** The long-short books carry beta and size, volatility and liquidity exposures, and
  they are not sector neutral. A production version would neutralise these, or at least report results
  net of them.

## Tests and CI

`pytest` runs 43 offline tests, with no network: the pipeline tests use synthetic data, and the dashboard
tests check its helpers and render the app on the committed `results/`. A GitHub Actions workflow (`.github/workflows/ci.yml`) runs them with
`ruff` on Python 3.11 and 3.12. The leakage tests are the important ones:

- **Features ignore the future:** prices and volumes after a cut-off are randomly changed, and every
  feature up to the cut-off must stay identical.
- **The label window is correct:** the label at t equals `close[t+22] / close[t+1] - 1`, and it does not
  move when prices at or before t change.
- **The purge is correct and tight:** every training signal is at least 27 trading days before the fit
  date (1-day lag + 21-day label + 5-day embargo), so every label ends before the fit. The next sampled
  date would have broken that.
- **No free lunch from timing:** a score that knows the day-(t+1) return, which happens before the trade,
  must earn about nothing, while a score that knows the true label must make money. This catches an
  off-by-one between the signal, the trade and the P&L.
- **A planted signal is found and noise is not:** on synthetic data with a built-in reversal effect,
  LightGBM and ridge find it (IC > 0.05) and the ablation drops when reversal features are removed. On
  pure noise, every model's IC stays near 0.
- **Backtest accounting:** entry costs, 100% turnover on a full switch, weight drift, T-bill interest on
  short proceeds, borrow fees, and holding-period compounding are all checked by hand.

## Project layout

```
quantml/
  data.py       download, cache, calendar alignment, data corrections, fingerprint
  features.py   16 point-in-time features and cross-sectional ranking
  labels.py     forward returns aligned to the execution lag
  splits.py     walk-forward folds with purge and embargo
  models.py     LightGBM, ridge, single-factor scores
  backtest.py   daily simulation with drifting weights, costs, borrow, T-bill cash
  metrics.py    IC, Sharpe (with interval), drawdown, turnover, hit rates
  pipeline.py   the experiment: walk-forward, backtests, benchmarks, ablations, exposures
  report.py     report.md, metrics.json, CSVs, charts
  experiment.py one full run (load data, run the pipeline, write results); used by the CLI and the dashboard
  cli.py        `quantml download`, `quantml run`, `quantml report`
  dashboard.py  data helpers for the dashboard (growth curves, drawdowns, window statistics)
streamlit_app.py  the dashboard
tests/          offline tests on synthetic data, plus a dashboard smoke test on results/
results/        the published run
```

## License

MIT
