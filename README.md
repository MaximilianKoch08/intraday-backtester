# Intraday time-of-day backtester

Do US stocks move in a predictable direction at certain times of the trading day, by enough to trade? This repository tests that on five years of 15-minute bars for 11 large US stocks.

**Short answer: no tradable edge.** Before costs there is a faint tendency, mostly in the first 15 minutes after the open. Out of sample it was worth about 2.7 basis points (0.027 %) per trade, but trading costs are larger than that. With a realistic cost of 2 bps per side, the strategy loses money.

![Out-of-sample equity at different trading costs](results/v2/walkforward_equity.png)

The project has two versions:

- **v1** ([`notebooks/`](notebooks/)): the first exploration. I made heatmaps, scanned the time slots, picked the best-looking ones by hand and forward-tested them for 70 days.
- **v2** ([`backtester/`](backtester/)): a rebuild that answers the questions v1 couldn't. Is anything better than chance after testing 572 combinations? Does it survive trading costs? Do slots that did well in the past keep doing well?

## v2: method

**Data.** 15-minute bars from the Alpaca API (IEX feed) for AAPL, AMD, GOOGL, JNJ, JPM, META, MSFT, NVDA, TSLA, WMT and XOM, 10 Mar 2021 – 10 Mar 2026. That's 1,255 trading days and 356,212 regular-session bars. Pre-market and after-hours bars are dropped.

**The trade.** Enter at the open of one 15-minute bar and exit at its close, long or short. 11 stocks × 26 slots (09:30–15:45 New York time) × 2 directions gives **572 candidates**.

**Costs.** Each trade pays a fixed cost on entry and again on exit, standing for half the bid-ask spread plus slippage. Results are shown at 0, 1, 2 and 5 bps per side, with 2 bps as the base case.

**Alpha and beta.** Each candidate's returns are regressed on the market's return in the same 15-minute slot. This separates slots that only go up because the whole market goes up then (beta) from genuinely stock-specific moves (alpha). The data set has no SPY file, so the market is the equal-weighted average of the *other* 10 stocks in that slot. If a SPY file is present, SPY is used instead.

**Correcting for the search.** If you test 572 candidates that are pure noise, about 29 will have p < 5 % and the best will have a t-statistic of around 3.5. Five checks ask whether the best result is better than what the search alone would produce:

| Check | What it does | Threshold here |
|---|---|---|
| √(2 ln N) | The largest of N noise t-statistics lands around here | t > 3.56 |
| Bonferroni | Family-wise error rate of 5 %, assuming independent tests | t > 3.75 |
| Benjamini–Hochberg | Keeps the share of false discoveries below 10 % | depends on all p-values |
| Bootstrap max-t | Resamples whole trading days, so correlated candidates (the same slot in different stocks) stay correlated. Gives an adjusted p-value for each candidate | 95th percentile of max t = 3.75 |
| Deflated Sharpe ratio | Probability that the best Sharpe ratio beats the best one expected from 572 noise strategies (Bailey & López de Prado, 2014) | near 1 = real, near 0 = luck |

**Walk-forward test.** Choose slots using the previous 24 months only, trade them for the next 6 months, then roll forward. That gives six test periods from March 2023 to March 2026, three years in which no trade was chosen using the data it was traded on. Three selection rules are compared:

- **Top 5:** the five candidates with the best past average return. This is roughly how v1 chose.
- **√(2 ln N):** every candidate whose past t-statistic beats 3.56.
- **Bootstrap:** every candidate with a past bootstrap-adjusted p-value below 5 %.

## v2: results

### 1. Nothing survives the multiple-testing corrections

| | Before costs | 2 bps per side |
|---|---|---|
| Candidates with raw p < 5 % | 63 (29 expected by chance) | 0 |
| t above √(2 ln N) | 2 | 0 |
| t above Bonferroni | 0 | 0 |
| Benjamini–Hochberg discoveries (10 %) | 2 | 0 |
| Bootstrap-adjusted p < 5 % | 0 | 0 |

![Distribution of t-statistics](results/v2/tstat_distribution.png)

Before costs there are more small p-values than chance would give: 63 instead of 29. Most of that comes from the whole histogram sitting slightly right of zero. Over these five years, the average 15-minute slot rose by 0.25 bps, and 62 % of slots were positive. That's a general upward drift during the trading day, not a time-of-day effect.

Two slots pass √(2 ln N): **TSLA 15:45 long** (+5.3 bps per trade, t = 3.67) and **AAPL 09:45 long** (+4.0 bps, t = 3.62). Neither passes the bootstrap, which accounts for correlation between candidates (adjusted p = 0.066 and 0.077). The deflated Sharpe ratio of the best one is 0.42, so it's about as likely to be luck as not. At 2 bps per side the best candidate has t = 1.28, and nothing comes close.

### 2. Out of sample, the v1 approach only works without costs

| Selection rule | Cost per side | Trades | Total return (3 years) | Sharpe | t |
|---|---|---|---|---|---|
| Top 5 (v1 style) | 0 bps | 3,743 | +22.3 % | 1.33 | 2.29 |
| Top 5 (v1 style) | 1 bp | 3,743 | +5.3 % | 0.36 | 0.62 |
| Top 5 (v1 style) | 2 bps | 3,743 | −9.4 % | −0.61 | −1.06 |
| Top 5 (v1 style) | 5 bps | 1,003 | −29.7 % | −1.35 | −2.33 |
| √(2 ln N) | 0 bps | 617 | +2.6 % | 0.17 | 0.29 |
| Bootstrap | 0 bps | 248 | +1.7 % | 0.13 | 0.22 |

The top-5 slots earned about **2.7 bps per trade** out of sample before costs. A round trip at 2 bps per side costs 4 bps, so the costs are bigger than the edge. Break-even is roughly 1.3 bps per side. At 5 bps, few slots still had a positive past average after costs: 8 picks in total and none in the last window, which is why that curve goes flat at the end. The two strict rules found a few slots before costs, but those slots didn't pay afterwards. With any cost at all, the strict rules chose nothing.

### 3. Past winners only slightly stay winners

![Past vs future returns](results/v2/past_vs_future.png)

Across all six windows, the correlation between a slot's average return in training and in the next six months is **+0.11**. The top 10 % of slots averaged +3.9 bps per trade during training and **+0.7 bps** afterwards. Most of an in-sample edge disappears, which is exactly the pattern you'd expect when the best results of a search are partly luck.

### 4. The faint effect sits where the data is least reliable

19 of the 30 slots the top-5 rule picked were the **09:30 opening bar**. That's where:

- IEX data is weakest: the bar's "open" is the first trade on IEX, not the official opening auction price.
- Spreads are widest, so real costs are higher than the flat costs assumed here.

So even the faint before-cost effect may partly be a data artifact. Re-running on SIP data, which is one command (see below), would settle it.

Day-to-day autocorrelation of slot returns is close to zero (median +0.008), so treating days as independent in the t-tests and the bootstrap is reasonable.

All numbers above come from [`results/v2/summary.md`](results/v2/summary.md), which `backtester.run` generates, together with the CSVs behind every table.

## Limitations

- **IEX feed:** it covers a small share of US volume. The download script supports the full-market SIP feed, which Alpaca allows without a paid plan for data older than 15 minutes.
- **Flat costs:** real spreads change through the day and are widest at the open.
- **Idealised prices:** filling exactly at a bar's open and close price is optimistic.
- **Small universe:** 11 large-cap stocks.

## Running v2

```bash
pip install -r requirements.txt

# keys from a free Alpaca account
# Windows PowerShell:  $env:ALPACA_KEY_ID="..."; $env:ALPACA_SECRET_KEY="..."
# macOS / Linux:       export ALPACA_KEY_ID=... ALPACA_SECRET_KEY=...

python -m backtester.download --tickers SPY AAPL AMD GOOGL JNJ JPM META MSFT NVDA TSLA WMT XOM --years 5 --feed sip
python -m backtester.run --data stock_data --out results/v2
python -m pytest
```

With a SPY file in `stock_data/`, `run` uses SPY as the market automatically. A full run takes about 10 seconds. Useful options: `--cost-bps`, `--cost-grid`, `--train-months`, `--test-months`, `--top-k`, `--n-boot`.

### Tests

The 25 tests in [`tests/`](tests/) run on synthetic data where the right answer is known:

- **Pure noise:** the bootstrap raises a false alarm in at most 4 of 20 noise data sets (about 1 expected). The strict rules stay flat. Past and future returns are unrelated. Raw p-values are fooled, which is the problem the corrections solve.
- **Planted edge:** a planted edge of 8 bps per trade is found by the bootstrap, with nothing else flagged. A persistent edge is chosen in walk-forward and pays out of sample. Alpha and beta match a least-squares fit, and the planted edge shows up as alpha.
- **No look-ahead:** an edge that exists only inside one test period is never chosen for that period.
- **Plumbing:** t-statistics match SciPy, costs are charged on both sides, pre-market bars and bad prints are dropped, and the Alpaca download follows pagination. The download test uses a fake server.

### Code layout

| File | What it does |
|---|---|
| [`backtester/data.py`](backtester/data.py) | Loads bar files into a return panel: one return per day, stock and slot. Builds the market factor |
| [`backtester/stats.py`](backtester/stats.py) | Costs, t-statistics, alpha and beta, performance figures |
| [`backtester/multiple_testing.py`](backtester/multiple_testing.py) | √(2 ln N), Bonferroni, Benjamini–Hochberg, bootstrap max-t, deflated Sharpe ratio |
| [`backtester/walkforward.py`](backtester/walkforward.py) | Rolling windows, the three selection rules, the past-vs-future check |
| [`backtester/report.py`](backtester/report.py) | Charts and tables |
| [`backtester/run.py`](backtester/run.py) | Runs the whole study |
| [`backtester/download.py`](backtester/download.py) | Alpaca download, IEX or SIP |

## v1: the original notebooks

v1 downloaded the same kind of data and scanned every slot with heatmaps and conditional probabilities ("how often is this bar up if the previous one was up?"). It then hand-picked seven slots and ran a $10,000 forward test on new data from 11 March to 18 June 2026. At most 30 % of the account went into one slot, and no costs were charged. AAPL and TSLA had no data in that run, so five slots traded.

| | |
|---|---|
| Trading days | 70 |
| Trades | 350 |
| Win rate | 49.7 % |
| Result | $9,984.52 (−0.15 %) before costs |
| Maximum drawdown | −$458.49 (−4.6 %) |

![v1 forward test](results/v1/final/portfolio_equity_curve.png)

v1 had no costs, no correction for the many slots tested, and only one short forward test. Those gaps are what v2 was built to close. The v1 charts are in [`results/v1/`](results/v1/).

| Notebook | Contents |
|---|---|
| [`01_time_of_day_backtest`](notebooks/01_time_of_day_backtest.ipynb) | Alpaca download, slot scan with conditional probabilities, slot ranking, the forward test |
| [`02_intraday_heatmaps`](notebooks/02_intraday_heatmaps.ipynb) | First time-of-day heatmaps with yfinance and Polygon |
| [`03_polygon_time_of_day_scan`](notebooks/03_polygon_time_of_day_scan.ipynb) | Per-stock heatmaps in ET and Berlin time, and the Polygon download script |
| [`04_early_experiments_weekly_patterns`](notebooks/04_early_experiments_weekly_patterns.ipynb) | Earlier experiments: buying the week's worst performer, and chi-square pattern tests. The diagnostic cell stops with an error because `scipy.stats` has no `runs_test` |
| [`05_rl_trading_environment_draft`](notebooks/05_rl_trading_environment_draft.ipynb) | Draft of a reinforcement-learning trading environment (not finished) |

The notebooks are kept with their outputs, so the charts show on GitHub without running anything. Notebooks 02 and 03 need a Polygon.io key in the environment variable `POLYGON_API_KEY`.

Market data isn't included in this repository, because of its licence and size.
