# Intraday time-of-day backtester

Do US stocks move in a predictable direction at certain times of the trading day? This project tests that on five years of 15-minute bars, picks the most promising time slots, and then trades them in a simulated account on data that came after the selection.

**Short answer: not in a way I could trade.** The chosen slots looked good on historical data but finished flat in the forward test (−0.15 % before costs, 49.7 % win rate). The details are below.

![Forward test equity curve](results/final/portfolio_equity_curve.png)

## What it does

1. **Collect data.** Downloads 15-minute bars from the Alpaca market-data API (IEX feed) for META, COIN, GOOGL, AMD, JPM, BAC, WMT, SPY, JNJ and XOM, about five years back (March 2021 – March 2026). Other notebooks use Polygon.io and yfinance for AAPL, MSFT, NVDA, TSLA and AMZN.
2. **Scan every time slot.** For each stock and each 15-minute slot it measures how often the bar closes up, the average move, and the probability of an up bar given that the previous bar was up or down, compared with the stock's baseline. Slots that appear on fewer than 30 % of trading days are dropped as noise.
3. **Test single slots ("Algorithm 1").** Enter at the open of a chosen 15-minute bar, long or short, and exit at the close of the same bar. Every slot is scored on win rate, total return, average win and loss, and maximum drawdown.
4. **Simulate a portfolio.** A $10,000 account trades the selected slots every day. At most 30 % of the current balance goes into one time slot, split evenly if several stocks trade at the same time.

## Results

### Forward test: 11 Mar – 18 Jun 2026

The slots were chosen on data up to 10 March 2026. The simulation then ran on bars after that date.

| | |
|---|---|
| Trading days | 70 |
| Trades | 350 |
| Win rate | 49.7 % (174 of 350) |
| Final balance | $9,984.52 (−0.15 %) |
| Maximum drawdown | −$458.49 (−4.6 %) |
| Transaction costs | not included |

| Slot (ET) | Direction | P&L |
|---|---|---|
| BAC 09:30 | Long | +$90.70 |
| WMT 10:15 | Long | +$1.96 |
| BAC 14:30 | Long | −$25.45 |
| JPM 09:30 | Long | −$33.27 |
| META 15:15 | Short | −$49.41 |

The account traded about $1.05 million in total. A cost of just 1 basis point per side would add about $210 of losses, so after realistic costs the result is clearly negative.

AAPL 10:45 short and TSLA 10:45 short were also in the slot list, but there was no data for them in this run, so they did not trade.

### Slot ranking

![Ranking of the final slots](results/final/algo1_final_comparison.png)

This chart covers 21 Dec 2025 – 22 Jun 2026 at $1,000 per trade. That window overlaps the forward test, so it describes the slots rather than proving anything about them. The numbers are in [`results/final/algo1_final_summary.csv`](results/final/algo1_final_summary.csv).

### Exploration

![Edge strength per stock](results/exploration/edge_strength_per_stock.png)

More charts are in [`results/exploration/`](results/exploration/): time-of-day heatmaps, conditional probabilities per stock, and the times when most stocks move together.

## Limitations

- **IEX feed.** Alpaca's free IEX feed covers only a small share of US volume, so its 15-minute bars can differ from the full consolidated market.
- **No costs.** Commissions, bid-ask spread and slippage are not modelled.
- **Many tests, no correction.** Several hundred stock / time / direction combinations were scanned and the best ones were picked by hand. Some of them will look good purely by chance, and I did not apply a multiple-testing correction.
- **Short forward test.** 70 trading days is too short to say much either way.

## What I would do next

- Add per-trade costs and slippage and rank slots on net returns.
- Use a walk-forward split: choose slots on one window, test on the next, and roll forward.
- Correct for the number of slots tested before calling anything an edge.
- Compare against SIP (full-market) data.

## Notebooks

| Notebook | Contents |
|---|---|
| [`01_time_of_day_backtest`](notebooks/01_time_of_day_backtest.ipynb) | The main pipeline: Alpaca download, slot scan with conditional probabilities, Algorithm 1 ranking, and the portfolio simulation |
| [`02_intraday_heatmaps`](notebooks/02_intraday_heatmaps.ipynb) | First time-of-day heatmaps with yfinance and Polygon |
| [`03_polygon_time_of_day_scan`](notebooks/03_polygon_time_of_day_scan.ipynb) | Per-stock heatmaps with times in both ET and Berlin time, plus the Polygon download script |
| [`04_early_experiments_weekly_patterns`](notebooks/04_early_experiments_weekly_patterns.ipynb) | Earlier experiments: buying the week's worst performer, and pattern tests with chi-square tests. The diagnostic cell stops with an error because `scipy.stats` has no `runs_test` |
| [`05_rl_trading_environment_draft`](notebooks/05_rl_trading_environment_draft.ipynb) | Draft of a reinforcement-learning trading environment (not finished) |

The notebooks are kept with their outputs, so the charts show on GitHub without running anything.

## Running it

```bash
pip install -r requirements.txt
cp .env.example .env    # then add your own keys
```

You need a free [Alpaca](https://alpaca.markets) account for notebook 01 and a [Polygon.io](https://polygon.io) key for notebooks 02 and 03. The notebooks read the keys from environment variables: `ALPACA_KEY_ID`, `ALPACA_SECRET_KEY` and `POLYGON_API_KEY`.

Market data is not included in this repository. The first cell of notebook 01 downloads it into a `stock_data/` folder, and later cells read from there.
