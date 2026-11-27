import numpy as np
import pandas as pd
import pytest
from scipy import stats as st

from backtester.data import market_panel
from backtester.stats import alpha_beta, candidate_returns, performance, summarize
from conftest import synthetic_panel


def test_costs_are_charged_on_both_sides():
    panel = synthetic_panel(n_tickers=2, n_days=30)
    X = candidate_returns(panel, cost_bps=2.0)
    long, short = X.xs("long", level="side", axis=1), X.xs("short", level="side", axis=1)
    # each round trip pays 2 x 2 bps = 4 bps, so long + short of the same bar = -8 bps
    np.testing.assert_allclose((long + short).to_numpy(), -8e-4)


def test_t_stat_matches_scipy():
    panel = synthetic_panel(n_tickers=2, n_days=200, seed=3)
    X = candidate_returns(panel, 0.0)
    col = X.columns[5]
    ours = summarize(X).loc[col]
    ref = st.ttest_1samp(X[col], 0.0, alternative="greater")
    assert ours["t_stat"] == pytest.approx(ref.statistic)
    assert ours["p_value"] == pytest.approx(ref.pvalue)


def test_missing_bars_are_skipped():
    panel = synthetic_panel(n_tickers=2, n_days=50)
    panel.iloc[:10, 0] = np.nan
    s = summarize(candidate_returns(panel, 0.0))
    assert s.loc[("T0", "09:30", "long"), "n_trades"] == 40


def test_alpha_beta_matches_least_squares():
    panel = synthetic_panel(n_tickers=4, n_days=300, edges={("T1", "14:00"): 0.0005}, seed=5)
    stocks, market, _ = market_panel(panel, benchmark=None)
    X = candidate_returns(stocks, 0.0)
    ab = alpha_beta(X, market)
    col = ("T1", "14:00", "long")
    beta, alpha = np.polyfit(market[("T1", "14:00")], X[col], 1)
    assert ab.loc[col, "beta"] == pytest.approx(beta)
    assert ab.loc[col, "alpha_bps"] == pytest.approx(alpha * 1e4)
    assert ab.loc[("T1", "14:00", "short"), "beta"] == pytest.approx(-beta)
    assert ab.loc[col, "alpha_t"] > 3          # the planted edge is alpha, not market exposure


def test_performance_of_known_series():
    daily = pd.Series([0.01, -0.01, 0.02, 0.0], index=pd.bdate_range("2024-01-01", periods=4))
    p = performance(daily)
    assert p["total_return"] == pytest.approx(1.01 * 0.99 * 1.02 - 1)
    assert p["max_drawdown"] == pytest.approx(-0.01)
    assert p["days"] == 4
