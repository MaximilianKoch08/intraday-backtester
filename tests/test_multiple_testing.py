import numpy as np
import pandas as pd
import pytest

from backtester.multiple_testing import (
    benjamini_hochberg,
    bootstrap_max_t,
    deflated_sharpe,
    expected_max_sharpe,
    max_normal_threshold,
)
from backtester.stats import candidate_returns
from conftest import synthetic_panel


def test_sqrt_2lnN():
    assert max_normal_threshold(572) == pytest.approx(np.sqrt(2 * np.log(572)))


def test_benjamini_hochberg_textbook_example():
    p = np.array([0.01, 0.02, 0.03, 0.04, 0.20, np.nan])
    np.testing.assert_array_equal(benjamini_hochberg(p, q=0.10), [True, True, True, True, False, False])
    assert not benjamini_hochberg(np.array([0.5, 0.6]), q=0.10).any()


def test_bootstrap_controls_false_positives_on_pure_noise():
    """On noise, 'some candidate has adjusted p < 5%' should happen in about 5% of datasets."""
    false_alarms = 0
    for seed in range(20):
        X = candidate_returns(synthetic_panel(n_tickers=4, n_days=400, seed=100 + seed), 0.0)
        p, _ = bootstrap_max_t(X, n_boot=300, seed=seed)
        false_alarms += bool((p < 0.05).any())
    assert false_alarms <= 4          # expected 1 of 20; 5 or more would be very unlikely


def test_raw_p_values_are_fooled_by_noise():
    X = candidate_returns(synthetic_panel(n_tickers=6, n_days=400, seed=7), 0.0)
    from backtester.stats import summarize
    assert (summarize(X)["p_value"] < 0.05).sum() > 5       # the problem the corrections solve


def test_bootstrap_finds_a_planted_edge():
    panel = synthetic_panel(n_tickers=4, n_days=600, edges={("T2", "10:45"): 0.0008}, seed=11)
    p, _ = bootstrap_max_t(candidate_returns(panel, 0.0), n_boot=500, seed=0)
    assert p[("T2", "10:45", "long")] < 0.01
    assert (p < 0.05).sum() == 1


def test_deflated_sharpe_penalises_more_trials():
    r = pd.Series(np.random.default_rng(0).normal(0.0008, 0.002, 600))
    few = deflated_sharpe(r, sharpe_variance=0.002, n_trials=5)["deflated_sharpe"]
    many = deflated_sharpe(r, sharpe_variance=0.002, n_trials=5000)["deflated_sharpe"]
    assert many < few
    assert expected_max_sharpe(0.002, 5000) > expected_max_sharpe(0.002, 5)


def test_deflated_sharpe_of_best_noise_strategy_is_low():
    X = candidate_returns(synthetic_panel(n_tickers=6, n_days=500, seed=21), 0.0)
    from backtester.stats import summarize
    s = summarize(X)
    best = s["sharpe_per_trade"].idxmax()
    d = deflated_sharpe(X[best], float(s["sharpe_per_trade"].var()), len(s))
    assert d["deflated_sharpe"] < 0.9
