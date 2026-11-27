import pandas as pd

from backtester.stats import candidate_returns
from backtester.walkforward import make_windows, past_vs_future, walk_forward
from conftest import synthetic_panel


def test_windows_never_overlap_and_train_comes_first():
    days = pd.bdate_range("2021-03-11", "2026-03-10")
    windows = make_windows(days, train_months=24, test_months=6)
    assert len(windows) == 6
    for w in windows:
        assert w.train_start < w.test_start < w.test_end
    for a, b in zip(windows, windows[1:]):
        assert a.test_end == b.test_start


def test_persistent_edge_is_chosen_and_pays_out_of_sample():
    panel = synthetic_panel(n_tickers=4, n_days=900, edges={("T1", "15:30"): 0.0010}, seed=4)
    X = candidate_returns(panel, cost_bps=1.0)
    windows = make_windows(X.index, train_months=12, test_months=6)
    for rule in ("max_t", "bootstrap"):
        res = walk_forward(X, windows, rule, n_boot=300)
        chosen = set(zip(res.selections["ticker"], res.selections["slot"], res.selections["side"]))
        assert ("T1", "15:30", "long") in chosen
        assert res.daily.mean() > 0


def test_no_look_ahead():
    """An edge that only exists inside a test period must not be picked for that period."""
    days = pd.bdate_range("2021-01-04", periods=900)
    windows = make_windows(days, train_months=12, test_months=6)
    w = windows[1]
    panel = synthetic_panel(n_tickers=4, n_days=900, seed=8,
                            edges={("T3", "12:00"): (0.0030, w.test_start, w.test_end)})
    res = walk_forward(candidate_returns(panel, 0.0), windows, "top_k", k=5)
    picked_in_w = res.selections[res.selections["window"] == w.label()]
    assert not ((picked_in_w["ticker"] == "T3") & (picked_in_w["slot"] == "12:00")).any()


def test_strict_rules_stay_flat_on_noise():
    X = candidate_returns(synthetic_panel(n_tickers=4, n_days=900, seed=9), cost_bps=1.0)
    windows = make_windows(X.index, train_months=12, test_months=6)
    res = walk_forward(X, windows, "max_t")
    assert res.n_trades <= 0.05 * len(X) * len(windows)    # almost nothing passes


def test_past_vs_future_is_unrelated_on_noise():
    X = candidate_returns(synthetic_panel(n_tickers=6, n_days=900, seed=10), 0.0)
    long = X.xs("long", level="side", axis=1, drop_level=False)
    pvf = past_vs_future(long, make_windows(X.index, 12, 6))
    assert abs(pvf[["past_mean_bps", "test_mean_bps"]].corr().iloc[0, 1]) < 0.15
