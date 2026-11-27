"""Walk-forward testing: choose slots on past data only, trade them on the next period, roll forward.

With a 24-month training window and a 6-month test window, five years of data give
six test periods (three years) in which every trade was chosen without seeing the
data it is traded on. Joining the test periods gives one honest out-of-sample record.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .multiple_testing import bootstrap_max_t, max_normal_threshold
from .stats import summarize

RULES = {
    "top_k": "Top 5 by past average return (how v1 chose)",
    "max_t": "Past t-stat above sqrt(2 ln N)",
    "bootstrap": "Bootstrap-adjusted p below 5%",
}


@dataclass(frozen=True)
class Window:
    """Training data is [train_start, test_start), test data is [test_start, test_end)."""
    train_start: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp

    def label(self) -> str:
        last = self.test_end - pd.Timedelta(days=1)
        return f"{self.test_start:%b %Y} - {last:%b %Y}"


def make_windows(dates: pd.DatetimeIndex, train_months: int = 24, test_months: int = 6) -> list[Window]:
    """Consecutive, non-overlapping test windows, each preceded by `train_months` of training data."""
    first, last = dates.min().normalize(), dates.max().normalize()
    windows = []
    test_start = first + pd.DateOffset(months=train_months)
    while test_start <= last:
        test_end = min(test_start + pd.DateOffset(months=test_months), last + pd.Timedelta(days=1))
        if test_end - test_start < pd.Timedelta(days=28):   # leftover stub at the end of the data
            break
        windows.append(Window(test_start - pd.DateOffset(months=train_months), test_start, test_end))
        test_start = test_start + pd.DateOffset(months=test_months)
    return windows


def select(
    train: pd.DataFrame,
    rule: str,
    k: int = 5,
    min_trades: int = 100,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> pd.MultiIndex:
    """Pick candidates using training data only.

    top_k      the k candidates with the highest average return (mean > 0)
    max_t      every candidate whose t-statistic beats sqrt(2 ln N), N = candidates tested
    bootstrap  every candidate whose bootstrap max-t adjusted p-value is below alpha
    """
    s = summarize(train)
    s = s[s["n_trades"] >= min_trades]
    if rule == "top_k":
        chosen = s[s["mean_bps"] > 0].nlargest(k, "mean_bps").index
    elif rule == "max_t":
        chosen = s[s["t_stat"] > max_normal_threshold(len(s))].index
    elif rule == "bootstrap":
        p, _ = bootstrap_max_t(train[s.index], n_boot=n_boot, seed=seed, min_trades=min_trades)
        chosen = p[p < alpha].index
    else:
        raise ValueError(f"unknown rule {rule!r}; choose from {list(RULES)}")
    return pd.MultiIndex.from_tuples(list(chosen), names=train.columns.names) if len(chosen) else train.columns[:0]


@dataclass
class WalkForwardResult:
    rule: str
    daily: pd.Series            # portfolio return on every test day (0 when nothing is traded)
    selections: pd.DataFrame    # one row per chosen candidate per window
    n_trades: int


def walk_forward(returns: pd.DataFrame, windows: list[Window], rule: str, **select_kwargs) -> WalkForwardResult:
    """Run one selection rule through all windows.

    Capital is split equally across the candidates chosen for a window, so the daily
    portfolio return is the sum of their trade returns divided by how many were chosen.
    A window with no chosen candidates is flat (return 0).
    """
    daily_parts, rows, n_trades = [], [], 0
    for i, w in enumerate(windows):
        train = returns.loc[(returns.index >= w.train_start) & (returns.index < w.test_start)]
        test = returns.loc[(returns.index >= w.test_start) & (returns.index < w.test_end)]
        assert train.index.max() < test.index.min(), "training data must end before the test period"
        chosen = select(train, rule, seed=i, **select_kwargs)
        if len(chosen):
            sub = test[chosen]
            daily = sub.fillna(0.0).sum(axis=1) / len(chosen)
            n_trades += int(sub.notna().to_numpy().sum())
            is_stats, oos_stats = summarize(train[chosen]), summarize(sub)
            for col in chosen:
                rows.append({
                    "window": w.label(), "ticker": col[0], "slot": col[1], "side": col[2],
                    "past_mean_bps": is_stats.loc[col, "mean_bps"], "past_t": is_stats.loc[col, "t_stat"],
                    "test_mean_bps": oos_stats.loc[col, "mean_bps"], "test_trades": oos_stats.loc[col, "n_trades"],
                })
        else:
            daily = pd.Series(0.0, index=test.index)
        daily_parts.append(daily)
    daily = pd.concat(daily_parts).sort_index()
    return WalkForwardResult(rule, daily, pd.DataFrame(rows), n_trades)


def past_vs_future(returns: pd.DataFrame, windows: list[Window], min_trades: int = 100) -> pd.DataFrame:
    """For every candidate and window: average return in training vs in the following test period.

    If good past slots stay good, the two are positively related. If the past ranking
    was luck, the test-period average is unrelated to it.
    """
    frames = []
    for w in windows:
        train = returns.loc[(returns.index >= w.train_start) & (returns.index < w.test_start)]
        test = returns.loc[(returns.index >= w.test_start) & (returns.index < w.test_end)]
        a, b = summarize(train), summarize(test)
        f = pd.DataFrame({
            "window": w.label(),
            "past_mean_bps": a["mean_bps"], "past_t": a["t_stat"], "past_trades": a["n_trades"],
            "test_mean_bps": b["mean_bps"], "test_trades": b["n_trades"],
        })
        frames.append(f[(f["past_trades"] >= min_trades) & (f["test_trades"] >= 20)])
    return pd.concat(frames)
