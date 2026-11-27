"""Synthetic market data for the tests.

Every test builds data where the right answer is known: pure noise (nothing should
be found) or noise plus an edge planted in one stock and slot (it must be found).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backtester.data import SLOTS  # noqa: E402


def synthetic_panel(
    n_tickers: int = 6,
    n_days: int = 600,
    vol: float = 0.0020,
    market_vol: float = 0.0015,
    edges: dict | None = None,
    seed: int = 0,
    start: str = "2021-01-04",
) -> pd.DataFrame:
    """Return panel (days x (ticker, slot)) of slot returns.

    Each return = beta * market(day, slot) + own noise. `edges` maps
    (ticker, slot) -> extra mean return per trade, optionally limited to a date range:
    {("T0", "10:00"): 0.0008}  or  {("T0", "10:00"): (0.0008, "2023-01-01", "2023-07-01")}.
    """
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, periods=n_days)
    tickers = [f"T{i}" for i in range(n_tickers)]
    market = rng.normal(0, market_vol, size=(n_days, len(SLOTS)))
    betas = rng.uniform(0.6, 1.4, size=n_tickers)
    data = {}
    for i, t in enumerate(tickers):
        r = betas[i] * market + rng.normal(0, vol, size=(n_days, len(SLOTS)))
        data[t] = pd.DataFrame(r, index=days, columns=SLOTS)
    for (t, slot), spec in (edges or {}).items():
        if isinstance(spec, tuple):
            size, lo, hi = spec
            mask = (days >= pd.Timestamp(lo)) & (days < pd.Timestamp(hi))
        else:
            size, mask = spec, np.ones(n_days, dtype=bool)
        data[t].loc[mask, slot] += size
    panel = pd.concat(data, axis=1, names=["ticker", "slot"])
    panel.index.name = "date"
    return panel


def write_bar_files(panel: pd.DataFrame, folder: Path, extra_hours: bool = True) -> None:
    """Write a panel as v1-style CSV bar files (t in UTC), optionally with pre-market bars."""
    folder.mkdir(parents=True, exist_ok=True)
    for ticker in panel.columns.get_level_values("ticker").unique():
        rows = []
        for day, row in panel[ticker].iterrows():
            slots = list(row.items())
            if extra_hours:
                slots = [("08:00", 0.05)] + slots   # a pre-market bar that must be ignored
            for slot, r in slots:
                ts = pd.Timestamp(f"{day:%Y-%m-%d} {slot}", tz="America/New_York").tz_convert("UTC")
                rows.append({"t": ts.strftime("%Y-%m-%d %H:%M:%S+00:00"), "Open": 100.0, "High": 101.0,
                             "Low": 99.0, "Close": 100.0 * (1 + r), "Volume": 1000})
        df = pd.DataFrame(rows)
        first, last = panel.index.min(), panel.index.max()
        df.to_csv(folder / f"{ticker}_15m_{first:%Y-%m-%d}_{last:%Y-%m-%d}.csv", index=False)


@pytest.fixture
def noise_panel():
    return synthetic_panel(seed=1)
