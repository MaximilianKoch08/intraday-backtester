"""Load 15-minute bars and turn them into per-slot returns.

A *slot* is one 15-minute bar of the regular session, named by its start time in
New York time: 09:30, 09:45, ..., 15:45 (26 slots). The trade studied everywhere
in this package is: buy (or short) at the slot's open, close at the same slot's close.

The result is a *return panel*: one row per trading day, one column per
(ticker, slot), holding  Close / Open - 1  for that bar.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

NY_TZ = "America/New_York"
SLOTS: list[str] = [
    f"{h:02d}:{m:02d}" for h in range(9, 16) for m in (0, 15, 30, 45) if (h, m) >= (9, 30)
]
_FILE_RE = re.compile(
    r"^(?P<ticker>[A-Z][A-Z0-9.]*)_15m_(?P<start>\d{4}-\d{2}-\d{2})_(?P<end>\d{4}-\d{2}-\d{2})\.csv$"
)


@dataclass
class PanelInfo:
    """What went into the return panel, for the report."""
    tickers: list[str]
    first_day: pd.Timestamp
    last_day: pd.Timestamp
    n_days: int
    bars_used: int
    bad_prints_removed: dict[str, int] = field(default_factory=dict)
    files: dict[str, str] = field(default_factory=dict)


def find_bar_files(folder: str | Path) -> dict[str, Path]:
    """Map ticker -> CSV in `folder` named like  AAPL_15m_2021-03-10_2026-03-09.csv.

    If a ticker has several files, the one with the latest end date wins.
    """
    files: dict[str, tuple[str, Path]] = {}
    for path in sorted(Path(folder).glob("*_15m_*.csv")):
        m = _FILE_RE.match(path.name)
        if not m:
            continue
        ticker, end = m["ticker"], m["end"]
        if ticker not in files or end > files[ticker][0]:
            files[ticker] = (end, path)
    return {t: p for t, (_, p) in sorted(files.items())}


def load_bars(path: str | Path) -> pd.DataFrame:
    """Read one bar file (columns t, Open, High, Low, Close, Volume; t in UTC).

    Returns the bars indexed by New York time, sorted, without duplicate timestamps.
    """
    df = pd.read_csv(path)
    missing = {"t", "Open", "Close"} - set(df.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    times = pd.to_datetime(df["t"], utc=True).dt.tz_convert(NY_TZ)
    cols = [c for c in ("Open", "High", "Low", "Close", "Volume") if c in df.columns]
    bars = df[cols].astype(float)
    bars.index = pd.DatetimeIndex(times, name="time")
    bars = bars[~bars.index.duplicated(keep="first")]
    return bars.sort_index()


def slot_returns(bars: pd.DataFrame, max_abs_return: float = 0.15) -> tuple[pd.Series, int]:
    """Open-to-close return of every regular-session bar, indexed by (date, slot).

    Bars outside 09:30-15:59 (pre- and after-market) are dropped. A 15-minute move
    larger than `max_abs_return` in a large-cap stock is almost always a bad print,
    so it is set to NaN and counted.
    """
    slot = np.asarray(bars.index.strftime("%H:%M"))
    keep = np.isin(slot, SLOTS) & (bars["Open"].to_numpy() > 0)
    b = bars[keep]
    r = (b["Close"] / b["Open"] - 1.0).to_numpy(dtype=float, copy=True)
    bad = np.abs(r) > max_abs_return
    r[bad] = np.nan
    dates = b.index.tz_localize(None).normalize()
    index = pd.MultiIndex.from_arrays([dates, slot[keep]], names=["date", "slot"])
    return pd.Series(r, index=index, name="ret"), int(bad.sum())


def build_return_panel(
    folder: str | Path,
    tickers: list[str] | None = None,
    max_abs_return: float = 0.15,
) -> tuple[pd.DataFrame, PanelInfo]:
    """Load every bar file in `folder` into one panel.

    Returns a DataFrame indexed by trading day with columns MultiIndex (ticker, slot),
    covering all 26 slots for every ticker (NaN where a bar is missing), plus PanelInfo.
    """
    files = find_bar_files(folder)
    if tickers:
        wanted = [t.upper() for t in tickers]
        missing = [t for t in wanted if t not in files]
        if missing:
            raise FileNotFoundError(f"no bar file for {missing} in {folder}")
        files = {t: files[t] for t in wanted}
    if not files:
        raise FileNotFoundError(f"no *_15m_*.csv files in {folder}")

    series, bad = {}, {}
    for ticker, path in files.items():
        s, n_bad = slot_returns(load_bars(path), max_abs_return)
        series[ticker] = s.unstack("slot")
        bad[ticker] = n_bad

    panel = pd.concat(series, axis=1, names=["ticker", "slot"])
    full_cols = pd.MultiIndex.from_product([list(files), SLOTS], names=["ticker", "slot"])
    panel = panel.reindex(columns=full_cols).sort_index()
    panel = panel.dropna(how="all")

    info = PanelInfo(
        tickers=list(files),
        first_day=panel.index.min(),
        last_day=panel.index.max(),
        n_days=len(panel),
        bars_used=int(panel.notna().to_numpy().sum()),
        bad_prints_removed=bad,
        files={t: p.name for t, p in files.items()},
    )
    return panel, info


def market_panel(panel: pd.DataFrame, benchmark: str | None = "SPY") -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Same-slot market return for every (ticker, slot) column.

    If `benchmark` (e.g. SPY) is in the panel, its slot return is the market and the
    benchmark is removed from the stocks being tested. Otherwise the market is the
    equal-weighted average of the *other* stocks in the same slot (leave-one-out),
    so a stock never helps explain its own return.

    Returns (stocks, market, description). `market` has exactly the columns of `stocks`.
    """
    tickers = list(panel.columns.get_level_values("ticker").unique())
    if benchmark and benchmark in tickers:
        stocks = panel.drop(columns=benchmark, level="ticker")
        stock_tickers = list(stocks.columns.get_level_values("ticker").unique())
        bench = panel[benchmark].reindex(columns=SLOTS)
        market = pd.concat({t: bench for t in stock_tickers}, axis=1, names=["ticker", "slot"])
        return stocks, market.reindex(columns=stocks.columns), f"{benchmark} (same 15-minute slot)"

    n_days, n_tickers, n_slots = len(panel), len(tickers), len(SLOTS)
    x = panel.reindex(columns=pd.MultiIndex.from_product([tickers, SLOTS])).to_numpy().reshape(
        n_days, n_tickers, n_slots
    )
    ok = ~np.isnan(x)
    total = np.where(ok, x, 0.0).sum(axis=1, keepdims=True)
    count = ok.sum(axis=1, keepdims=True)
    others_sum = total - np.where(ok, x, 0.0)
    others_n = count - ok
    with np.errstate(invalid="ignore", divide="ignore"):
        loo = np.where(others_n > 0, others_sum / others_n, np.nan)
    market = pd.DataFrame(loo.reshape(n_days, n_tickers * n_slots), index=panel.index, columns=panel.columns)
    desc = f"equal-weighted average of the other {n_tickers - 1} stocks in the same slot"
    return panel, market, desc
