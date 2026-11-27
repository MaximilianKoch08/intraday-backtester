"""Per-candidate statistics.

A *candidate* is one (ticker, slot, side) combination, e.g. ("JPM", "09:30", "long").
Its trade on a given day earns the slot's return (long) or minus it (short), less
trading costs. With 11 stocks x 26 slots x 2 sides there are 572 candidates.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as st

SIDES = ("long", "short")


def candidate_returns(panel: pd.DataFrame, cost_bps: float = 0.0) -> pd.DataFrame:
    """Net return of every candidate on every day.

    `cost_bps` is charged on each side of the trade (entry and exit), so a round
    trip costs 2 x cost_bps. It stands for half the bid-ask spread plus slippage.
    Columns: MultiIndex (ticker, slot, side).
    """
    round_trip = 2.0 * cost_bps / 1e4
    sides = {"long": panel - round_trip, "short": -panel - round_trip}
    out = pd.concat(sides, axis=1, names=["side", "ticker", "slot"])
    out = out.reorder_levels(["ticker", "slot", "side"], axis=1)
    return out.sort_index(axis=1)


def summarize(returns: pd.DataFrame) -> pd.DataFrame:
    """Trades, mean, volatility, t-statistic, one-sided p-value, hit rate and per-trade Sharpe.

    The t-statistic tests whether the mean return is above zero. Trades in the same
    slot on different days are treated as independent; intraday returns this short
    have almost no day-to-day autocorrelation; `run` measures and reports it.
    """
    x = returns.to_numpy(dtype=float)
    ok = ~np.isnan(x)
    n = ok.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n > 0, np.nansum(x, axis=0) / n, np.nan)
        dev = np.where(ok, x - mean, 0.0)
        sd = np.sqrt((dev**2).sum(axis=0) / (n - 1))
        t = mean / (sd / np.sqrt(n))
        hit = np.where(ok, x > 0, False).sum(axis=0) / n
    p = st.t.sf(t, df=np.maximum(n - 1, 1))
    return pd.DataFrame(
        {
            "n_trades": n,
            "mean_bps": mean * 1e4,
            "vol_bps": sd * 1e4,
            "t_stat": t,
            "p_value": p,
            "hit_rate": hit,
            "sharpe_per_trade": mean / sd,
        },
        index=returns.columns,
    )


def market_for_candidates(market: pd.DataFrame, candidate_cols: pd.MultiIndex) -> pd.DataFrame:
    """Repeat the (ticker, slot) market return for each side of that candidate."""
    pairs = pd.MultiIndex.from_arrays(
        [candidate_cols.get_level_values("ticker"), candidate_cols.get_level_values("slot")]
    )
    m = market.reindex(columns=pairs)
    m.columns = candidate_cols
    return m


def alpha_beta(returns: pd.DataFrame, market: pd.DataFrame) -> pd.DataFrame:
    """Regress each candidate's return on the same-slot market return:  r = alpha + beta * m + e.

    A slot that only goes up because the whole market goes up in that slot has a
    large beta and no alpha. Alpha is what is left over. For shorts beta is negative.
    Returns alpha (bps per trade), its t-statistic, beta and R^2.
    """
    m_all = market_for_candidates(market, returns.columns)
    y, m = returns.to_numpy(float), m_all.to_numpy(float)
    ok = ~np.isnan(y) & ~np.isnan(m)
    n = ok.sum(axis=0).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        my = np.where(ok, y, 0).sum(0) / n
        mm = np.where(ok, m, 0).sum(0) / n
        dy = np.where(ok, y - my, 0.0)
        dm = np.where(ok, m - mm, 0.0)
        sxx = (dm**2).sum(0)
        beta = (dm * dy).sum(0) / sxx
        alpha = my - beta * mm
        resid = np.where(ok, dy - beta * dm, 0.0)
        ssr = (resid**2).sum(0)
        s2 = ssr / (n - 2)
        se_alpha = np.sqrt(s2 * (1.0 / n + mm**2 / sxx))
        r2 = 1.0 - ssr / (dy**2).sum(0)
    return pd.DataFrame(
        {"alpha_bps": alpha * 1e4, "alpha_t": alpha / se_alpha, "beta": beta, "r2": r2},
        index=returns.columns,
    )


def performance(daily: pd.Series, periods_per_year: int = 252) -> dict:
    """Summary of a daily return series (a strategy that may be flat on some days)."""
    r = daily.dropna()
    if r.empty:
        return {k: np.nan for k in ("total_return", "ann_return", "ann_vol", "sharpe", "t_stat", "max_drawdown", "days")}
    equity = (1.0 + r).cumprod()
    years = len(r) / periods_per_year
    sd = r.std(ddof=1)
    drawdown = equity / equity.cummax() - 1.0
    return {
        "total_return": equity.iloc[-1] - 1.0,
        "ann_return": equity.iloc[-1] ** (1.0 / years) - 1.0 if years > 0 else np.nan,
        "ann_vol": sd * np.sqrt(periods_per_year),
        "sharpe": r.mean() / sd * np.sqrt(periods_per_year) if sd > 0 else np.nan,
        "t_stat": r.mean() / (sd / np.sqrt(len(r))) if sd > 0 else np.nan,
        "max_drawdown": drawdown.min(),
        "days": len(r),
    }


def lag1_autocorrelation(returns: pd.DataFrame) -> pd.Series:
    """Day-to-day autocorrelation of each column, to check the independence assumption in `summarize`."""
    return returns.apply(lambda s: s.dropna().autocorr(lag=1))
