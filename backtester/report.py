"""Charts and the markdown summary."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as st

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894"]   # blue, orange, aqua (validated categorical order)
NEUTRAL = "#8c8c8c"


def _style(ax, title: str, subtitle: str | None = None):
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=22 if subtitle else 10, fontweight="bold")
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9, color=INK2, va="bottom")


def _save(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def tstat_histogram(t_stats: pd.Series, n_tests: int, threshold: float, path: Path):
    """Histogram of every candidate's t-statistic against the standard normal curve noise would give."""
    t = t_stats.dropna().to_numpy()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bins = np.arange(-5, 5.25, 0.25)
    ax.hist(np.clip(t, -4.99, 4.99), bins=bins, color=SERIES[0], edgecolor="white", linewidth=1.5)
    xs = np.linspace(-5, 5, 400)
    ax.plot(xs, st.norm.pdf(xs) * len(t) * 0.25, color=INK, linewidth=1.4, linestyle="--")
    peak = st.norm.pdf(0) * len(t) * 0.25
    ax.text(0.9, peak * 0.95, "What pure noise\nwould look like", color=INK, fontsize=9, va="top")
    for x in (-threshold, threshold):
        ax.axvline(x, color=INK2, linewidth=1, linestyle=":")
    ax.text(threshold + 0.08, peak * 0.55, f"√(2 ln N) = {threshold:.2f}", color=INK2, fontsize=9)
    ax.set_xlabel("t-statistic of the average slot return (long side, before costs)", color=INK2, fontsize=9)
    ax.set_ylabel("Candidates", color=INK2, fontsize=9)
    _style(ax, "How strong are the time-of-day effects?",
           f"{len(t)} stock / slot combinations, full sample. Bars outside the dotted lines would be hard to explain by chance.")
    _save(fig, path)


def past_vs_future_scatter(df: pd.DataFrame, path: Path):
    """Average return while training vs in the following test period, one dot per candidate and window."""
    x, y = df["past_mean_bps"].to_numpy(), df["test_mean_bps"].to_numpy()
    lim_x = np.nanpercentile(np.abs(x), 99.5) * 1.1
    lim_y = np.nanpercentile(np.abs(y), 99.5) * 1.1
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.axhline(0, color=AXIS, linewidth=1)
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.scatter(x, y, s=12, color=SERIES[0], alpha=0.45, linewidths=0)
    slope, intercept, r, p, _ = st.linregress(x, y)
    xs = np.array([-lim_x, lim_x])
    ax.plot(xs, intercept + slope * xs, color=INK, linewidth=1.6)
    ax.text(0.98, 0.04, f"correlation {r:+.2f}  (slope {slope:+.2f})", transform=ax.transAxes,
            ha="right", color=INK, fontsize=9)
    ax.set_xlim(-lim_x, lim_x)
    ax.set_ylim(-lim_y, lim_y)
    ax.set_xlabel("Average return in the 24 training months (bps per trade)", color=INK2, fontsize=9)
    ax.set_ylabel("Average return in the next 6 months (bps per trade)", color=INK2, fontsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    _style(ax, "Do good slots stay good?", "Long side, before costs. One dot per stock, slot and test window.")
    _save(fig, path)


COST_RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]   # one hue, light = cheap, dark = expensive


def equity_by_cost(curves: dict[float, pd.Series], path: Path, start_capital: float = 10_000):
    """Out-of-sample equity of the v1-style rule at each cost level, joined across all test windows."""
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.axhline(start_capital, color=AXIS, linewidth=1)
    ends = []
    for (cost, daily), color in zip(sorted(curves.items()), COST_RAMP):
        eq = start_capital * (1 + daily.fillna(0)).cumprod()
        label = "before costs" if cost == 0 else f"{cost:g} {'bp' if cost == 1 else 'bps'} per side"
        ax.plot(eq.index, eq.to_numpy(), color=color, linewidth=1.8, label=label)
        ends.append((eq.iloc[-1], eq.index[-1], color, f"{label}: ${eq.iloc[-1]:,.0f}"))
    ends.sort()
    lo, hi = ax.get_ylim()
    last_y = -np.inf
    for y, x, color, text in ends:   # direct end labels, nudged apart so they never overlap
        y_txt = max(y, last_y + (hi - lo) * 0.065)
        ax.plot([x], [y], marker="o", markersize=5, color=color, markeredgecolor="white", markeredgewidth=1.2)
        ax.text(x + pd.Timedelta(days=14), y_txt, text, color=INK, fontsize=8.5, va="center")
        last_y = y_txt
    last_x = matplotlib.dates.date2num(max(x for _, x, _, _ in ends))
    ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonth=[1, 7]))
    ticks = [t for t in ax.get_xticks() if t <= last_x]
    ax.set_xlim(right=ax.get_xlim()[1] + 330)
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %Y"))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:,.0f}"))
    leg = ax.legend(loc="lower left", frameon=False, fontsize=9, title="Trading cost", title_fontsize=9)
    for text in leg.get_texts():
        text.set_color(INK)
    _style(ax, "Out-of-sample: the v1 way of choosing slots",
           "Each half-year, trade the 5 slots with the best past 24 months. $10,000 split equally across them.")
    _save(fig, path)


def fmt_pct(x, digits=1):
    return "–" if pd.isna(x) else f"{x * 100:+.{digits}f}%"


def fmt_num(x, digits=2):
    return "–" if pd.isna(x) else f"{x:.{digits}f}"


def markdown_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row.to_list()) + " |")
    return "\n".join(lines)
