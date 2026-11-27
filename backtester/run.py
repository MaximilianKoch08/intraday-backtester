"""Run the full study and write tables, charts and a summary.

    python -m backtester.run --data stock_data --out results/v2

Steps:
  1. Load 15-minute bars into a return panel (one return per day, stock and slot).
  2. Full-sample scan: statistics, alpha/beta against the market and every
     multiple-testing correction, before costs and at the base cost.
  3. Walk-forward test of three selection rules at several cost levels.
  4. Past-vs-future check: do slots that did well in training do well afterwards?
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import report
from .data import build_return_panel, market_panel
from .multiple_testing import (
    benjamini_hochberg,
    bonferroni_threshold,
    bootstrap_max_t,
    deflated_sharpe,
    max_normal_threshold,
)
from .stats import alpha_beta, candidate_returns, lag1_autocorrelation, performance, summarize
from .walkforward import RULES, make_windows, past_vs_future, walk_forward


def scan(stocks, market, cost_bps, n_boot, min_trades, seed):
    """Every candidate's statistics on the full sample, with all corrections applied."""
    X = candidate_returns(stocks, cost_bps)
    S = summarize(X).join(alpha_beta(X, market))
    S = S[S["n_trades"] >= min_trades].copy()
    X = X[S.index]
    p_boot, maxima = bootstrap_max_t(X, n_boot=n_boot, seed=seed, min_trades=min_trades)
    S["p_bootstrap"] = p_boot
    S["fdr_10pct"] = benjamini_hochberg(S["p_value"].to_numpy(), q=0.10)
    n = len(S)
    counts = {
        "candidates": n,
        "raw_p_below_5pct": int((S["p_value"] < 0.05).sum()),
        "expected_by_chance": round(0.05 * n, 1),
        "t_above_sqrt_2lnN": int((S["t_stat"] > max_normal_threshold(n)).sum()),
        "t_above_bonferroni": int((S["t_stat"] > bonferroni_threshold(n)).sum()),
        "fdr_10pct_discoveries": int(S["fdr_10pct"].sum()),
        "bootstrap_p_below_5pct": int((S["p_bootstrap"] < 0.05).sum()),
        "sqrt_2lnN": round(max_normal_threshold(n), 3),
        "bonferroni_t": round(bonferroni_threshold(n), 3),
        "bootstrap_max_t_95pct": round(float(np.quantile(maxima, 0.95)), 3),
    }
    return X, S, counts


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="stock_data", help="folder with TICKER_15m_START_END.csv files")
    ap.add_argument("--out", default="results/v2")
    ap.add_argument("--tickers", nargs="*", help="default: every file in --data")
    ap.add_argument("--benchmark", default="SPY", help="market ticker; if its file is missing, a leave-one-out average is used")
    ap.add_argument("--cost-bps", type=float, default=2.0, help="base cost per side in basis points")
    ap.add_argument("--cost-grid", type=float, nargs="+", default=[0.0, 1.0, 2.0, 5.0])
    ap.add_argument("--train-months", type=int, default=24)
    ap.add_argument("--test-months", type=int, default=6)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--min-trades", type=int, default=100)
    ap.add_argument("--n-boot", type=int, default=2000, help="bootstrap resamples for the full-sample scan")
    ap.add_argument("--n-boot-window", type=int, default=1000, help="bootstrap resamples inside each walk-forward window")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # 1. data
    panel, info = build_return_panel(args.data, args.tickers)
    stocks, market, market_desc = market_panel(panel, args.benchmark)
    print(f"{len(info.tickers)} tickers, {info.n_days} days ({info.first_day:%Y-%m-%d} to {info.last_day:%Y-%m-%d}), "
          f"{info.bars_used:,} bars. Market: {market_desc}")

    # 2. full-sample scan, before costs and at the base cost
    X0, S0, counts0 = scan(stocks, market, 0.0, args.n_boot, args.min_trades, args.seed)
    Xb, Sb, countsb = scan(stocks, market, args.cost_bps, args.n_boot, args.min_trades, args.seed)
    Sb.sort_values("t_stat", ascending=False).reset_index().to_csv(out / "candidates_full_sample.csv", index=False)

    dsr = {}
    for name, X, S in (("before_costs", X0, S0), ("at_base_cost", Xb, Sb)):
        best = S["sharpe_per_trade"].idxmax()
        dsr[name] = deflated_sharpe(X[best], sharpe_variance=float(S["sharpe_per_trade"].var()), n_trials=len(S))
        dsr[name]["candidate"] = " ".join(best)
    flagged = S0[(S0["fdr_10pct"]) | (S0["t_stat"] > max_normal_threshold(len(S0)))]
    flagged_before_costs = [
        {"candidate": " ".join(i), "mean_bps": round(r["mean_bps"], 2), "t": round(r["t_stat"], 2),
         "p_bootstrap": round(r["p_bootstrap"], 3)} for i, r in flagged.iterrows()
    ]

    gross_long = candidate_returns(stocks, 0.0).xs("long", level="side", axis=1, drop_level=False)
    ac = lag1_autocorrelation(gross_long)
    autocorr = {"median": float(ac.median()), "share_abs_above_0.1": float((ac.abs() > 0.1).mean())}

    # 3. walk-forward
    windows = make_windows(stocks.index, args.train_months, args.test_months)
    rows, base_curves, topk_curves, topk_slots = [], {}, {}, None
    for cost in args.cost_grid:
        X = candidate_returns(stocks, cost)
        for rule in RULES:
            res = walk_forward(X, windows, rule, k=args.top_k, min_trades=args.min_trades,
                               n_boot=args.n_boot_window)
            perf = performance(res.daily)
            rows.append({"rule": rule, "cost_bps": cost, "slots_chosen": len(res.selections),
                         "trades": res.n_trades, **perf})
            if rule == "top_k":
                topk_curves[cost] = res.daily
                if cost == 0:
                    topk_slots = res.selections
            if cost == args.cost_bps:
                base_curves[rule] = res.daily
                res.selections.to_csv(out / f"walkforward_selections_{rule}.csv", index=False)
    wf = pd.DataFrame(rows)
    wf.to_csv(out / "walkforward_summary.csv", index=False)
    pd.DataFrame(base_curves).to_csv(out / "walkforward_daily_returns.csv")

    # 4. past vs future
    pvf = past_vs_future(gross_long, windows, args.min_trades)
    pvf.reset_index().to_csv(out / "past_vs_future.csv", index=False)
    pvf_corr = float(pvf[["past_mean_bps", "test_mean_bps"]].corr().iloc[0, 1])
    top_decile = pvf.groupby("window", group_keys=False).apply(
        lambda g: g[g["past_mean_bps"] >= g["past_mean_bps"].quantile(0.9)])
    pvf_top = {"past_bps": float(top_decile["past_mean_bps"].mean()), "next_bps": float(top_decile["test_mean_bps"].mean())}

    # charts
    long0 = S0.xs("long", level="side")
    report.tstat_histogram(long0["t_stat"], len(S0), max_normal_threshold(len(S0)), out / "tstat_distribution.png")
    report.past_vs_future_scatter(pvf, out / "past_vs_future.png")
    report.equity_by_cost(topk_curves, out / "walkforward_equity.png")
    opening_share = float((topk_slots["slot"] == "09:30").mean()) if topk_slots is not None and len(topk_slots) else float("nan")

    summary = {
        "data": {"tickers": info.tickers, "first_day": f"{info.first_day:%Y-%m-%d}", "last_day": f"{info.last_day:%Y-%m-%d}",
                 "days": info.n_days, "bars": info.bars_used, "bad_prints_removed": sum(info.bad_prints_removed.values()),
                 "market": market_desc},
        "settings": vars(args),
        "scan_before_costs": counts0,
        "scan_at_base_cost": countsb,
        "deflated_sharpe_best": dsr,
        "flagged_before_costs": flagged_before_costs,
        "top_k_share_opening_bar": opening_share,
        "lag1_autocorrelation": autocorr,
        "windows": [w.label() for w in windows],
        "past_vs_future_correlation": pvf_corr,
        "past_vs_future_top_decile": pvf_top,
        "walkforward": rows,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    write_markdown(out / "summary.md", summary, Sb, wf, args)
    print(f"Done. Results in {out}/")
    return summary


def write_markdown(path: Path, s: dict, S: pd.DataFrame, wf: pd.DataFrame, args) -> None:
    c0, cb = s["scan_before_costs"], s["scan_at_base_cost"]
    top = S.sort_values("t_stat", ascending=False).head(10).reset_index()
    top_tbl = pd.DataFrame({
        "Stock": top["ticker"], "Slot (ET)": top["slot"], "Side": top["side"], "Trades": top["n_trades"],
        "Mean (bps)": top["mean_bps"].map(lambda v: f"{v:+.2f}"), "t": top["t_stat"].map(lambda v: f"{v:.2f}"),
        "Alpha (bps)": top["alpha_bps"].map(lambda v: f"{v:+.2f}"), "Beta": top["beta"].map(lambda v: f"{v:+.2f}"),
        "Bootstrap p": top["p_bootstrap"].map(lambda v: f"{v:.3f}"),
    })
    wf_tbl = wf.assign(
        Rule=wf["rule"].map(RULES), Cost=wf["cost_bps"].map(lambda v: f"{v:g} bps"),
        Trades=wf["trades"], Return=wf["total_return"].map(report.fmt_pct),
        Sharpe=wf["sharpe"].map(report.fmt_num), t=wf["t_stat"].map(report.fmt_num),
        **{"Max drawdown": wf["max_drawdown"].map(report.fmt_pct)},
    )[["Rule", "Cost", "Trades", "Return", "Sharpe", "t", "Max drawdown"]]
    d = s["data"]
    scan_tbl = pd.DataFrame({
        "": ["Candidates tested", "Raw p < 5%", "Expected by chance", "t above √(2 ln N)", "t above Bonferroni",
             "FDR 10% discoveries", "Bootstrap p < 5%"],
        "Before costs": [c0["candidates"], c0["raw_p_below_5pct"], c0["expected_by_chance"], c0["t_above_sqrt_2lnN"],
                         c0["t_above_bonferroni"], c0["fdr_10pct_discoveries"], c0["bootstrap_p_below_5pct"]],
        f"{args.cost_bps:g} bps per side": [cb["candidates"], cb["raw_p_below_5pct"], cb["expected_by_chance"],
                                             cb["t_above_sqrt_2lnN"], cb["t_above_bonferroni"],
                                             cb["fdr_10pct_discoveries"], cb["bootstrap_p_below_5pct"]],
    })
    text = f"""# Results

Generated by `python -m backtester.run`.

**Data:** {len(d['tickers'])} stocks ({', '.join(d['tickers'])}), {d['first_day']} to {d['last_day']}, {d['days']:,} trading days, {d['bars']:,} regular-session bars. {d['bad_prints_removed']} bad prints removed. Market factor: {d['market']}.

## Full-sample scan

| | Before costs | {args.cost_bps:g} bps per side |
|---|---|---|
""" + "\n".join(f"| {r[''] } | {r['Before costs']:g} | {r[f'{args.cost_bps:g} bps per side']:g} |" for _, r in scan_tbl.iterrows()) + f"""

Thresholds for N = {c0['candidates']}: √(2 ln N) = {c0['sqrt_2lnN']}, Bonferroni t = {c0['bonferroni_t']}, 95th percentile of the bootstrap max-t = {c0['bootstrap_max_t_95pct']} (before costs).

### Ten highest t-statistics at {args.cost_bps:g} bps per side

{report.markdown_table(top_tbl)}

Flagged before costs by √(2 ln N) or the 10% FDR: {', '.join(f"{f['candidate']} ({f['mean_bps']:+.2f} bps, t = {f['t']:.2f}, bootstrap p = {f['p_bootstrap']:.3f})" for f in s['flagged_before_costs']) or 'none'}.

**Deflated Sharpe ratio of the best candidate:**
{chr(10).join(f"- {k.replace('_', ' ')}: {v['candidate']}, per-trade Sharpe {v['sharpe_per_trade']:.3f} vs {v['expected_max_sharpe_under_noise']:.3f} expected from the best of {v['n_trials']} noise strategies → deflated Sharpe {v['deflated_sharpe']:.2f}" for k, v in s['deflated_sharpe_best'].items())}

Day-to-day autocorrelation of slot returns: median {s['lag1_autocorrelation']['median']:+.3f}; {s['lag1_autocorrelation']['share_abs_above_0.1'] * 100:.0f}% of slots above 0.1 in absolute value.

## Walk-forward (out-of-sample)

Test windows: {', '.join(s['windows'])}. Before costs, {s['top_k_share_opening_bar'] * 100:.0f}% of the slots the top-5 rule picked were the 09:30 opening bar.

{report.markdown_table(wf_tbl)}

## Past vs future

Correlation between a slot's average return in training and in the next 6 months: {s['past_vs_future_correlation']:+.3f}.
The top 10% of slots in training averaged {s['past_vs_future_top_decile']['past_bps']:+.2f} bps per trade there and {s['past_vs_future_top_decile']['next_bps']:+.2f} bps in the following period (before costs).
"""
    path.write_text(text)


if __name__ == "__main__":
    main()
