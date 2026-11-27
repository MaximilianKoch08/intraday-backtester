"""Corrections for testing many candidates at once.

If you test 572 candidates that are all pure noise, about 29 of them will have
p < 0.05 and the best one will have a t-statistic around 3. Every method here
answers the same question in a different way: is the best result better than
what the search alone would produce?

    max_normal_threshold   sqrt(2 ln N): roughly where the largest of N noise t-stats lands
    bonferroni_threshold   t needed for a family-wise error rate of alpha, assuming independence
    benjamini_hochberg     controls the share of false discoveries among the candidates you keep
    bootstrap_max_t        resamples whole days, so it accounts for candidates being correlated
    deflated_sharpe        probability the best Sharpe ratio beats the best one expected from N noise trials
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as st

EULER_GAMMA = 0.5772156649015329


def max_normal_threshold(n_tests: int) -> float:
    """sqrt(2 ln N). The maximum of N independent standard normals grows like this."""
    return float(np.sqrt(2.0 * np.log(n_tests)))


def bonferroni_threshold(n_tests: int, alpha: float = 0.05) -> float:
    """One-sided t (normal approximation) at which P(any of N noise tests passes) <= alpha."""
    return float(st.norm.isf(alpha / n_tests))


def benjamini_hochberg(p_values: np.ndarray, q: float = 0.10) -> np.ndarray:
    """Boolean mask of discoveries with the false discovery rate controlled at q."""
    p = np.asarray(p_values, dtype=float)
    keep = np.zeros(p.shape, dtype=bool)
    finite = np.isfinite(p)
    pf = p[finite]
    m = pf.size
    if m == 0:
        return keep
    order = np.argsort(pf)
    passed = pf[order] <= q * np.arange(1, m + 1) / m
    if passed.any():
        k = np.max(np.nonzero(passed)[0])
        idx = np.flatnonzero(finite)[order[: k + 1]]
        keep[idx] = True
    return keep


def _t_from_sums(n, s1, s2):
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s1 / n
        var = (s2 - n * mean**2) / (n - 1)
        return mean / np.sqrt(var / n)


def bootstrap_max_t(
    returns: pd.DataFrame,
    n_boot: int = 2000,
    seed: int = 0,
    batch: int = 200,
    min_trades: int = 30,
) -> tuple[pd.Series, np.ndarray]:
    """Family-wise adjusted p-values from the bootstrap distribution of the maximum t-statistic.

    1. Subtract each candidate's mean, so every candidate is pure noise with its real
       volatility and its real correlation to the others (the null hypothesis).
    2. Resample trading days with replacement. Whole days are drawn, so candidates that
       move together on the same day (the same slot in different stocks, long and short
       of the same slot) stay together.
    3. In each resample record the largest t-statistic over all candidates.
    4. A candidate's adjusted p-value is the share of resamples whose largest t is at
       least as big as the candidate's real t.

    This is the single-step max-t method (as in White's Reality Check). Resampled days
    are drawn independently, which assumes no autocorrelation between days.
    Returns (adjusted p-values indexed like the columns, the bootstrap max-t values).
    """
    x = returns.to_numpy(dtype=float)
    ok = ~np.isnan(x)
    n = ok.sum(axis=0).astype(float)
    usable = n >= min_trades
    with np.errstate(invalid="ignore"):
        mean = np.where(n > 0, np.where(ok, x, 0).sum(0) / n, 0.0)
    z = np.where(ok, x - mean, 0.0)[:, usable]
    okf = ok[:, usable].astype(float)
    z2 = z**2

    x0 = np.where(ok, x, 0.0)[:, usable]
    t_obs = np.full(x.shape[1], np.nan)
    t_obs[usable] = _t_from_sums(n[usable], x0.sum(0), (x0**2).sum(0))

    rng = np.random.default_rng(seed)
    n_days = x.shape[0]
    probs = np.full(n_days, 1.0 / n_days)
    maxima = []
    done = 0
    while done < n_boot:
        b = min(batch, n_boot - done)
        w = rng.multinomial(n_days, probs, size=b).astype(float)  # how often each day is drawn
        t_b = _t_from_sums(w @ okf, w @ z, w @ z2)
        maxima.append(np.nanmax(t_b, axis=1))
        done += b
    maxima = np.concatenate(maxima)

    p_adj = np.full(x.shape[1], np.nan)
    sorted_max = np.sort(maxima)
    exceed = n_boot - np.searchsorted(sorted_max, t_obs[usable], side="left")
    p_adj[usable] = (1.0 + exceed) / (1.0 + n_boot)
    return pd.Series(p_adj, index=returns.columns, name="p_bootstrap"), maxima


def expected_max_sharpe(sharpe_variance: float, n_trials: int) -> float:
    """Expected largest Sharpe ratio among N trials whose true Sharpe is zero
    (Bailey and Lopez de Prado, 2014)."""
    if n_trials < 2:
        return 0.0
    return float(
        np.sqrt(sharpe_variance)
        * ((1 - EULER_GAMMA) * st.norm.ppf(1 - 1 / n_trials) + EULER_GAMMA * st.norm.ppf(1 - 1 / (n_trials * np.e)))
    )


def deflated_sharpe(returns: pd.Series, sharpe_variance: float, n_trials: int) -> dict:
    """Deflated Sharpe ratio of one strategy picked as the best of `n_trials`.

    The observed Sharpe ratio is compared with the best Sharpe ratio expected from
    n_trials noise strategies, and the comparison is adjusted for the sample length,
    skew and fat tails of the returns. The result is a probability: values near 1 mean
    the strategy is unlikely to be a product of the search, values near 0 mean it is
    what the search would produce anyway. All Sharpe ratios are per trade, not annualised.
    """
    r = returns.dropna().to_numpy(float)
    t_obs = r.size
    sr = r.mean() / r.std(ddof=1)
    skew = st.skew(r)
    kurt = st.kurtosis(r, fisher=False)
    sr0 = expected_max_sharpe(sharpe_variance, n_trials)
    denom = np.sqrt(max(1e-12, 1 - skew * sr + (kurt - 1) / 4 * sr**2))
    z = (sr - sr0) * np.sqrt(t_obs - 1) / denom
    return {
        "sharpe_per_trade": float(sr),
        "expected_max_sharpe_under_noise": sr0,
        "skew": float(skew),
        "kurtosis": float(kurt),
        "n_trades": int(t_obs),
        "n_trials": int(n_trials),
        "deflated_sharpe": float(st.norm.cdf(z)),
    }
