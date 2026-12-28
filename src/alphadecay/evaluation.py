"""Performance statistics and backtest-overfitting diagnostics.

Includes the probabilistic and deflated Sharpe ratios (Bailey & Lopez de Prado,
2012, 2014) and the probability of backtest overfitting via combinatorially
symmetric cross-validation (Bailey, Borwein, Lopez de Prado & Zhu, 2017).
"""
from __future__ import annotations

from itertools import combinations
import math

import numpy as np
import pandas as pd
from scipy import stats

EULER_GAMMA = 0.5772156649015329


def _clean(r: pd.Series) -> pd.Series:
    return pd.Series(r).dropna()


def ann_mean(r, periods=12):
    return _clean(r).mean() * periods


def ann_vol(r, periods=12):
    return _clean(r).std(ddof=1) * math.sqrt(periods)


def sharpe(r, periods=12):
    r = _clean(r)
    sd = r.std(ddof=1)
    return np.nan if sd == 0 or len(r) < 2 else r.mean() / sd * math.sqrt(periods)


def newey_west_se(x: np.ndarray, lags: int) -> float:
    """HAC standard error of the mean of ``x``."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    e = x - x.mean()
    lr = e @ e / n
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1)
        lr += 2 * w * (e[L:] @ e[:-L]) / n
    return math.sqrt(lr / n)


def t_stat(r, nw_lags: int = 0):
    r = _clean(r)
    if nw_lags:
        return r.mean() / newey_west_se(r.values, nw_lags)
    return r.mean() / (r.std(ddof=1) / math.sqrt(len(r)))


def drawdown(r) -> pd.Series:
    wealth = (1 + _clean(r)).cumprod()
    return wealth / wealth.cummax() - 1


def max_drawdown(r):
    return drawdown(r).min()


def summary(r, nw_lags: int = 6) -> dict:
    r = _clean(r)
    return {
        "months": len(r),
        "mean_pct_month": r.mean() * 100,
        "ann_return_pct": ann_mean(r) * 100,
        "ann_vol_pct": ann_vol(r) * 100,
        "sharpe": sharpe(r),
        "t_stat_nw": t_stat(r, nw_lags),
        "max_drawdown_pct": max_drawdown(r) * 100,
        "skew": stats.skew(r),
        "worst_month_pct": r.min() * 100,
    }


def summary_table(series: dict, **kw) -> pd.DataFrame:
    return pd.DataFrame({k: summary(v, **kw) for k, v in series.items()}).T


def alpha_regression(r: pd.Series, factors: pd.DataFrame, nw_lags: int = 6) -> dict:
    """OLS of returns on factors with Newey-West t-statistics."""
    df = pd.concat([r.rename("y"), factors], axis=1).dropna()
    y = df["y"].values
    X = np.column_stack([np.ones(len(df)), df[factors.columns].values])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    S = (X * resid[:, None]).T @ (X * resid[:, None]) / n
    for L in range(1, nw_lags + 1):
        w = 1 - L / (nw_lags + 1)
        G = (X[L:] * resid[L:, None]).T @ (X[:-L] * resid[:-L, None]) / n
        S += w * (G + G.T)
    cov = n * XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.diag(cov))
    names = ["alpha"] + list(factors.columns)
    out = {f"{nm}": b for nm, b in zip(names, beta)}
    out.update({f"t_{nm}": b / s for nm, b, s in zip(names, beta, se)})
    out["alpha_ann_pct"] = beta[0] * 12 * 100
    out["r2"] = 1 - resid.var() / y.var()
    return out


# --- Sharpe-ratio inference -------------------------------------------------

def probabilistic_sharpe_ratio(r, sr_benchmark: float = 0.0) -> float:
    """P(true SR > benchmark) given sample length, skew and kurtosis.
    Sharpe ratios here are per-period (not annualised)."""
    r = _clean(r)
    n = len(r)
    sr = r.mean() / r.std(ddof=1)
    g3 = stats.skew(r)
    g4 = stats.kurtosis(r, fisher=False)
    denom = math.sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2, 1e-12))
    return float(stats.norm.cdf((sr - sr_benchmark) * math.sqrt(n - 1) / denom))


def expected_max_sharpe(n_trials: int, sr_variance: float) -> float:
    """Expected maximum of ``n_trials`` per-period Sharpe ratios under the null
    of zero true skill (False Strategy Theorem)."""
    if n_trials <= 1:
        return 0.0
    z1 = stats.norm.ppf(1 - 1 / n_trials)
    z2 = stats.norm.ppf(1 - 1 / (n_trials * math.e))
    return math.sqrt(sr_variance) * ((1 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)


def deflated_sharpe_ratio(r, n_trials: int, sr_variance: float) -> float:
    """PSR against the Sharpe ratio you would expect from the best of
    ``n_trials`` skill-less strategies. ``sr_variance`` is the cross-trial
    variance of per-period Sharpe ratios."""
    return probabilistic_sharpe_ratio(r, expected_max_sharpe(n_trials, sr_variance))


def trial_sharpe_variance(trials: pd.DataFrame) -> float:
    srs = trials.mean() / trials.std(ddof=1)
    return float(srs.var(ddof=1))


def pbo_cscv(trials: pd.DataFrame, n_splits: int = 16) -> dict:
    """Probability of backtest overfitting via CSCV.

    ``trials`` is T x N: the return series of N strategy variants. Rows are cut
    into ``n_splits`` blocks; for every way of picking half the blocks as
    in-sample, the best in-sample variant is found and its out-of-sample rank
    recorded. PBO is the share of splits where that winner falls in the bottom
    half out of sample.
    """
    M = trials.dropna().values
    T, N = M.shape
    n_splits -= n_splits % 2
    blocks = np.array_split(np.arange(T), n_splits)
    logits, is_best_oos_sr = [], []
    for combo in combinations(range(n_splits), n_splits // 2):
        is_idx = np.concatenate([blocks[i] for i in combo])
        oos_idx = np.concatenate([blocks[i] for i in range(n_splits) if i not in combo])
        def sr(idx):
            x = M[idx]
            return x.mean(0) / x.std(0, ddof=1)
        sr_is, sr_oos = sr(is_idx), sr(oos_idx)
        best = int(np.argmax(sr_is))
        rank = stats.rankdata(sr_oos)[best] / (N + 1)  # relative rank in (0,1)
        logits.append(math.log(rank / (1 - rank)))
        is_best_oos_sr.append(sr_oos[best])
    logits = np.array(logits)
    return {
        "pbo": float((logits <= 0).mean()),
        "n_combinations": len(logits),
        "median_logit": float(np.median(logits)),
        "mean_oos_sr_of_is_winner_ann": float(np.mean(is_best_oos_sr) * math.sqrt(12)),
    }
