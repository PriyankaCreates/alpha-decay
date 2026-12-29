"""Anatomy of momentum crashes: drawdown episodes, crash months and the
market states that precede them.

Daniel and Moskowitz (2016) show that US momentum behaves like a short call on
the market after bear markets: when the market has fallen, the loser portfolio
is full of high-beta stocks, so a sharp rebound hits the short leg hardest.
These tools measure the same anatomy in any market so India and the US can be
compared on identical terms.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .evaluation import newey_west_se


def drawdown_episodes(r: pd.Series, min_depth: float = 0.20) -> pd.DataFrame:
    """Peak-to-trough-to-recovery episodes of a monthly return series.

    An episode starts at a wealth peak, reaches its trough, and ends when wealth
    regains the old peak (or is still open at the end of the sample). Only
    episodes at least ``min_depth`` deep are kept. Months are counted from the
    peak month to the trough month and from the trough month to recovery.
    """
    r = r.dropna()
    w = (1 + r).cumprod()
    w = pd.concat([pd.Series([1.0], index=[r.index[0] - pd.offsets.MonthEnd(1)]), w])
    peak = w.cummax()
    dd = w / peak - 1
    rows, i, n = [], 0, len(w)
    while i < n:
        if dd.iloc[i] < 0:
            start = i - 1  # last month at the peak
            j = i
            while j < n and dd.iloc[j] < 0:
                j += 1
            seg = dd.iloc[i:j]
            trough = seg.idxmin()
            depth = seg.min()
            recovered = j < n
            if depth <= -min_depth:
                t_pos = w.index.get_loc(trough)
                rows.append({
                    "peak": w.index[start], "trough": trough,
                    "recovery": w.index[j] if recovered else pd.NaT,
                    "depth_pct": depth * 100,
                    "months_to_trough": t_pos - start,
                    "months_to_recover": (j - t_pos) if recovered else np.nan,
                    "recovered": recovered,
                    "worst_month_pct": r.loc[w.index[start + 1]: trough].min() * 100,
                })
            i = j
        else:
            i += 1
    return pd.DataFrame(rows)


def market_states(mkt: pd.Series, lookback: int = 24) -> pd.DataFrame:
    """Ex-ante bear flag (cumulative market return over the past ``lookback``
    months below zero, known at t-1) and the same-month up flag."""
    cum = np.expm1(np.log1p(mkt).rolling(lookback).sum())
    bear = (cum.shift(1) < 0).astype(float).where(cum.shift(1).notna())
    up = (mkt > 0).astype(float)
    return pd.DataFrame({"bear": bear, "up": up, "mkt": mkt})


def optionality_regression(wml: pd.Series, mkt: pd.Series, lookback: int = 24,
                           nw_lags: int = 3) -> dict:
    """Daniel-Moskowitz (2016) regression:

        WML_t = a0 + aB*B + (b0 + bB*B + bBU*B*U) * Mkt_t + e

    B = bear market over the past ``lookback`` months (known at t-1), U = market
    up in month t. bBU < 0 means momentum is short a call after bear markets:
    it loses most when the market rebounds. Newey-West t-statistics.
    """
    s = market_states(mkt, lookback)
    df = pd.concat([wml.rename("y"), s], axis=1).dropna()
    B, U, M = df["bear"].values, df["up"].values, df["mkt"].values
    X = np.column_stack([np.ones(len(df)), B, M, B * M, B * U * M])
    y = df["y"].values
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    n = len(y)
    XtX_inv = np.linalg.inv(X.T @ X)
    S = (X * resid[:, None]).T @ (X * resid[:, None]) / n
    for L in range(1, nw_lags + 1):
        w = 1 - L / (nw_lags + 1)
        G = (X[L:] * resid[L:, None]).T @ (X[:-L] * resid[:-L, None]) / n
        S += w * (G + G.T)
    se = np.sqrt(np.diag(n * XtX_inv @ S @ XtX_inv))
    names = ["a0", "aB", "b0", "bB", "bBU"]
    out = {k: float(v) for k, v in zip(names, beta)}
    out.update({f"t_{k}": float(v / e) for k, v, e in zip(names, beta, se)})
    out["months"] = int(n)
    out["bear_months"] = int(B.sum())
    # implied market betas in each state
    out["beta_bull"] = out["b0"]
    out["beta_bear_down"] = out["b0"] + out["bB"]
    out["beta_bear_up"] = out["b0"] + out["bB"] + out["bBU"]
    return out


def state_table(wml: pd.Series, mkt: pd.Series, lookback: int = 24) -> pd.DataFrame:
    """Mean momentum return, volatility and crash frequency by market state."""
    s = market_states(mkt, lookback)
    df = pd.concat([wml.rename("y"), s], axis=1).dropna()
    crash_cut = df["y"].quantile(0.05)
    groups = {
        "Normal (market up over past 24m)": df["bear"] == 0,
        "After a bear market, market falls": (df["bear"] == 1) & (df["up"] == 0),
        "After a bear market, market rebounds": (df["bear"] == 1) & (df["up"] == 1),
    }
    rows = {}
    for name, m in groups.items():
        y = df.loc[m, "y"]
        rows[name] = {
            "months": int(m.sum()),
            "share_of_months_pct": m.mean() * 100,
            "mean_pct": y.mean() * 100,
            "t_mean": y.mean() / newey_west_se(y.values, 3) if len(y) > 6 else np.nan,
            "vol_pct_month": y.std() * 100,
            "worst_pct": y.min() * 100,
            "share_of_worst_5pct_months": ((df["y"] <= crash_cut) & m).sum() / (df["y"] <= crash_cut).sum() * 100,
        }
    return pd.DataFrame(rows).T


def leg_attribution(long_leg: pd.Series, short_leg: pd.Series, wml: pd.Series,
                    q: float = 0.05) -> dict:
    """In momentum's worst ``q`` months, how much of the loss came from losers
    rallying (short leg) versus winners falling (long leg)? ``short_leg`` is the
    return of the loser portfolio itself (the strategy is short it)."""
    df = pd.concat([long_leg.rename("W"), short_leg.rename("L"), wml.rename("WML")], axis=1).dropna()
    worst = df[df["WML"] <= df["WML"].quantile(q)]
    loss = worst["WML"].sum()
    return {
        "crash_months": int(len(worst)),
        "winners_mean_pct": worst["W"].mean() * 100,
        "losers_mean_pct": worst["L"].mean() * 100,
        "share_of_loss_from_losers_rallying_pct": float(-worst["L"].sum() / loss * 100) if loss else np.nan,
    }


def rolling_beta(y: pd.Series, x: pd.Series, window: int = 12) -> pd.Series:
    df = pd.concat([y, x], axis=1).dropna()
    cov = df.iloc[:, 0].rolling(window).cov(df.iloc[:, 1])
    return (cov / df.iloc[:, 1].rolling(window).var()).rename("beta")


def bear_spells(mkt: pd.Series, lookback: int = 24) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Contiguous runs of bear-state months (start, end)."""
    b = market_states(mkt, lookback)["bear"].fillna(0)
    spells, start = [], None
    for d, v in b.items():
        if v == 1 and start is None:
            start = d
        if v == 0 and start is not None:
            spells.append((start, prev))
            start = None
        prev = d
    if start is not None:
        spells.append((start, prev))
    return spells


def leave_one_spell_out(wml: pd.Series, mkt: pd.Series, lookback: int = 24,
                        min_months: int = 3) -> pd.DataFrame:
    """Re-estimate the rebound beta dropping each bear spell in turn, to show
    whether one episode (e.g. 2009) drives the result."""
    rows = []
    for a, b in bear_spells(mkt, lookback):
        n = len(mkt.loc[a:b])
        if n < min_months:
            continue
        keep = ~wml.index.to_series().between(a, b)
        o = optionality_regression(wml[keep.values], mkt, lookback)
        rows.append({"dropped_spell": f"{a:%Y-%m} to {b:%Y-%m}", "months_dropped": n,
                     "bBU": o["bBU"], "t_bBU": o["t_bBU"], "beta_bear_up": o["beta_bear_up"]})
    return pd.DataFrame(rows)
