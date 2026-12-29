"""Rebound-aware momentum: exposure rules that cut momentum when a rebound
after a bear market is likely, using only information available at the time.

Every rule returns an exposure series x_t aligned to the *return month* t:
x_t is computed from data up to the end of month t-1 and multiplies the
momentum return earned during t. Nothing here looks ahead.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .episodes import market_states


def _bear(mkt: pd.Series, lookback: int = 24) -> pd.Series:
    return market_states(mkt, lookback)["bear"]


def _mkt_vol(mkt: pd.Series, window: int = 6) -> pd.Series:
    """Trailing market volatility known at the start of month t."""
    return mkt.rolling(window).std().shift(1)


def plain(wml: pd.Series) -> pd.Series:
    return pd.Series(1.0, index=wml.index)


def vol_scaled(wml: pd.Series, window: int = 6, min_hist: int = 36, cap: float = 2.0) -> pd.Series:
    """Barroso and Santa-Clara: scale to a constant volatility. The target is the
    expanding average of past realised volatility, so the rule never peeks."""
    vol = wml.rolling(window).std().shift(1)
    target = vol.expanding(min_hist).mean()
    return (target / vol).clip(upper=cap)


def bear_cut(wml: pd.Series, mkt: pd.Series, level: float = 0.5, lookback: int = 24) -> pd.Series:
    """Hold ``level`` of the usual exposure while the market is in a bear state
    (down over the past ``lookback`` months), full exposure otherwise."""
    b = _bear(mkt, lookback).reindex(wml.index)
    return pd.Series(np.where(b == 1, level, 1.0), index=wml.index).where(b.notna())


def bear_vol_cut(wml: pd.Series, mkt: pd.Series, lookback: int = 24, window: int = 6,
                 min_hist: int = 36) -> pd.Series:
    """Rebounds are most violent when the market is in a bear state *and*
    volatile. Exposure: 0 in a bear state with market volatility above its
    expanding median, 0.5 in a calmer bear state, 1 otherwise."""
    b = _bear(mkt, lookback).reindex(wml.index)
    v = _mkt_vol(mkt, window).reindex(wml.index)
    high = v > v.expanding(min_hist).median()
    x = np.where(b == 1, np.where(high, 0.0, 0.5), 1.0)
    return pd.Series(x, index=wml.index).where(b.notna() & v.expanding(min_hist).median().notna())


def dynamic(wml: pd.Series, mkt: pd.Series, lookback: int = 24, window: int = 6,
            min_train: int = 60, cap: tuple = (-1.0, 2.0)) -> pd.Series:
    """Daniel and Moskowitz (2016) dynamic momentum, fitted walk-forward.

    Each month t, using only months before t: regress WML on a constant and
    bear x market variance (both known at the start of each month) to forecast
    WML_t, forecast its variance with trailing realised variance, and set
    x_t proportional to mean / variance, scaled so the median absolute
    exposure over the training window is 1.
    """
    b = _bear(mkt, lookback).reindex(wml.index)
    mvar = (_mkt_vol(mkt, window) ** 2).reindex(wml.index)
    z = b * mvar
    var_w = wml.rolling(window).var().shift(1).replace(0.0, np.nan)
    df = pd.DataFrame({"y": wml, "z": z, "v": var_w}).dropna()
    out = pd.Series(np.nan, index=wml.index)
    for i in range(min_train, len(df)):
        tr = df.iloc[:i]
        A = np.column_stack([np.ones(len(tr)), tr["z"].values])
        coef, *_ = np.linalg.lstsq(A, tr["y"].values, rcond=None)
        raw_tr = (A @ coef) / tr["v"].values
        scale = np.median(np.abs(raw_tr)) or 1.0
        t = df.index[i]
        mu = coef[0] + coef[1] * df.at[t, "z"]
        out.loc[t] = np.clip(mu / df.at[t, "v"] / scale, *cap)
    return out


def managed(wml: pd.Series, x: pd.Series, cost_per_unit: float) -> pd.Series:
    """x_t * WML_t less the cost of changing exposure. ``cost_per_unit`` is the
    one-way cost of trading one unit of the long-short book (both legs)."""
    x = x.reindex(wml.index)
    r = x * wml - cost_per_unit * x.diff().abs().fillna(0.0)
    return r.where(x.notna()).dropna()


def loser_hedge(winners: pd.Series, losers_short: pd.Series, mkt: pd.Series,
                switch_cost: float, index_cost: float = 0.0002, lookback: int = 24) -> pd.Series:
    """In a bear state, keep the winners but hedge with a short market position
    (index futures) instead of shorting the losers, whose rebounds cause the
    crashes. ``losers_short`` is the net return of being short the losers;
    ``switch_cost`` is charged on the loser leg each time the state flips."""
    b = _bear(mkt, lookback).reindex(winners.index)
    short_side = np.where(b == 1, -mkt.reindex(winners.index) - index_cost / 12, losers_short)
    r = winners + pd.Series(short_side, index=winners.index)
    flips = b.diff().abs().fillna(0.0)
    return (r - switch_cost * flips).where(b.notna()).dropna()
