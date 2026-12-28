"""Price-based signals and ML features.

Conventions
-----------
* ``returns`` is a wide DataFrame of simple monthly returns (index = month end,
  columns = assets). A value at month ``t`` is the return earned *during* ``t``.
* A signal dated ``t`` uses only information available at the close of ``t`` and
  is used to trade month ``t+1``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def cumulative_return(returns: pd.DataFrame, lookback: int, skip: int = 1) -> pd.DataFrame:
    """Cumulative return over months ``t-lookback+1 .. t-skip``.

    ``lookback=12, skip=1`` is the classic "12-1" momentum of Jegadeesh-Titman /
    Carhart: the past twelve months excluding the most recent one, which is
    dominated by short-term reversal. Requires every month in the window.
    """
    if lookback <= skip:
        raise ValueError("lookback must exceed skip")
    window = lookback - skip
    logr = np.log1p(returns)
    summed = logr.rolling(window, min_periods=window).sum().shift(skip)
    return np.expm1(summed)


def momentum(returns: pd.DataFrame, lookback: int = 12, skip: int = 1) -> pd.DataFrame:
    """Momentum score (alias for :func:`cumulative_return`)."""
    return cumulative_return(returns, lookback, skip)


def rolling_vol(returns: pd.DataFrame, window: int = 12) -> pd.DataFrame:
    return returns.rolling(window, min_periods=window).std()


def distance_to_high(returns: pd.DataFrame, window: int = 12) -> pd.DataFrame:
    """Price relative to its trailing ``window``-month high (George-Hwang style)."""
    price = (1 + returns.fillna(0)).cumprod()
    price = price.where(returns.notna())
    return price / price.rolling(window, min_periods=window).max() - 1


def cross_sectional_rank(df: pd.DataFrame) -> pd.DataFrame:
    """Per-date percentile rank centred on zero (range about -0.5..0.5)."""
    return df.rank(axis=1, pct=True) - 0.5


FEATURES = {
    "mom_12_1": lambda r: cumulative_return(r, 12, 1),
    "mom_6_1": lambda r: cumulative_return(r, 6, 1),
    "mom_3_1": lambda r: cumulative_return(r, 3, 1),
    "rev_1": lambda r: r,  # last month's return (short-term reversal)
    "mom_36_13": lambda r: cumulative_return(r, 36, 13),  # long-term reversal
    "vol_12": lambda r: rolling_vol(r, 12),
    "dist_high_12": lambda r: distance_to_high(r, 12),
}


def feature_panel(returns: pd.DataFrame, names: list[str] | None = None,
                  rank: bool = True) -> pd.DataFrame:
    """Long (date, asset) x feature frame. Features are cross-sectionally ranked
    by default so the model learns relative, not absolute, patterns."""
    names = names or list(FEATURES)
    cols = {}
    for n in names:
        f = FEATURES[n](returns)
        if rank:
            f = cross_sectional_rank(f)
        cols[n] = f.stack(future_stack=True)
    panel = pd.DataFrame(cols)
    panel.index.names = ["date", "asset"]
    return panel


def forward_target(returns: pd.DataFrame, rank: bool = True) -> pd.Series:
    """Next-month return aligned to the signal date ``t`` (the label)."""
    fwd = returns.shift(-1)
    if rank:
        fwd = cross_sectional_rank(fwd)
    s = fwd.stack(future_stack=True)
    s.index.names = ["date", "asset"]
    return s.rename("target")
