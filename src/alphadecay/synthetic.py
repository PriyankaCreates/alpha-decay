"""Synthetic markets with *known* properties, used to validate the engine.

If the pipeline cannot recover a momentum effect we planted ourselves, its
results on real data mean nothing. Nothing in the README's findings comes from
this module; it exists for tests and for a dry run when no data is available.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def simulate_panel(n_assets: int = 200, n_months: int = 360, drift_persistence: float = 0.95,
                   drift_vol: float = 0.004, idio_vol: float = 0.08, market_vol: float = 0.045,
                   reversal: float = -0.05, listing_gaps: bool = True,
                   seed: int = 0) -> pd.DataFrame:
    """Monthly returns where each stock has a slowly moving expected return.

    A persistent drift means past winners tend to keep winning (momentum by
    construction); ``reversal`` adds negative 1-month autocorrelation so the
    skip-a-month convention matters. With ``listing_gaps`` some stocks list late
    and some delist early (NaN), exercising the missing-data paths.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("1990-01-31", periods=n_months, freq="ME")
    mu = np.zeros(n_assets)
    beta = rng.uniform(0.6, 1.4, n_assets)
    prev_eps = np.zeros(n_assets)
    out = np.empty((n_months, n_assets))
    for t in range(n_months):
        mu = drift_persistence * mu + rng.normal(0, drift_vol, n_assets)
        m = rng.normal(0.006, market_vol)
        eps = rng.normal(0, idio_vol, n_assets)
        out[t] = mu + beta * m + eps + reversal * prev_eps
        prev_eps = eps
    df = pd.DataFrame(out, index=dates, columns=[f"S{i:03d}" for i in range(n_assets)])
    if listing_gaps:
        k = n_assets // 10
        for c in df.columns[:k]:
            df.loc[df.index[: rng.integers(12, n_months // 2)], c] = np.nan
        for c in df.columns[k: 2 * k]:
            df.loc[df.index[rng.integers(n_months // 2, n_months - 1):], c] = np.nan
    return df.clip(lower=-0.95)


def simulate_daily_prices(monthly: pd.DataFrame, days_per_month: int = 21, seed: int = 1) -> pd.DataFrame:
    """Daily close prices whose month-end values reproduce ``monthly`` returns
    (used to exercise the daily -> monthly and circuit-limit code)."""
    rng = np.random.default_rng(seed)
    frames = []
    level = pd.Series(100.0, index=monthly.columns)
    for d, row in monthly.iterrows():
        days = pd.bdate_range(d - pd.offsets.MonthBegin(1), d)
        n = len(days)
        shocks = rng.normal(0, 0.01, (n, len(row)))
        shocks -= shocks.mean(0)
        path = np.cumsum(shocks, axis=0)
        target = np.log1p(row.fillna(0).values)
        path = path - path[-1] + target  # end exactly at the month's return
        prices = level.values * np.exp(path)
        f = pd.DataFrame(prices, index=days, columns=monthly.columns)
        f.loc[:, row.isna()] = np.nan
        frames.append(f)
        level = pd.Series(prices[-1], index=monthly.columns)
    return pd.concat(frames)
