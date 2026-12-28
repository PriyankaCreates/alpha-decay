"""Cross-sectional sort portfolios with Jegadeesh-Titman overlapping holdings,
trading costs, tradability constraints (e.g. Indian circuit limits) and
delisting handling."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .costs import CostModel, trade_costs


def sort_weights(signal: pd.DataFrame, n_groups: int = 10, top_n: int | None = None,
                 weighting: str = "equal", size: pd.DataFrame | None = None,
                 leg: str = "long_short", min_assets: int = 10) -> pd.DataFrame:
    """Portfolio weights formed at each date from a signal.

    * Quantile sort (``n_groups``) or fixed count (``top_n``, useful for small
      cross-sections such as 12 industries).
    * ``weighting``: "equal" or "value" (needs ``size``, e.g. lagged market cap).
    * ``leg``: "long_short" (long sums to +1, short to -1), "long" or "short".
    Dates with fewer than ``min_assets`` valid signals get zero weights.
    """
    sig = signal.copy()
    valid = sig.notna()
    n_valid = valid.sum(axis=1)
    if top_n is not None:
        rank_desc = sig.rank(axis=1, ascending=False, method="first")
        rank_asc = sig.rank(axis=1, ascending=True, method="first")
        long = rank_desc <= top_n
        short = rank_asc <= top_n
    else:
        pct = sig.rank(axis=1, pct=True, method="first")
        group = np.ceil(pct * n_groups)
        long = group == n_groups
        short = group == 1

    if weighting == "equal":
        base = valid.astype(float)
    elif weighting == "value":
        if size is None:
            raise ValueError("value weighting needs size")
        base = size.reindex_like(sig).where(valid).fillna(0.0)
    else:
        raise ValueError(weighting)

    def leg_weights(mask):
        b = base.where(mask, 0.0)
        tot = b.sum(axis=1).replace(0, np.nan)
        return b.div(tot, axis=0).fillna(0.0)

    wl, ws = leg_weights(long), leg_weights(short)
    if leg == "long_short":
        w = wl - ws
    elif leg == "long":
        w = wl
    elif leg == "short":
        w = -ws
    else:
        raise ValueError(leg)
    w[n_valid < min_assets] = 0.0
    return w


def overlap(weights: pd.DataFrame, holding: int) -> pd.DataFrame:
    """Jegadeesh-Titman overlapping portfolios: each month 1/K of the book is
    rebalanced, so the position is the average of the last K formations."""
    if holding <= 1:
        return weights
    return weights.fillna(0.0).rolling(holding, min_periods=holding).mean()


def apply_tradability(target: pd.DataFrame, tradable: pd.DataFrame) -> pd.DataFrame:
    """Where an asset cannot be traded at a rebalance (e.g. it closed locked at an
    upper/lower circuit), keep its previous weight instead of the target."""
    tradable = tradable.reindex_like(target).fillna(True).astype(bool)
    out = target.copy()
    prev = pd.Series(0.0, index=target.columns)
    for t in target.index:
        row = target.loc[t].where(tradable.loc[t], prev)
        out.loc[t] = row
        prev = row
    return out


def backtest(weights: pd.DataFrame, returns: pd.DataFrame,
             cost_model: CostModel | None = None, buckets: pd.Series | None = None,
             tradable: pd.DataFrame | None = None,
             delisting_return: float = -0.30) -> pd.DataFrame:
    """Monthly backtest.

    Weights dated ``t`` earn returns of ``t+1``. Costs of the trades made at ``t``
    are charged against the ``t+1`` return. If a held asset has a missing return
    (it delisted), ``delisting_return`` is applied (Shumway 1997-style default of
    -30%), avoiding the classic bias of silently treating delistings as 0%.

    Returns a frame with columns gross, cost, net, turnover (one-way traded
    notional at the formation that produced the return).
    """
    w = weights.reindex(index=returns.index, columns=returns.columns).fillna(0.0)
    if tradable is not None:
        w = apply_tradability(w, tradable)
    held = w.shift(1)
    r = returns.copy()
    delisted = held.ne(0) & r.isna()
    r = r.mask(delisted, delisting_return).fillna(0.0)
    gross = (held * r).sum(axis=1)

    dw = w.diff()
    dw.iloc[0] = w.iloc[0]
    turnover = dw.abs().sum(axis=1)
    cost = trade_costs(w, cost_model, buckets) if cost_model is not None else turnover * 0.0
    out = pd.DataFrame({
        "gross": gross,
        "cost": cost.shift(1),
        "turnover": turnover.shift(1),
    })
    out["net"] = out["gross"] - out["cost"].fillna(0.0)
    started = held.abs().sum(axis=1) > 0
    return out[started]


def momentum_strategy(returns: pd.DataFrame, lookback: int = 12, skip: int = 1,
                      holding: int = 1, **sort_kwargs) -> pd.DataFrame:
    """Convenience: JT momentum weights (formation J=lookback, skip, holding K)."""
    from .signals import momentum
    sig = momentum(returns, lookback, skip)
    return overlap(sort_weights(sig, **sort_kwargs), holding)
