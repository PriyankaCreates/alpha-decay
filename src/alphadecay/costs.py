"""Transaction-cost models.

Costs are charged on traded notional: for each asset the change in portfolio
weight at a rebalance, split into buys and sells so that asymmetric charges
(India's stamp duty is buy-side only) are handled exactly.

All rates are *one-way* fractions of traded value (1 bp = 0.0001).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

BP = 1e-4


@dataclass
class CostModel:
    name: str
    buy: float = 0.0          # statutory/explicit cost per unit bought
    sell: float = 0.0         # statutory/explicit cost per unit sold
    impact: dict = field(default_factory=dict)  # liquidity bucket -> spread+impact (one-way)
    default_impact: float = 10 * BP

    def per_asset(self, assets, buckets: pd.Series | None = None) -> tuple[pd.Series, pd.Series]:
        """Return (buy_cost, sell_cost) per asset, adding the impact of its bucket."""
        assets = pd.Index(assets)
        if buckets is None:
            imp = pd.Series(self.default_impact, index=assets)
        else:
            imp = buckets.reindex(assets).map(self.impact).fillna(self.default_impact).astype(float)
        return self.buy + imp, self.sell + imp


def flat(bps: float) -> CostModel:
    """A flat one-way cost in basis points (for sensitivity grids)."""
    return CostModel(name=f"flat_{bps:g}bp", default_impact=bps * BP)


def us_equities() -> CostModel:
    """US large/mid-cap defaults. Commissions are ~0 at most brokers today; cost is
    half-spread plus market impact, tiered by liquidity. SEC/FINRA fees are tiny
    and sell-side only. Assumptions, not measurements: change them for your setup."""
    return CostModel(
        name="us_equities",
        buy=0.0,
        sell=0.3 * BP,  # SEC section 31 fee + FINRA TAF, rounded
        impact={"large": 5 * BP, "mid": 15 * BP, "small": 40 * BP},
        default_impact=15 * BP,
    )


def india_equities(brokerage: float = 0.0) -> CostModel:
    """Indian cash-market delivery trades (NSE), statutory charges as of late 2024:

    * STT (securities transaction tax): 0.1% on buy *and* sell for delivery
    * Stamp duty: 0.015% buy-side only
    * NSE transaction charge: ~0.00297% both sides
    * SEBI turnover fee: Rs 10 per crore = 0.0001% both sides
    * GST: 18% on (brokerage + exchange charge + SEBI fee)
    * Brokerage: 0 for delivery at most discount brokers (parameter)

    Plus half-spread/impact by liquidity bucket, much higher than the US for
    small caps. Statutory rates change; check the current schedule before use.
    """
    stt = 0.001
    stamp = 0.00015
    exch = 0.0000297
    sebi = 0.000001
    gst = 0.18 * (brokerage + exch + sebi)
    both = brokerage + exch + sebi + gst
    return CostModel(
        name="india_equities",
        buy=stt + stamp + both,
        sell=stt + both,
        impact={"large": 10 * BP, "mid": 30 * BP, "small": 75 * BP},
        default_impact=30 * BP,
    )


def trade_costs(weights: pd.DataFrame, model: CostModel,
                buckets: pd.Series | pd.DataFrame | None = None) -> pd.Series:
    """Per-period cost (as a return drag) of moving from last period's weights to
    this period's. ``weights`` rows are dated at formation."""
    w = weights.fillna(0.0)
    dw = w.diff()
    dw.iloc[0] = w.iloc[0]
    if isinstance(buckets, pd.DataFrame):
        # time-varying liquidity buckets (date x asset)
        b = buckets.reindex_like(w)
        imp = b.apply(lambda col: col.map(model.impact)).astype(float).fillna(model.default_impact)
        buy_c, sell_c = model.buy + imp, model.sell + imp
    else:
        buy_c, sell_c = model.per_asset(w.columns, buckets)
    buys = dw.clip(lower=0) * buy_c
    sells = (-dw).clip(lower=0) * sell_c
    return (buys + sells).sum(axis=1)


def break_even_cost(gross_returns: pd.Series, turnover: pd.Series) -> float:
    """One-way cost (fraction of traded value) at which the mean net return is
    zero: mean(gross) / mean(one-way turnover)."""
    to = turnover.reindex(gross_returns.index).mean()
    if not np.isfinite(to) or to <= 0:
        return np.inf
    return gross_returns.mean() / to
