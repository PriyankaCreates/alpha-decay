"""Rebound-aware momentum: cut momentum when a post-bear-market rebound is
likely, using only information known at the time. Out of sample, net of costs,
in India, US large caps and the US momentum factor (1949-2017).

    python scripts/run_rebound.py      # needs `make data` for the stock-level parts
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
from _common import FIGS, save_json, save_table
from alphadecay import backtest as bt
from alphadecay import costs as C
from alphadecay import data as D
from alphadecay import evaluation as ev
from alphadecay import rebound as RB
from alphadecay import signals
from alphadecay.data import load_french
from alphadecay.plots import SERIES, TEXT, TEXT2, _save
from run_stocks import MIN_STOCKS, clean_returns, load

FLOOR = {"india": 10.0, "us": 5.0}
MARKET = {"india": "NIFTY 500", "us": "S&P 500"}
COST = {"india": C.india_equities, "us": C.us_equities}
MIN_TRAIN = 60                       # months of history before the first managed month
CRISIS = ("2008-07-31", "2009-12-31")


def legs_net(market):
    r, close, volume, bench = load(market)
    r, _ = clean_returns(r)
    m_close = close.resample("ME").last().reindex(r.index)
    eligible = (m_close >= FLOOR[market]) & r.notna()
    buckets = D.liquidity_buckets(close, volume).reindex(r.index)
    tradable = ~D.circuit_locked(close).reindex(r.index).fillna(False) if market == "india" else None
    mom = signals.momentum(r, 12, 1).where(eligible)
    model = COST[market]()
    res = {}
    for name, leg in (("W", "long"), ("S", "short")):
        w = bt.sort_weights(mom, n_groups=10, leg=leg, min_assets=MIN_STOCKS)
        res[name] = bt.backtest(w, r, model, buckets, tradable)
    W, S = res["W"]["net"], res["S"]["net"]          # S = return of being short the losers, net
    ew = r.where(eligible.shift(1)).mean(axis=1)
    mkt = bench.get(MARKET[market])
    mkt = mkt.reindex(W.index).fillna(ew.reindex(W.index)) if mkt is not None else ew.reindex(W.index)
    # one-way cost per unit traded, from the backtest itself
    unit_cost = (res["W"]["cost"].sum() + res["S"]["cost"].sum()) / (res["W"]["turnover"].sum() + res["S"]["turnover"].sum())
    short_cost = res["S"]["cost"].sum() / res["S"]["turnover"].sum()
    df = pd.DataFrame({"W": W, "S": S, "MKT": mkt}).dropna()
    df["WML"] = df["W"] + df["S"]
    return df, float(unit_cost), float(short_cost)


def strategies(df, unit_cost, short_cost, include_hedge=True):
    wml, mkt = df["WML"], df["MKT"]
    rules = {
        "Plain momentum": RB.plain(wml),
        "Volatility scaled": RB.vol_scaled(wml, min_hist=24),
        "Half exposure in bear markets": RB.bear_cut(wml, mkt, 0.5),
        "Bear market + high volatility cut": RB.bear_vol_cut(wml, mkt, min_hist=24),
        "Dynamic (walk-forward fit)": RB.dynamic(wml, mkt, min_train=MIN_TRAIN),
    }
    # each long-short unit trades two legs, so a unit change costs 2x the one-way rate
    out = {k: RB.managed(wml, x, 2 * unit_cost) for k, x in rules.items()}
    xs = dict(rules)
    if include_hedge:
        out["Hedge losers with index in bear markets"] = RB.loser_hedge(df["W"], df["S"], mkt, 2 * short_cost)
        xs["Hedge losers with index in bear markets"] = pd.Series(1.0, index=wml.index)
    return out, xs


def windows(out):
    """Window A: every rule that needs no model fitting, from the first month all
    of them are defined (includes 2008-09 where the data allows). Window B: adds
    the dynamic rule, from the first month it has MIN_TRAIN months to fit on."""
    fixed = {k: v for k, v in out.items() if not k.startswith("Dynamic")}
    a_idx = pd.concat(fixed, axis=1).dropna().index
    b_idx = pd.concat(out, axis=1).dropna().index
    return ({k: v.loc[a_idx] for k, v in fixed.items()}, {k: v.loc[b_idx] for k, v in out.items()})


def table(series, xs):
    T = pd.DataFrame(series)
    sr_var = ev.trial_sharpe_variance(T)
    rows = {}
    plain = T["Plain momentum"]
    for k in T:
        r = T[k]
        ex = r.loc[~r.index.to_series().between(*CRISIS)]
        a = ev.alpha_regression(r, plain.rename("plain").to_frame()) if k != "Plain momentum" else {}
        rows[k] = {
            "sharpe": ev.sharpe(r),
            "ann_return_pct": r.mean() * 1200,
            "ann_vol_pct": ev.ann_vol(r) * 100,
            "max_drawdown_pct": ev.max_drawdown(r) * 100,
            "worst_month_pct": r.min() * 100,
            "sharpe_ex_2008_09": ev.sharpe(ex),
            "maxdd_ex_2008_09_pct": ev.max_drawdown(ex) * 100,
            "worst_month_ex_2008_09_pct": ex.min() * 100,
            "sharpe_since_2010": ev.sharpe(r.loc["2010":]),
            "alpha_vs_plain_ann_pct": a.get("alpha_ann_pct", np.nan),
            "t_alpha_vs_plain": a.get("t_alpha", np.nan),
            "avg_exposure": xs[k].reindex(r.index).mean(),
            "DSR": ev.deflated_sharpe_ratio(r, T.shape[1], sr_var),
        }
    return pd.DataFrame(rows).T


def main():
    key, tables, frames = {}, {}, {}

    def add(label, out, xs):
        A, B = windows(out)
        for wname, W in (("A: fixed rules, longest window", A), ("B: all rules incl. dynamic", B)):
            idx = next(iter(W.values())).index
            t = table(W, xs)
            t.insert(0, "months", len(idx))
            t.insert(1, "window", f"{idx[0]:%Y-%m} to {idx[-1]:%Y-%m}")
            tables[(label, wname)] = t
        frames[label] = (A, B)
        key[label] = {"window_A": f"{next(iter(A.values())).index[0]:%Y-%m}",
                      "window_B": f"{next(iter(B.values())).index[0]:%Y-%m}"}

    for market, label in (("india", "India"), ("us", "US large caps")):
        df, uc, sc = legs_net(market)
        out, xs = strategies(df, uc, sc)
        add(label, out, xs)
        key[label].update({"unit_cost_bps": uc * 1e4, "short_leg_cost_bps": sc * 1e4,
                           "bear_months_window_A": int(RB._bear(df["MKT"]).reindex(
                               next(iter(frames[label][0].values())).index).sum())})
    french, _ = load_french("snapshot")
    f = pd.DataFrame({"WML": french["UMD"], "MKT": french["Mkt-RF"] + french["RF"]})
    out, xs = strategies(f, 0.0010, 0.0010, include_hedge=False)
    add("US factor 1949-2017", out, xs)

    allt = pd.concat(tables, names=["market", "window", "strategy"])
    save_table(allt, "rebound/strategies")
    key["results"] = {f"{m} | {w}": t.drop(columns="window").round(4).to_dict(orient="index")
                      for (m, w), t in tables.items()}
    for m, (A, B) in frames.items():
        pd.DataFrame(B if m == "US factor 1949-2017" else A).to_csv(
            f"results/rebound/{m.split()[0].lower()}_{'factor' if 'factor' in m else 'stocks'}_returns.csv")
    figure({m: A for m, (A, B) in frames.items()})
    save_json(key, "rebound/key_numbers")
    cols = ["months", "window", "sharpe", "max_drawdown_pct", "worst_month_pct", "sharpe_ex_2008_09",
            "maxdd_ex_2008_09_pct", "sharpe_since_2010", "alpha_vs_plain_ann_pct", "t_alpha_vs_plain", "avg_exposure", "DSR"]
    with pd.option_context("display.width", 260, "display.max_columns", 30):
        print(allt[cols].round(2).to_string())
        print({k: v for k, v in key.items() if k != "results"})


def figure(frames):
    show = ["Plain momentum", "Volatility scaled", "Bear market + high volatility cut",
            "Hedge losers with index in bear markets"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=False)
    for ax, m in zip(axes, ["India", "US large caps"]):
        T = pd.DataFrame(frames[m])
        for i, k in enumerate(show):
            w = (1 + T[k]).cumprod()
            ax.plot(w.index, w.values, color=SERIES[i], lw=1.7, label=f"{k}: Sharpe {ev.sharpe(T[k]):.2f}")
        ax.set_yscale("log")
        ticks = [0.25, 0.5, 1, 2, 4, 8, 16]
        ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
        ax.yaxis.set_minor_formatter(plt.NullFormatter())
        ax.axhline(1, color=TEXT2, lw=0.8)
        ax.set_title(f"{m}, out of sample {T.index[0]:%Y-%m} to {T.index[-1]:%Y-%m}", loc="left", color=TEXT)
        ax.legend(loc="upper left", fontsize=8.5)
    axes[0].set_ylabel("Growth of 1 (log scale), after costs")
    fig.suptitle("Cutting momentum in volatile bear markets avoids the rebound crash",
                 x=0.06, ha="left", fontsize=13, fontweight="bold", color=TEXT)
    fig.text(0.06, 0.905, "Decile long-short, net of trading costs and of the cost of changing exposure. "
             "Every rule uses only data known at the time.", fontsize=9, color=TEXT2)
    fig.subplots_adjust(top=0.8, wspace=0.15)
    _save(fig, FIGS / "rebound_strategies.png")


if __name__ == "__main__":
    main()
