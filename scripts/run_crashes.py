"""Momentum crashes, India vs US: depth, length, recovery and triggers.

    python scripts/run_crashes.py          # needs `make data` (stock-level) ; French data bundled
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from _common import FIGS, save_json, save_table
from alphadecay import backtest as bt
from alphadecay import episodes as E
from alphadecay import evaluation as ev
from alphadecay import signals
from alphadecay.plots import SERIES, TEXT, TEXT2, _save
import matplotlib.pyplot as plt
from alphadecay.data import load_french
from run_stocks import MIN_STOCKS, clean_returns, load

FLOOR = {"india": 10.0, "us": 5.0}
MARKET = {"india": "NIFTY 500", "us": "S&P 500"}


def legs(market):
    """Gross decile winners, losers and winners-minus-losers, plus the market."""
    r, close, volume, bench = load(market)
    r, _ = clean_returns(r)
    m_close = close.resample("ME").last().reindex(r.index)
    eligible = (m_close >= FLOOR[market]) & r.notna()
    mom = signals.momentum(r, 12, 1).where(eligible)
    out = {}
    for name, leg in (("W", "long"), ("L", "short")):
        w = bt.sort_weights(mom, n_groups=10, leg=leg, min_assets=MIN_STOCKS)
        out[name] = bt.backtest(w, r)["gross"] * (1 if leg == "long" else -1)
    df = pd.DataFrame(out)
    df["WML"] = df["W"] - df["L"]
    ew = r.where(eligible.shift(1)).mean(axis=1)
    mkt = bench.get(MARKET[market])
    # index history starts later than the stocks: splice the equal-weight universe before it
    df["MKT"] = mkt.reindex(df.index).fillna(ew.reindex(df.index)) if mkt is not None else ew
    df["MKT_source"] = np.where(mkt.reindex(df.index).notna(), MARKET[market], "EW universe") if mkt is not None else "EW universe"
    return df.dropna(subset=["WML"])


def main():
    data = {"India": legs("india"), "US": legs("us")}
    french, _ = load_french("snapshot")
    us_long = pd.DataFrame({"WML": french["UMD"], "MKT": french["Mkt-RF"] + french["RF"]})
    common_start = max(d.index[0] for d in data.values())
    key = {"common_start": f"{common_start:%Y-%m}", "end": f"{data['India'].index[-1]:%Y-%m}"}
    for k, d in data.items():
        key[f"{k}_market_from_index_pct"] = float((d["MKT_source"] != "EW universe").mean() * 100)

    # 1. Episodes ---------------------------------------------------------------
    ep_rows = []
    for k, d in {**data, "US 1949-2017 (UMD)": us_long}.items():
        ep = E.drawdown_episodes(d["WML"].loc[common_start:] if k in data else d["WML"], 0.20)
        ep.insert(0, "market", k)
        ep_rows.append(ep)
    episodes = pd.concat(ep_rows, ignore_index=True)
    for c in ("peak", "trough", "recovery"):
        episodes[c] = pd.to_datetime(episodes[c]).dt.strftime("%Y-%m")
    save_table(episodes.set_index("market"), "crashes/episodes", floatfmt=".1f")

    # 2. States and optionality ---------------------------------------------------
    states, opt = {}, {}
    for k, d in {**{kk: v.loc[common_start:] for kk, v in data.items()}, "US 1949-2017 (UMD)": us_long}.items():
        st = E.state_table(d["WML"], d["MKT"])
        st.insert(0, "market", k)
        states[k] = st
        opt[k] = E.optionality_regression(d["WML"], d["MKT"])
    save_table(pd.concat(states.values()).reset_index().rename(columns={"index": "state"}).set_index(["market", "state"]),
               "crashes/states")
    o = pd.DataFrame(opt).T[["months", "bear_months", "a0", "aB", "t_aB", "b0", "bB", "bBU", "t_bBU",
                             "beta_bull", "beta_bear_down", "beta_bear_up"]]
    save_table(o, "crashes/optionality")

    # 2b. Robustness: lookback window, dropping each bear spell, common window for UMD
    rob = []
    for k, d in {kk: v.loc[common_start:] for kk, v in data.items()}.items():
        for lb in (12, 24, 36):
            o2 = E.optionality_regression(d["WML"], d["MKT"], lookback=lb)
            rob.append({"market": k, "test": f"bear = market down over past {lb}m", "bBU": o2["bBU"],
                        "t_bBU": o2["t_bBU"], "bear_months": o2["bear_months"]})
        lo = E.leave_one_spell_out(d["WML"], d["MKT"])
        for _, row in lo.iterrows():
            rob.append({"market": k, "test": f"drop bear spell {row['dropped_spell']}", "bBU": row["bBU"],
                        "t_bBU": row["t_bBU"], "bear_months": np.nan})
        key[f"{k}_bear_spells"] = [f"{a:%Y-%m} to {b:%Y-%m}" for a, b in E.bear_spells(d["MKT"])]
    o3 = E.optionality_regression(us_long["WML"], us_long["MKT"].loc["1990":])
    rob.append({"market": "US 1949-2017 (UMD)", "test": "1990-2017 only", "bBU": o3["bBU"], "t_bBU": o3["t_bBU"],
                "bear_months": o3["bear_months"]})
    rob = pd.DataFrame(rob).set_index(["market", "test"])
    save_table(rob, "crashes/robustness")
    key["robustness"] = rob.reset_index().to_dict(orient="records")

    # 3. Legs ----------------------------------------------------------------------
    la = {k: E.leg_attribution(d["W"], d["L"], d["WML"]) for k, d in data.items()}
    save_table(pd.DataFrame(la).T, "crashes/legs")

    key["optionality"] = {k: {kk: v[kk] for kk in ("bBU", "t_bBU", "beta_bull", "beta_bear_up", "beta_bear_down", "bear_months")}
                          for k, v in opt.items()}
    key["legs"] = la
    key["states"] = {k: v.drop(columns="market").to_dict(orient="index") for k, v in states.items()}
    figures(data, us_long, states, common_start)
    save_json(key, "crashes/key_numbers")
    for k, d in data.items():
        d.to_csv(f"results/crashes/{k.lower()}_legs.csv")
    print(episodes.to_string())
    print(pd.concat(states.values()).to_string())
    print(o.round(3).to_string())
    print(pd.DataFrame(la).T.round(2).to_string())
    print(rob.round(3).to_string())
    print({k: v for k, v in key.items() if k.endswith("spells")})


def figures(data, us_long, states, common_start):
    names = ["India", "US", "US 1949-2017 (UMD)"]
    labels = {"India": f"India, {common_start:%Y}-{data['India'].index[-1]:%Y}",
              "US": f"US large caps, {common_start:%Y}-{data['US'].index[-1]:%Y}",
              "US 1949-2017 (UMD)": "US factor, 1949-2017"}
    rows = list(states["India"].index)
    short = ["Normal times", "After a bear market,\nmarket keeps falling", "After a bear market,\nmarket rebounds"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.05, 1]})
    ax = axes[0]
    x = np.arange(len(rows))
    wdt = 0.8 / len(names)
    for j, n in enumerate(names):
        vals = states[n].loc[rows, "mean_pct"].values
        xs = x - 0.4 + wdt * (j + 0.5)
        ax.bar(xs, vals, width=wdt * 0.92, color=SERIES[j], label=labels[n])
        for xi, v in zip(xs, vals):
            ax.annotate(f"{v:.1f}", (xi, v), xytext=(0, 3 if v >= 0 else -11), textcoords="offset points",
                        ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(x, short)
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.set_ylabel("Momentum return, % per month (mean)")
    ax.set_title("Momentum by market state", loc="left", color=TEXT)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", fontsize=8.5)

    ax = axes[1]
    for j, n in enumerate(["India", "US"]):
        d = data[n].loc[common_start:]
        st = E.market_states(d["MKT"])
        bear = st["bear"] == 1
        xm, ym = d.loc[bear, "MKT"] * 100, d.loc[bear, "WML"] * 100
        ax.scatter(xm, ym, s=22, color=SERIES[j], alpha=0.75, edgecolor="white", linewidth=0.6,
                   label=f"{labels[n]} (bear-market months)")
        for side in (xm < 0, xm >= 0):
            if side.sum() >= 3:
                b = np.polyfit(xm[side], ym[side], 1)
                xx = np.linspace(xm[side].min(), xm[side].max(), 10)
                ax.plot(xx, np.polyval(b, xx), color=SERIES[j], lw=1.8)
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.axvline(0, color=TEXT2, lw=0.8)
    ax.set_xlabel("Market return that month (%)")
    ax.set_ylabel("Momentum return that month (%)")
    ax.set_title("After bear markets, rebounds crush momentum", loc="left", color=TEXT)
    ax.legend(loc="upper right", fontsize=8.5)
    ax.annotate("May 2009", (34.5, -59.5), xytext=(-8, 6), textcoords="offset points", ha="right",
                fontsize=8, color=TEXT2)
    fig.suptitle("Momentum crashes are a rebound problem, and it is sharper in India than in the US",
                 x=0.06, ha="left", fontsize=13, fontweight="bold", color=TEXT)
    fig.text(0.06, 0.905, "Gross decile long-short. Bear market = market down over the past 24 months. "
             "Lines: separate fits for falling and rising markets.", fontsize=9, color=TEXT2)
    fig.subplots_adjust(top=0.8, wspace=0.22)
    _save(fig, FIGS / "crashes_india_vs_us.png")

    fig, ax = plt.subplots(figsize=(9, 3.8))
    for j, n in enumerate(["India", "US"]):
        w = (1 + data[n]["WML"].loc[common_start:]).cumprod()
        ax.plot(w.index, (w / w.cummax() - 1) * 100, color=SERIES[j], lw=1.4, label=labels[n])
    ax.set_ylabel("Drawdown from peak (%)")
    ax.set_title("How long momentum stays underwater after a crash", loc="left", color=TEXT)
    ax.legend(loc="center right", fontsize=8.5)
    _save(fig, FIGS / "crashes_drawdowns.png")


if __name__ == "__main__":
    main()
