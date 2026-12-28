"""Stock-level momentum, ML vs momentum and crash management (US or India).

    python scripts/download_data.py --market india     # once
    python scripts/run_stocks.py --market india
    python scripts/run_stocks.py --market us
    python scripts/run_stocks.py --market synthetic    # engine dry run, no data
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from _common import FIGS, save_json, save_table
from alphadecay import backtest as bt
from alphadecay import costs as C
from alphadecay import crash as CR
from alphadecay import data as D
from alphadecay import evaluation as ev
from alphadecay import ml, plots, signals, synthetic

MIN_STOCKS = 100
LABEL = {"india": "India (NIFTY 500 stocks)", "us": "US (large caps)", "synthetic": "Synthetic"}
BENCH = {"india": {"NIFTY 50": "^NSEI", "NIFTY 500": "^CRSLDX"}, "us": {"S&P 500": "^GSPC"}}


def load(market):
    if market == "synthetic":
        r = synthetic.simulate_panel(n_assets=300, n_months=300, seed=7)
        daily = synthetic.simulate_daily_prices(r)
        vol = pd.DataFrame(1e6, index=daily.index, columns=daily.columns)
        return r, daily, vol, {}
    px = D.load_prices(market)
    close, volume = px["close"], px["volume"]
    bench_cols = [c for c in close.columns if str(c).startswith("^")]
    bench = {name: D.monthly_returns(close[[t]])[t] for name, t in BENCH[market].items() if t in close}
    close, volume = close.drop(columns=bench_cols), volume.drop(columns=bench_cols)
    r = D.monthly_returns(close)
    last_day = close.index.max()
    if (last_day + pd.offsets.BDay(1)).month == last_day.month:
        # current month not finished: the strategy trades monthly, so drop it
        r = r.iloc[:-1]
        bench = {k: v.loc[: r.index[-1]] for k, v in bench.items()}
    return r, close, volume, bench


def clean_returns(r):
    """Drop impossible prints (data errors, unadjusted splits)."""
    bad = (r > 3.0) | (r < -0.95)
    return r.mask(bad), int(bad.sum().sum())


def main(market, min_train, quick):
    t0 = time.time()
    out = {"india": "india", "us": "us_stocks", "synthetic": "synthetic"}[market]
    r, close, volume, bench = load(market)
    r, n_bad = clean_returns(r)
    # tiny or penny names: ignore months where the stock trades below a floor
    floor = {"india": 10.0, "us": 5.0, "synthetic": 0.0}[market]
    m_close = close.resample("ME").last().reindex(r.index)
    eligible = (m_close >= floor) & r.notna()
    n_sig = signals.momentum(r, 12, 1).where(eligible).notna().sum(axis=1)
    start = n_sig[n_sig >= MIN_STOCKS].index[0]
    r = r.loc[start - pd.offsets.MonthEnd(36):]
    eligible = eligible.reindex(r.index)
    print(f"[{market}] {r.shape[1]} stocks, signals from {start:%Y-%m}, {n_bad} bad prints removed")

    buckets = D.liquidity_buckets(close, volume).reindex(r.index)
    tradable = None
    model = {"india": C.india_equities(), "us": C.us_equities(), "synthetic": C.india_equities()}[market]
    if market in ("india", "synthetic"):
        tradable = ~D.circuit_locked(close).reindex(r.index).fillna(False)
    key = {"market": LABEL[market], "stocks": int(r.shape[1]), "signal_start": f"{start:%Y-%m}",
           "end": f"{r.index[-1]:%Y-%m}", "prices_through": f"{close.index.max():%Y-%m-%d}",
           "bad_prints_removed": n_bad, "cost_model": model.name,
           "round_trip_statutory_bps": (model.buy + model.sell) * 1e4}

    mom = signals.momentum(r, 12, 1).where(eligible)

    def run(sig, leg="long_short", holding=1, cm=model, trad=tradable):
        w = bt.overlap(bt.sort_weights(sig, n_groups=10, leg=leg, min_assets=MIN_STOCKS), holding)
        return bt.backtest(w, r, cm, buckets, trad)

    # 1. Plain momentum -----------------------------------------------------------
    base = run(mom)
    lo = run(mom, leg="long")
    ew_univ = r.where(eligible.shift(1)).mean(axis=1)
    lo_excess = (lo["net"] - ew_univ).dropna()
    k6 = run(mom, holding=6)
    variants = {"Momentum 12-1, long-short, gross": base["gross"],
                "Momentum 12-1, long-short, net": base["net"],
                "Momentum 12-1, JT K=6 overlapping, net": k6["net"],
                "Long-only top decile, net": lo["net"],
                "Long-only top decile minus EW universe, net": lo_excess,
                "EW universe": ew_univ.loc[base.index[0]:]}
    for name, b in bench.items():
        variants[name] = b.loc[base.index[0]:]
    t1 = ev.summary_table(variants)
    save_table(t1[["months", "ann_return_pct", "ann_vol_pct", "sharpe", "t_stat_nw", "max_drawdown_pct",
                   "skew", "worst_month_pct"]], f"{out}/momentum_summary")
    key["mom_gross_sharpe"] = ev.sharpe(base["gross"])
    key["mom_net_sharpe"] = ev.sharpe(base["net"])
    key["mom_net_ann_pct"] = base["net"].mean() * 1200
    key["mom_turnover"] = base["turnover"].mean()
    key["mom_breakeven_bps"] = C.break_even_cost(base["gross"], base["turnover"]) * 1e4
    key["mom_avg_cost_bps_month"] = base["cost"].mean() * 1e4
    key["longonly_excess_sharpe"] = ev.sharpe(lo_excess)
    key["longonly_excess_ann_pct"] = lo_excess.mean() * 1200
    key["longonly_breakeven_bps"] = C.break_even_cost(lo["gross"] - ew_univ.reindex(lo.index), lo["turnover"]) * 1e4

    # sub-periods
    mid = pd.Timestamp("2015-12-31")
    key["mom_net_sharpe_first_half"] = ev.sharpe(base["net"].loc[:mid])
    key["mom_net_sharpe_since_2016"] = ev.sharpe(base["net"].loc[mid:])

    # 2. Cost sensitivity -----------------------------------------------------------
    rows = []
    for mult in (0, 0.5, 1, 2, 3):
        cm = C.CostModel(model.name, model.buy * mult, model.sell * mult,
                         {k: v * mult for k, v in model.impact.items()}, model.default_impact * mult)
        b = run(mom, cm=cm)
        rows.append({"cost_multiplier": mult, "sharpe_long_short": ev.sharpe(b["net"]),
                     "ann_return_pct": b["net"].mean() * 1200})
    save_table(pd.DataFrame(rows).set_index("cost_multiplier"), f"{out}/cost_sensitivity")

    # 3. ML vs momentum (walk-forward, purged) ---------------------------------------
    X = signals.feature_panel(r.where(eligible))
    y = signals.forward_target(r.where(eligible))
    keep = eligible.stack(future_stack=True).reindex(X.index).fillna(False).values
    X, y = X[keep], y.reindex(X.index[keep])
    models = dict(ml.MODELS)
    if quick:
        models = {"ridge": (ml.ridge, {"alpha": [10.0]}), "gbm": (ml.gbm, {"max_depth": [3], "learning_rate": [0.05]})}
    preds, n_configs = {}, 1
    for name, (factory, grid) in models.items():
        print(f"[{market}] walk-forward {name} ...")
        res = ml.walk_forward(X, y, factory, grid, min_train=min_train, refit_every=12,
                              retune_every=5, verbose=True)
        preds[name] = res.predictions.unstack("asset").reindex(columns=r.columns)
        n_configs += res.n_configs
    oos = max(p.dropna(how="all").index[0] for p in preds.values())
    # cost-aware variant: average the last 3 months of ML ranks to cut turnover (one more trial)
    smooth = signals.cross_sectional_rank(preds["gbm"]).rolling(3, min_periods=3).mean()
    n_configs += 1
    sigs = {"Momentum 12-1": mom, "Ridge": preds["ridge"], "Gradient boosting": preds["gbm"],
            "Gradient boosting, 3m smoothed": smooth}
    strat = {k: run(s.loc[oos:].where(eligible)) for k, s in sigs.items()}
    nets = pd.DataFrame({k: v["net"] for k, v in strat.items()}).dropna()
    t3 = ev.summary_table({k: nets[k] for k in nets})
    t3["gross_sharpe"] = [ev.sharpe(strat[k]["gross"].loc[nets.index]) for k in nets]
    t3["turnover"] = [strat[k]["turnover"].mean() for k in nets]
    t3["breakeven_bps"] = [C.break_even_cost(strat[k]["gross"], strat[k]["turnover"]) * 1e4 for k in nets]
    t3["mean_IC"] = [ml.date_ic(signals.cross_sectional_rank(sigs[k].loc[oos:]).stack(future_stack=True)
                               .rename_axis(["date", "asset"]).dropna(), y).mean()
                     for k in nets]
    sr_var = ev.trial_sharpe_variance(nets)
    t3["DSR"] = [ev.deflated_sharpe_ratio(nets[k], n_configs, sr_var) for k in nets]
    save_table(t3[["months", "ann_return_pct", "sharpe", "gross_sharpe", "t_stat_nw", "max_drawdown_pct",
                   "turnover", "breakeven_bps", "mean_IC", "DSR"]], f"{out}/ml_vs_momentum")
    nets.to_csv(f"results/{out}/oos_net_returns.csv")
    key["oos_start"] = f"{nets.index[0]:%Y-%m}"
    key["ml_configs_tried"] = n_configs
    halves = {k: {"to_2015": ev.sharpe(nets[k].loc[:mid]), "since_2016": ev.sharpe(nets[k].loc[mid:])} for k in nets}
    save_table(pd.DataFrame(halves).T, f"{out}/ml_by_period")
    key["ml_halves"] = halves
    key["ml"] = {k: {"net_sharpe": t3.loc[k, "sharpe"], "gross_sharpe": t3.loc[k, "gross_sharpe"],
                     "ic": t3.loc[k, "mean_IC"], "turnover": t3.loc[k, "turnover"],
                     "breakeven_bps": t3.loc[k, "breakeven_bps"], "dsr": t3.loc[k, "DSR"],
                     "maxdd": t3.loc[k, "max_drawdown_pct"]} for k in nets}
    plots.cumulative({k: nets[k] for k in nets}, FIGS / f"{out}_ml_vs_momentum.png",
                     f"{LABEL[market]}: ML vs plain momentum, out of sample, after costs",
                     subtitle=f"Decile long-short, monthly. Walk-forward from {nets.index[0]:%Y-%m}, purged and embargoed CV.")

    # 4. Crash management on the stock-level long-short --------------------------------
    ls = base["net"]
    mkt = (bench.get("NIFTY 500", bench.get("S&P 500", ew_univ))).reindex(ls.index).fillna(ew_univ)
    feats = CR.state_features(ls, mkt, pd.Series(0.0, index=ls.index))
    w_vol = CR.vol_scaled_weights(feats, min_train=36)
    managed = {"Plain momentum": CR.managed_returns(ls, pd.Series(1.0, index=ls.index).where(w_vol.notna())),
               "Vol-scaled momentum": CR.managed_returns(ls, w_vol, rebalance_cost=model.buy)}
    idx = managed["Plain momentum"].index.intersection(managed["Vol-scaled momentum"].index)
    t4 = ev.summary_table({k: v.loc[idx] for k, v in managed.items()})
    save_table(t4[["months", "ann_return_pct", "sharpe", "max_drawdown_pct", "skew", "worst_month_pct"]],
               f"{out}/crash_managed")
    key["volscaled_sharpe"] = t4.loc["Vol-scaled momentum", "sharpe"]
    key["plain_sharpe_same_period"] = t4.loc["Plain momentum", "sharpe"]
    key["plain_maxdd"] = t4.loc["Plain momentum", "max_drawdown_pct"]
    key["volscaled_maxdd"] = t4.loc["Vol-scaled momentum", "max_drawdown_pct"]
    worst = ls.nsmallest(5)
    key["worst_months"] = {f"{d:%Y-%m}": v * 100 for d, v in worst.items()}
    if tradable is not None:
        key["circuit_locked_share_pct"] = float((~tradable).where(eligible).stack().mean() * 100)

    save_json(key, f"{out}/key_numbers")
    print(f"[{market}] done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", choices=["us", "india", "synthetic"], required=True)
    ap.add_argument("--min-train", type=int, default=60, help="months before the first ML prediction")
    ap.add_argument("--quick", action="store_true", help="no hyper-parameter search (fast)")
    a = ap.parse_args()
    main(a.market, a.min_train, a.quick)
