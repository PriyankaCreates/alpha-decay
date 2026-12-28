"""US experiments on Ken French data (real data, 1949-2017 snapshot or live).

    python scripts/run_us.py [--source auto|live|snapshot]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from _common import FIGS, save_json, save_table
from alphadecay import backtest as bt
from alphadecay import costs as C
from alphadecay import crash as CR
from alphadecay import evaluation as ev
from alphadecay import ml, plots, signals
from alphadecay.data import INDUSTRIES_12, load_french

PUB = pd.Timestamp("1993-03-31")  # Jegadeesh & Titman, Journal of Finance, March 1993
JT_SAMPLE = ("1965-01-31", "1989-12-31")


def periods(index):
    return {
        "Full sample": (index[0], index[-1]),
        "JT sample 1965-89": JT_SAMPLE,
        "Pre-publication (to 1993-03)": (index[0], PUB),
        "Post-publication (1993-04 on)": (PUB + pd.offsets.MonthEnd(1), index[-1]),
        "Since 2000": ("2000-01-31", index[-1]),
    }


def sub(r, a, b):
    return r.loc[pd.Timestamp(a): pd.Timestamp(b)]


def main(source):
    df, used = load_french(source)
    print(f"[us] French data: {used}, {df.index[0]:%Y-%m} to {df.index[-1]:%Y-%m}")
    umd, mkt, rf = df["UMD"], df["Mkt-RF"], df["RF"]
    ff3 = df[["Mkt-RF", "SMB", "HML"]]
    key = {"data_source": used, "start": f"{df.index[0]:%Y-%m}", "end": f"{df.index[-1]:%Y-%m}"}

    # 1. UMD by period, with FF3 alpha ---------------------------------------
    rows = {}
    for name, (a, b) in periods(df.index).items():
        r = sub(umd, a, b)
        s = ev.summary(r)
        al = ev.alpha_regression(r, sub(ff3, a, b))
        s.update({"ff3_alpha_ann_pct": al["alpha_ann_pct"], "t_alpha": al["t_alpha"]})
        rows[name] = s
    t1 = pd.DataFrame(rows).T[["months", "mean_pct_month", "ann_vol_pct", "sharpe", "t_stat_nw",
                               "ff3_alpha_ann_pct", "t_alpha", "max_drawdown_pct", "skew", "worst_month_pct"]]
    save_table(t1, "us/umd_by_period")
    key["umd_full_mean_pct"] = t1.loc["Full sample", "mean_pct_month"]
    key["umd_pre_mean_pct"] = t1.loc["Pre-publication (to 1993-03)", "mean_pct_month"]
    key["umd_post_mean_pct"] = t1.loc["Post-publication (1993-04 on)", "mean_pct_month"]
    key["umd_pre_sharpe"] = t1.loc["Pre-publication (to 1993-03)", "sharpe"]
    key["umd_post_sharpe"] = t1.loc["Post-publication (1993-04 on)", "sharpe"]
    key["umd_post_t"] = t1.loc["Post-publication (1993-04 on)", "t_stat_nw"]

    plots.cumulative({"UMD (momentum factor)": umd, "Market (excess)": mkt},
                     FIGS / "us_umd_cumulative.png",
                     "US momentum vs the market, 1949 onward",
                     subtitle="Ken French data. Shaded: Jegadeesh-Titman sample. Dotted: publication.",
                     shade=(pd.Timestamp(JT_SAMPLE[0]), pd.Timestamp(JT_SAMPLE[1]), "JT 1965-89"),
                     events=[(PUB, "JT 1993 published"), (pd.Timestamp("2009-03-31"), "2009 crash")])

    # 2. Rebuild UMD from size x momentum portfolios ----------------------------
    if {"S1M5", "S5M5", "S1M1", "S5M1"}.issubset(df.columns):
        rebuilt = df[["S1M5", "S3M5", "S5M5"]].mean(axis=1) - df[["S1M1", "S3M1", "S5M1"]].mean(axis=1)
        t2 = pd.DataFrame({"Official UMD": ev.summary(umd), "Rebuilt (size x momentum corners)": ev.summary(rebuilt)}).T
        t2["corr_with_UMD"] = [1.0, rebuilt.corr(umd)]
        save_table(t2[["mean_pct_month", "ann_vol_pct", "sharpe", "max_drawdown_pct", "corr_with_UMD"]], "us/umd_rebuilt")
        key["rebuilt_corr"] = rebuilt.corr(umd)

    # 3. Industry momentum rebuilt from scratch ----------------------------------
    ind = df[INDUSTRIES_12]
    cost10 = C.flat(10)
    grid_rows, trials, net_trials = [], {}, {}
    for J in (3, 6, 9, 12):
        for K in (1, 3, 6, 12):
            w = bt.momentum_strategy(ind, lookback=J, skip=1, holding=K, top_n=3, min_assets=12)
            res = bt.backtest(w, ind, cost10)
            trials[f"J{J}K{K}"] = res["gross"]
            net_trials[f"J{J}K{K}"] = res["net"]
            grid_rows.append({"J": J, "K": K, "sharpe_gross": ev.sharpe(res["gross"]),
                              "sharpe_net10": ev.sharpe(res["net"]),
                              "mean_gross_pct": res["gross"].mean() * 100,
                              "turnover": res["turnover"].mean(),
                              "breakeven_bps": C.break_even_cost(res["gross"], res["turnover"]) * 1e4})
    grid = pd.DataFrame(grid_rows)
    save_table(grid.set_index(["J", "K"]), "us/industry_grid")
    plots.heatmap(grid.pivot(index="J", columns="K", values="sharpe_net10"),
                  FIGS / "us_industry_grid.png",
                  "Industry momentum Sharpe ratio after 10 bp costs",
                  xlabel="Holding period K (months)", ylabel="Formation J (months, skip 1)",
                  cbar_label="Annualised Sharpe")
    base = bt.backtest(bt.momentum_strategy(ind, 12, 1, 1, top_n=3, min_assets=12), ind, cost10)
    t3 = pd.DataFrame({n: ev.summary(sub(base["net"], a, b)) for n, (a, b) in periods(df.index).items()}).T
    save_table(t3[["months", "mean_pct_month", "sharpe", "t_stat_nw", "max_drawdown_pct"]], "us/industry_12_1_by_period")
    key["industry_12_1_turnover"] = base["turnover"].mean()
    key["industry_12_1_breakeven_bps"] = C.break_even_cost(base["gross"], base["turnover"]) * 1e4

    # 4. Overfitting diagnostics on the 16-variant grid ---------------------------
    T = pd.DataFrame(net_trials).dropna()
    pbo = ev.pbo_cscv(T, n_splits=16)
    best = T.mean().div(T.std()).idxmax()
    sr_var = ev.trial_sharpe_variance(T)
    dsr = ev.deflated_sharpe_ratio(T[best], n_trials=T.shape[1], sr_variance=sr_var)
    psr = ev.probabilistic_sharpe_ratio(T[best])
    key.update({"industry_pbo": pbo["pbo"], "industry_best_variant": best,
                "industry_best_sharpe": ev.sharpe(T[best]), "industry_best_psr": psr,
                "industry_best_dsr": dsr, "umd_psr": ev.probabilistic_sharpe_ratio(umd)})
    save_json({"pbo": pbo, "best_variant": best, "best_sharpe_ann": ev.sharpe(T[best]),
               "psr": psr, "dsr": dsr, "n_trials": T.shape[1]}, "us/industry_overfitting")

    # 5. Costs on UMD: sensitivity to assumed turnover ---------------------------
    rows = []
    for to in (0.5, 1.0, 1.5, 2.0):
        for bps in (5, 10, 25, 50):
            net = umd - to * bps * 1e-4
            rows.append({"one_way_turnover_per_month": to, "cost_bps": bps,
                         "net_mean_pct": net.mean() * 100, "net_sharpe": ev.sharpe(net)})
    tc = pd.DataFrame(rows)
    save_table(tc.pivot(index="one_way_turnover_per_month", columns="cost_bps", values="net_sharpe"),
               "us/umd_cost_sensitivity")
    plots.lines(tc.pivot(index="cost_bps", columns="one_way_turnover_per_month", values="net_sharpe")
                .rename(columns=lambda c: f"turnover {c:g}x/month"),
                FIGS / "us_umd_costs.png", "UMD Sharpe after costs, by assumed turnover",
                "One-way cost (bp)", "Annualised Sharpe")

    # 6. ML vs momentum on the industry cross-section -----------------------------
    X = signals.feature_panel(ind)
    y = signals.forward_target(ind)
    preds = {}
    n_configs = 1  # plain momentum
    for name, (factory, grid_p) in ml.MODELS.items():
        res = ml.walk_forward(X, y, factory, grid_p, min_train=120, refit_every=12, retune_every=5)
        preds[name] = res.predictions.unstack("asset")
        n_configs += res.n_configs
    start = min(p.dropna(how="all").index[0] for p in preds.values())
    sigs = {"Momentum 12-1": signals.momentum(ind, 12, 1).loc[start:], **{
        {"ridge": "Ridge (linear ML)", "gbm": "Gradient boosting"}[k]: v for k, v in preds.items()}}
    strat = {}
    for name, s in sigs.items():
        res = bt.backtest(bt.sort_weights(s, top_n=3, min_assets=12), ind.loc[start:], cost10)
        strat[name] = res
    ic = {name: ml.date_ic(signals.cross_sectional_rank(s).stack(future_stack=True)
                           .rename_axis(["date", "asset"]).dropna(), y).mean()
          for name, s in sigs.items()}
    t6 = ev.summary_table({k: v["net"] for k, v in strat.items()})
    t6["mean_IC"] = pd.Series(ic)
    t6["turnover"] = pd.Series({k: v["turnover"].mean() for k, v in strat.items()})
    sr_var6 = ev.trial_sharpe_variance(pd.DataFrame({k: v["net"] for k, v in strat.items()}).dropna())
    t6["DSR"] = [ev.deflated_sharpe_ratio(v["net"], n_configs, sr_var6) for v in strat.values()]
    save_table(t6[["months", "ann_return_pct", "sharpe", "t_stat_nw", "max_drawdown_pct", "mean_IC", "turnover", "DSR"]],
               "us/industry_ml_vs_momentum")
    plots.cumulative({k: v["net"] for k, v in strat.items()}, FIGS / "us_industry_ml.png",
                     "Industries: ML vs plain momentum, out of sample, after 10 bp costs",
                     subtitle=f"Walk-forward from {start:%Y}; purged, embargoed CV; long top 3, short bottom 3 of 12")
    key["industry_ml"] = {k: {"sharpe": ev.sharpe(v["net"]), "ic": ic[k]} for k, v in strat.items()}
    key["industry_ml_configs"] = n_configs

    # 7. Momentum crashes ----------------------------------------------------------
    feats = CR.state_features(umd, mkt, rf)
    nxt = umd.shift(-1)
    bear = feats["bear24"] == 1
    up = mkt.shift(-1) > 0
    t7a = pd.DataFrame({
        "Bull state": ev.summary(nxt[~bear]),
        "Bear state (market down over 24m)": ev.summary(nxt[bear]),
        "Bear state and market rises next month": ev.summary(nxt[bear & up]),
    }).T[["months", "mean_pct_month", "ann_vol_pct", "skew", "worst_month_pct"]]
    save_table(t7a, "us/crash_states")
    key["bear_up_mean_pct"] = t7a.iloc[2]["mean_pct_month"]
    key["bull_mean_pct"] = t7a.iloc[0]["mean_pct_month"]

    p_logit, crash_flag = CR.crash_probabilities(feats, umd, "logit")
    p_gbm, _ = CR.crash_probabilities(feats, umd, "gbm")
    base_rate = 0.10
    weights = {
        "Plain UMD": pd.Series(1.0, index=umd.index).where(p_logit.notna()),
        "Vol-scaled (Barroso-Santa-Clara)": CR.vol_scaled_weights(feats),
        "Dynamic (Daniel-Moskowitz)": CR.dm_dynamic_weights(feats, umd),
        "Crash model: logistic": CR.prob_to_exposure(p_logit, base_rate),
        "Crash model: gradient boosting": CR.prob_to_exposure(p_gbm, base_rate),
    }
    first = p_logit.dropna().index[0]
    managed = {k: CR.managed_returns(umd, w.loc[first:], rebalance_cost=10e-4) for k, w in weights.items()}
    common = pd.concat(managed, axis=1).dropna().index
    managed = {k: v.loc[common] for k, v in managed.items()}
    t7 = ev.summary_table(managed)
    sr_var7 = ev.trial_sharpe_variance(pd.DataFrame(managed))
    t7["DSR_vs_5_trials"] = [ev.deflated_sharpe_ratio(v, len(managed), sr_var7) for v in managed.values()]
    t7["post_pub_sharpe"] = [ev.sharpe(v.loc[PUB:]) for v in managed.values()]
    t7["avg_exposure"] = [weights[k].loc[common].mean() for k in managed]
    # spanning test: does the managed strategy earn alpha over holding plain UMD?
    plain = managed["Plain UMD"].rename("UMD").to_frame()
    span = {k: ev.alpha_regression(v, plain) for k, v in managed.items()}
    t7["alpha_vs_UMD_ann_pct"] = [span[k]["alpha_ann_pct"] for k in managed]
    t7["t_alpha_vs_UMD"] = [span[k]["t_alpha"] for k in managed]
    t7.loc["Plain UMD", ["alpha_vs_UMD_ann_pct", "t_alpha_vs_UMD"]] = np.nan
    save_table(t7[["months", "ann_return_pct", "ann_vol_pct", "sharpe", "max_drawdown_pct", "skew",
                   "worst_month_pct", "post_pub_sharpe", "avg_exposure", "alpha_vs_UMD_ann_pct",
                   "t_alpha_vs_UMD", "DSR_vs_5_trials"]], "us/crash_managed")
    key["crash_auc_logit"] = CR.auc(p_logit, crash_flag)
    key["crash_auc_gbm"] = CR.auc(p_gbm, crash_flag)
    key["crash_managed"] = {k: {"sharpe": ev.sharpe(v), "maxdd": ev.max_drawdown(v) * 100,
                                "worst": v.min() * 100, "post_pub_sharpe": ev.sharpe(v.loc[PUB:]),
                                "alpha_vs_umd_ann_pct": span[k]["alpha_ann_pct"], "t_alpha": span[k]["t_alpha"]}
                            for k, v in managed.items()}
    key["crash_oos_start"] = f"{common[0]:%Y-%m}"
    # display: scale each to plain UMD's vol so the curves are comparable (ex post, display only)
    vol0 = managed["Plain UMD"].std()
    plots.cumulative({k: v * vol0 / v.std() for k, v in managed.items() if "gradient" not in k},
                     FIGS / "us_crash_managed.png", "Managing momentum crash risk, out of sample",
                     subtitle="Each series rescaled to the same volatility for display; 10 bp cost on exposure changes",
                     events=[(pd.Timestamp("2009-03-31"), "2009")])
    w09 = slice("2008-06-30", "2010-06-30")
    plots.drawdowns({k: v.loc[w09] for k, v in managed.items() if "gradient" not in k},
                    FIGS / "us_crash_2009.png", "The 2009 momentum crash: drawdowns by exposure rule")

    save_json(key, "us/key_numbers")
    print("[us] done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="auto", choices=["auto", "live", "snapshot"])
    main(ap.parse_args().source)
