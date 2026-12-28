"""Momentum crashes: can we see them coming, and does managing exposure help
*out of sample*?

Momentum's worst months cluster after bear markets, when volatile markets
rebound and last year's losers (high-beta, beaten-down stocks) rally hardest
(Daniel & Moskowitz 2016; Barroso & Santa-Clara 2015). We build ex-ante state
variables, predict next month's crash risk with expanding-window models, and
compare exposure rules that use only information available at the time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def state_features(umd: pd.Series, mkt_excess: pd.Series, rf: pd.Series) -> pd.DataFrame:
    """Ex-ante state variables dated ``t`` (known at the end of month t)."""
    mkt = mkt_excess + rf
    cum24 = np.expm1(np.log1p(mkt).rolling(24).sum())
    wealth = (1 + umd).cumprod()
    f = pd.DataFrame({
        "bear24": (cum24 < 0).astype(float),
        "mkt_ret24": cum24,
        "mkt_ret1": mkt_excess,
        "mkt_vol12": mkt_excess.rolling(12).std(),
        "umd_vol6": umd.rolling(6).std(),
        "umd_vol12": umd.rolling(12).std(),
        "umd_ret12": np.expm1(np.log1p(umd).rolling(12).sum()),
        "umd_drawdown": wealth / wealth.cummax() - 1,
    })
    f["bear_x_mktvar"] = f["bear24"] * f["mkt_vol12"] ** 2
    return f


def _expanding_predict(features, target, fit_predict, min_train, refit_every):
    """Generic expanding-window loop. ``target`` dated t is the outcome of t+1
    (already shifted). Train on rows whose outcome is known before the forecast
    date (purge of one month)."""
    idx = features.dropna().index.intersection(target.dropna().index)
    allidx = features.dropna().index
    out = pd.Series(np.nan, index=features.index)
    for start in range(min_train, len(allidx), refit_every):
        f_dates = allidx[start: start + refit_every]
        train = idx[idx < f_dates[0] - pd.offsets.MonthEnd(1)]  # outcome month < forecast date
        if len(train) < min_train // 2:
            continue
        out.loc[f_dates] = fit_predict(features.loc[train], target.loc[train], features.loc[f_dates])
    return out


def crash_probabilities(features: pd.DataFrame, umd: pd.Series, model: str = "logit",
                        quantile: float = 0.10, min_train: int = 120,
                        refit_every: int = 12) -> tuple[pd.Series, pd.Series]:
    """P(next month is a crash) where a crash is a UMD return below the
    ``quantile`` of the training window. Returns (probabilities, realised flag)."""
    nxt = umd.shift(-1)

    def fit_predict(Xtr, ytr_ret, Xte):
        thr = ytr_ret.quantile(quantile)
        ytr = (ytr_ret < thr).astype(int)
        mu, sd = Xtr.mean(), Xtr.std().replace(0, 1)
        if model == "logit":
            from sklearn.linear_model import LogisticRegression
            m = LogisticRegression(C=1.0, max_iter=1000)
        elif model == "gbm":
            from sklearn.ensemble import HistGradientBoostingClassifier
            m = HistGradientBoostingClassifier(max_depth=2, learning_rate=0.05, max_iter=150,
                                               min_samples_leaf=20, random_state=0)
        else:
            raise ValueError(model)
        m.fit(((Xtr - mu) / sd).values, ytr.values)
        return m.predict_proba(((Xte - mu) / sd).values)[:, 1]

    p = _expanding_predict(features, nxt, fit_predict, min_train, refit_every)
    # realised crash flag uses an expanding (ex-ante) threshold for comparability
    thr = umd.expanding(min_train).quantile(quantile).shift(1)
    realised = (nxt < thr.shift(-1)).astype(float).where(nxt.notna() & thr.shift(-1).notna())
    return p.rename(f"p_crash_{model}"), realised.rename("crash_next")


def dm_dynamic_weights(features: pd.DataFrame, umd: pd.Series, min_train: int = 120,
                       refit_every: int = 12) -> pd.Series:
    """Daniel-Moskowitz style: w_t proportional to forecast mean / forecast variance,
    mean from an expanding OLS of UMD_{t+1} on bear_t x market variance_t."""
    nxt = umd.shift(-1)

    def fit_predict(Xtr, ytr, Xte):
        x = Xtr["bear_x_mktvar"].values
        A = np.column_stack([np.ones(len(x)), x])
        b, *_ = np.linalg.lstsq(A, ytr.values, rcond=None)
        mu_te = b[0] + b[1] * Xte["bear_x_mktvar"].values
        var_te = Xte["umd_vol12"].values ** 2
        mu_tr = A @ b
        raw_tr = mu_tr / (Xtr["umd_vol12"].values ** 2)
        scale = np.median(np.abs(raw_tr)) or 1.0
        return np.clip(mu_te / var_te / scale, -1.0, 3.0)

    return _expanding_predict(features, nxt, fit_predict, min_train, refit_every).rename("w_dynamic")


def vol_scaled_weights(features: pd.DataFrame, col: str = "umd_vol12", cap: float = 2.0,
                       min_train: int = 120) -> pd.Series:
    """Barroso-Santa-Clara constant-volatility scaling. Target = expanding
    average of past realised vol (so the rule never peeks ahead)."""
    vol = features[col]
    target = vol.expanding(min_train).mean()
    return (target / vol).clip(upper=cap).rename(f"w_volscaled_{col}")


def prob_to_exposure(p: pd.Series, base_rate: float) -> pd.Series:
    """Cut exposure in proportion when predicted crash risk exceeds its base rate."""
    return np.minimum(1.0, base_rate / p.clip(lower=1e-6)).rename("w_" + p.name)


def managed_returns(umd: pd.Series, weights: pd.Series, rebalance_cost: float = 0.0) -> pd.Series:
    """Returns of holding ``weights`` (dated t) times UMD in t+1, less the cost of
    changing exposure. ``rebalance_cost`` is the one-way cost per unit of UMD
    gross notional (a unit of UMD is $1 long + $1 short, so 2x is traded)."""
    w = weights.reindex(umd.index)
    r = w.shift(1) * umd
    dw = w.diff().abs().shift(1)
    return (r - 2 * rebalance_cost * dw.fillna(0)).where(w.shift(1).notna()).dropna()


def auc(p: pd.Series, y: pd.Series) -> float:
    from sklearn.metrics import roc_auc_score
    df = pd.concat([p, y], axis=1).dropna()
    if df.iloc[:, 1].nunique() < 2:
        return np.nan
    return float(roc_auc_score(df.iloc[:, 1], df.iloc[:, 0]))
