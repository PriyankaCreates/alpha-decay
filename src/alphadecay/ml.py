"""Walk-forward machine learning for cross-sectional return prediction, with
purged and embargoed cross-validation (Lopez de Prado, 2018, ch. 7).

Every prediction for month ``T`` comes from a model trained only on samples
whose labels were fully known before ``T`` (purging), with an extra embargo gap,
and hyper-parameters chosen by purged K-fold CV *inside* that training window.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

import numpy as np
import pandas as pd
from scipy import stats


def date_ic(pred: pd.Series, y: pd.Series) -> pd.Series:
    """Per-date Spearman rank correlation (information coefficient), vectorised."""
    df = pd.concat([pred.rename("p"), y.rename("y")], axis=1).dropna()
    g = df.groupby(level="date")
    rk = pd.DataFrame({"p": g["p"].rank(), "y": g["y"].rank()})
    dm = rk - rk.groupby(level="date").transform("mean")
    num = (dm["p"] * dm["y"]).groupby(level="date").sum()
    den = np.sqrt((dm["p"] ** 2).groupby(level="date").sum() * (dm["y"] ** 2).groupby(level="date").sum())
    ic = num / den.replace(0, np.nan)
    return ic[g.size() >= 3]


class PurgedKFold:
    """K contiguous folds over *dates*. Training dates within ``horizon`` before
    a test fold (their labels overlap it) and ``embargo`` after it are dropped."""

    def __init__(self, n_splits: int = 4, horizon: int = 1, embargo: int = 1):
        self.n_splits, self.horizon, self.embargo = n_splits, horizon, embargo

    def split(self, dates: np.ndarray):
        dates = np.asarray(sorted(set(dates)))
        n = len(dates)
        for fold in np.array_split(np.arange(n), self.n_splits):
            lo, hi = fold[0], fold[-1]
            keep = np.ones(n, bool)
            keep[max(0, lo - self.horizon): min(n, hi + 1 + self.embargo)] = False
            yield dates[keep], dates[fold]


@dataclass
class WalkForwardResult:
    predictions: pd.Series
    chosen: list = field(default_factory=list)  # (refit date, params, cv score)
    n_configs: int = 0


def _fit(make_model, params, X, y):
    m = make_model(**params)
    m.fit(X.values, y.values)
    return m


def walk_forward(X: pd.DataFrame, y: pd.Series, make_model, param_grid: dict,
                 min_train: int = 120, refit_every: int = 12, horizon: int = 1,
                 embargo: int = 1, inner_folds: int = 4, fillna: float | None = 0.0,
                 retune_every: int = 1, verbose: bool = False) -> WalkForwardResult:
    """Expanding-window walk-forward predictions.

    X, y are indexed by (date, asset). Predictions start after ``min_train``
    months and the model is re-fit every ``refit_every`` months.
    """
    if fillna is not None:
        X = X.fillna(fillna)
    dates = np.array(sorted(X.index.get_level_values("date").unique()))
    grid = [dict(zip(param_grid, v)) for v in product(*param_grid.values())] or [{}]
    preds, chosen = [], []
    best, best_score, n_fit = grid[0], np.nan, 0
    for start in range(min_train, len(dates), refit_every):
        test_dates = dates[start: start + refit_every]
        cutoff = start - horizon - embargo  # last usable training-date position
        if cutoff < 24:
            continue
        train_dates = dates[: cutoff + 1]
        tr = X.index.get_level_values("date").isin(train_dates) & y.reindex(X.index).notna().values
        Xtr, ytr = X[tr], y.reindex(X.index)[tr]
        if len(grid) > 1 and n_fit % retune_every == 0:
            best_score = -np.inf
            cv = PurgedKFold(inner_folds, horizon, embargo)
            d_tr = Xtr.index.get_level_values("date")
            for params in grid:
                scores = []
                for fit_d, val_d in cv.split(train_dates):
                    fi, vi = d_tr.isin(fit_d), d_tr.isin(val_d)
                    m = _fit(make_model, params, Xtr[fi], ytr[fi])
                    p = pd.Series(m.predict(Xtr[vi].values), index=Xtr.index[vi])
                    scores.append(date_ic(p, ytr[vi]).mean())
                s = np.nanmean(scores)
                if s > best_score:
                    best, best_score = params, s
        n_fit += 1
        model = _fit(make_model, best, Xtr, ytr)
        te = X.index.get_level_values("date").isin(test_dates)
        preds.append(pd.Series(model.predict(X[te].values), index=X.index[te]))
        chosen.append((pd.Timestamp(test_dates[0]), best, best_score))
        if verbose:
            print(f"  refit {pd.Timestamp(test_dates[0]).date()} params={best} cv_ic={best_score:.3f}")
    return WalkForwardResult(pd.concat(preds).rename("pred"), chosen, len(grid))


# --- model factories ----------------------------------------------------------

def ridge(alpha: float = 1.0):
    from sklearn.linear_model import Ridge
    return Ridge(alpha=alpha)


def gbm(max_depth: int = 3, learning_rate: float = 0.05, max_iter: int = 100,
        l2_regularization: float = 1.0, min_samples_leaf: int = 100):
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(max_depth=max_depth, learning_rate=learning_rate,
                                         max_iter=max_iter, l2_regularization=l2_regularization,
                                         min_samples_leaf=min_samples_leaf, max_bins=64,
                                         random_state=0)


MODELS = {
    "ridge": (ridge, {"alpha": [1.0, 100.0]}),
    "gbm": (gbm, {"max_depth": [2, 4], "learning_rate": [0.05, 0.15]}),
}
