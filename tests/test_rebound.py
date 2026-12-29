import numpy as np
import pandas as pd
import pytest

from alphadecay import rebound as RB

IDX = pd.date_range("2000-01-31", periods=60, freq="ME")


def _bear_market():
    # 24 months of decline, then a rebound
    m = np.r_[np.full(30, -0.02), np.full(30, 0.03)]
    return pd.Series(m, index=IDX)


def test_bear_cut_uses_only_past_data():
    mkt = _bear_market()
    wml = pd.Series(0.01, index=IDX)
    x = RB.bear_cut(wml, mkt, level=0.5)
    # bear state known only after 24 months of history: first defined at month 25
    assert x.iloc[:24].isna().all()
    assert x.iloc[25] == 0.5
    # changing the return in month t cannot change x_t
    mkt2 = mkt.copy()
    mkt2.iloc[40] = 0.5
    assert RB.bear_cut(wml, mkt2).iloc[40] == x.iloc[40]


def test_managed_charges_exposure_changes():
    wml = pd.Series([0.0, 0.0, 0.0], index=IDX[:3])
    x = pd.Series([1.0, 0.5, 0.5], index=IDX[:3])
    r = RB.managed(wml, x, cost_per_unit=0.01)
    assert r.iloc[1] == pytest.approx(-0.005) and r.iloc[2] == 0


def test_dynamic_is_walk_forward():
    rng = np.random.default_rng(0)
    idx = pd.date_range("1990-01-31", periods=200, freq="ME")
    mkt = pd.Series(rng.normal(0.005, 0.05, 200), index=idx)
    wml = pd.Series(rng.normal(0.01, 0.04, 200), index=idx)
    x = RB.dynamic(wml, mkt, min_train=60)
    wml2 = wml.copy()
    wml2.iloc[150:] = 0.5  # the future must not change earlier exposures
    x2 = RB.dynamic(wml2, mkt, min_train=60)
    pd.testing.assert_series_equal(x.iloc[:151], x2.iloc[:151])


def test_loser_hedge_switches_in_bear_state():
    mkt = _bear_market()
    W = pd.Series(0.01, index=IDX)
    Ls = pd.Series(-0.02, index=IDX)
    r = RB.loser_hedge(W, Ls, mkt, switch_cost=0.0, index_cost=0.0)
    assert r.loc[IDX[59]] == pytest.approx(-0.01)          # normal again: short losers
    assert r.loc[IDX[30]] == pytest.approx(0.01 - 0.03)    # bear state, rebound month: short the market
