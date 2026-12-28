import numpy as np
import pandas as pd
import pytest

from alphadecay import backtest as bt
from alphadecay import costs as C

IDX = pd.date_range("2000-01-31", periods=6, freq="ME")


def test_sort_weights_legs_sum_to_one():
    rng = np.random.default_rng(1)
    sig = pd.DataFrame(rng.normal(size=(6, 50)), index=IDX)
    w = bt.sort_weights(sig, n_groups=10, min_assets=10)
    assert np.allclose(w.clip(lower=0).sum(axis=1), 1)
    assert np.allclose(w.clip(upper=0).sum(axis=1), -1)
    assert ((w > 0).sum(axis=1) == 5).all()


def test_top_n_and_min_assets():
    sig = pd.DataFrame([[1, 2, 3, 4]] * 6, index=IDX, columns=list("ABCD"), dtype=float)
    w = bt.sort_weights(sig, top_n=1, min_assets=4)
    assert (w["D"] == 1).all() and (w["A"] == -1).all()
    w2 = bt.sort_weights(sig, top_n=1, min_assets=5)
    assert (w2 == 0).all().all()


def test_returns_use_next_month_only():
    """A weight formed at t must earn the return of t+1, never t."""
    w = pd.DataFrame({"A": [1.0, 0, 0, 0, 0, 0], "B": [0.0] * 6}, index=IDX)
    r = pd.DataFrame({"A": [0.5, 0.1, 0, 0, 0, 0], "B": [0.0] * 6}, index=IDX)
    res = bt.backtest(w, r)
    assert res["gross"].iloc[0] == pytest.approx(0.1)


def test_delisting_return_applied():
    w = pd.DataFrame({"A": [1.0] * 6}, index=IDX)
    r = pd.DataFrame({"A": [0.0, 0.0, np.nan, np.nan, np.nan, np.nan]}, index=IDX)
    res = bt.backtest(w, r, delisting_return=-0.3)
    assert res["gross"].min() == pytest.approx(-0.3)


def test_overlap_averages_last_k_formations():
    w = pd.DataFrame({"A": [1.0, 0, 0, 1, 1, 1]}, index=IDX)
    o = bt.overlap(w, 3)
    assert np.isnan(o["A"].iloc[1])
    assert o["A"].iloc[2] == pytest.approx(1 / 3)
    assert o["A"].iloc[5] == pytest.approx(1.0)


def test_tradability_freezes_weight():
    target = pd.DataFrame({"A": [0.5, 0.0, 0.0]}, index=IDX[:3])
    tradable = pd.DataFrame({"A": [True, False, True]}, index=IDX[:3])
    out = bt.apply_tradability(target, tradable)
    assert list(out["A"]) == [0.5, 0.5, 0.0]


def test_costs_charged_next_period():
    w = pd.DataFrame({"A": [1.0, 1.0, 0.0]}, index=IDX[:3])
    r = pd.DataFrame({"A": [0.0, 0.0, 0.0]}, index=IDX[:3])
    res = bt.backtest(w, r, C.flat(10))
    # bought 1.0 at t0 -> cost shows in t1's row
    assert res["cost"].iloc[0] == pytest.approx(10e-4)
    assert res["net"].iloc[0] == pytest.approx(-10e-4)
