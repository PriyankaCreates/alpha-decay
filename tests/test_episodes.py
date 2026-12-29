import numpy as np
import pandas as pd
import pytest

from alphadecay import episodes as E

IDX = pd.date_range("2000-01-31", periods=8, freq="ME")


def test_drawdown_episode_depth_and_timing():
    # up 10%, then -50% over two months, then recovers in month 7
    r = pd.Series([0.10, -0.30, -0.2857142857, 0.4, 0.3, 0.1, 0.0, 0.0], index=IDX)
    ep = E.drawdown_episodes(r, min_depth=0.2)
    assert len(ep) == 1
    e = ep.iloc[0]
    assert e["peak"] == IDX[0]
    assert e["trough"] == IDX[2]
    assert e["depth_pct"] == pytest.approx(-50, abs=0.01)
    assert e["months_to_trough"] == 2
    assert e["recovered"] and e["months_to_recover"] == 3  # 0.55*1.4*1.3*1.1 >= 1.1


def test_open_episode_is_censored():
    r = pd.Series([0.1, -0.5, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0], index=IDX)
    ep = E.drawdown_episodes(r, 0.2)
    assert not ep.iloc[0]["recovered"] and np.isnan(ep.iloc[0]["months_to_recover"])


def test_optionality_regression_recovers_short_call():
    rng = np.random.default_rng(0)
    idx = pd.date_range("1960-01-31", periods=1200, freq="ME")
    mkt = pd.Series(rng.normal(0.005, 0.05, len(idx)), index=idx)
    s = E.market_states(mkt)
    wml = 0.01 - 1.0 * s["bear"].fillna(0) * (s["up"] * mkt) + rng.normal(0, 0.01, len(idx))
    out = E.optionality_regression(wml, mkt)
    assert out["bBU"] == pytest.approx(-1.0, abs=0.15)
    assert out["t_bBU"] < -5


def test_leg_attribution():
    W = pd.Series([0.0] * 19 + [-0.05])
    L = pd.Series([0.0] * 19 + [0.15])
    out = E.leg_attribution(W, L, W - L, q=0.05)
    assert out["share_of_loss_from_losers_rallying_pct"] == pytest.approx(75)
