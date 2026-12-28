import pandas as pd
import pytest

from alphadecay import costs as C


def test_india_statutory_rates():
    m = C.india_equities()
    # STT 10bp both sides, stamp 1.5bp buy-side only
    assert m.buy - m.sell == pytest.approx(0.00015)
    assert 0.00100 < m.sell < 0.00104  # STT + exchange + SEBI + GST
    buy, sell = m.per_asset(["X"], pd.Series({"X": "small"}))
    assert buy["X"] == pytest.approx(m.buy + 75e-4)


def test_trade_costs_asymmetric():
    m = C.CostModel("t", buy=0.002, sell=0.001, default_impact=0.0)
    w = pd.DataFrame({"A": [1.0, 0.0]}, index=pd.date_range("2000-01-31", periods=2, freq="ME"))
    c = C.trade_costs(w, m)
    assert c.iloc[0] == pytest.approx(0.002) and c.iloc[1] == pytest.approx(0.001)


def test_time_varying_buckets():
    m = C.CostModel("t", impact={"large": 0.001, "small": 0.01}, default_impact=0.005)
    idx = pd.date_range("2000-01-31", periods=2, freq="ME")
    w = pd.DataFrame({"A": [1.0, 0.0]}, index=idx)
    b = pd.DataFrame({"A": ["large", "small"]}, index=idx)
    c = C.trade_costs(w, m, b)
    assert c.iloc[0] == pytest.approx(0.001) and c.iloc[1] == pytest.approx(0.01)


def test_break_even():
    g = pd.Series([0.01, 0.01])
    to = pd.Series([2.0, 2.0])
    assert C.break_even_cost(g, to) == pytest.approx(0.005)
