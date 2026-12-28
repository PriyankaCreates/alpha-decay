import numpy as np
import pandas as pd

from alphadecay import backtest as bt
from alphadecay import data as D
from alphadecay import evaluation as ev
from alphadecay import ml, signals, synthetic


def test_purged_kfold_leaves_gap():
    dates = np.arange(100)
    for train, test in ml.PurgedKFold(4, horizon=1, embargo=2).split(dates):
        assert not set(train) & set(test)
        assert not set(train) & {test.min() - 1}  # purged
        assert not set(train) & {test.max() + 1, test.max() + 2}  # embargoed


def test_momentum_recovered_on_planted_panel():
    r = synthetic.simulate_panel(n_assets=200, n_months=240, seed=2)
    res = bt.backtest(bt.momentum_strategy(r, 12, 1, 1, n_groups=10), r)
    assert ev.sharpe(res["gross"]) > 0.5


def test_walk_forward_is_out_of_sample_and_learns():
    r = synthetic.simulate_panel(n_assets=120, n_months=200, seed=4, listing_gaps=False)
    X, y = signals.feature_panel(r), signals.forward_target(r)
    res = ml.walk_forward(X, y, ml.ridge, {"alpha": [10.0]}, min_train=100, refit_every=24)
    first = res.predictions.index.get_level_values("date").min()
    assert first >= r.index[100]
    assert ml.date_ic(res.predictions, y).mean() > 0.02


def test_parse_french_csv():
    text = ("This file was created by ...\n\n"
            ",Mkt-RF,SMB,HML,RF\n"
            "192607,    2.96,   -2.56,   -2.43,    0.22\n"
            "192608,    2.64,   -1.17,    3.82,    0.25\n"
            "\n Annual Factors: January-December \n"
            ",Mkt-RF,SMB,HML,RF\n"
            "1927,   29.47,   -2.46,   -3.75,    3.12\n")
    df = D.parse_french_csv(text)
    assert list(df.columns) == ["Mkt-RF", "SMB", "HML", "RF"]
    assert len(df) == 2 and abs(df.iloc[0, 0] - 0.0296) < 1e-12
    assert df.index[0] == pd.Timestamp("1926-07-31")


def test_monthly_returns_and_circuits():
    r = synthetic.simulate_panel(n_assets=5, n_months=6, seed=1, listing_gaps=False)
    daily = synthetic.simulate_daily_prices(r)
    m = D.monthly_returns(daily)
    assert np.allclose(m.iloc[1:].values, r.iloc[1:].values, atol=1e-9)
    daily.iloc[-1, 0] = daily.iloc[-2, 0] * 1.20  # closes locked at a 20% band
    assert D.circuit_locked(daily).iloc[-1, 0]
