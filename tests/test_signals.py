import numpy as np
import pandas as pd

from alphadecay import signals


def _r(vals):
    return pd.DataFrame({"A": vals}, index=pd.date_range("2000-01-31", periods=len(vals), freq="ME"))


def test_cumulative_return_skips_most_recent_month():
    r = _r([0.10, 0.20, -0.50, 0.30])
    s = signals.cumulative_return(r, lookback=3, skip=1)
    # at the 3rd month the window is months 1..2 (skip month 3)
    assert np.isclose(s["A"].iloc[2], 1.10 * 1.20 - 1)
    assert np.isnan(s["A"].iloc[1])
    # at the 4th month: months 2..3
    assert np.isclose(s["A"].iloc[3], 1.20 * 0.50 - 1)


def test_no_skip_includes_current_month():
    r = _r([0.10, 0.20, 0.30])
    s = signals.cumulative_return(r, lookback=2, skip=0)
    assert np.isclose(s["A"].iloc[2], 1.2 * 1.3 - 1)


def test_missing_month_gives_nan():
    r = _r([0.1, np.nan, 0.1, 0.1, 0.1])
    s = signals.cumulative_return(r, 3, 1)
    assert s["A"].iloc[:4].isna().all()


def test_feature_panel_and_target_alignment():
    rng = np.random.default_rng(0)
    r = pd.DataFrame(rng.normal(0, 0.05, (60, 8)),
                     index=pd.date_range("2000-01-31", periods=60, freq="ME"), columns=list("ABCDEFGH"))
    X = signals.feature_panel(r)
    y = signals.forward_target(r, rank=False)
    d = r.index[40]
    assert np.isclose(y.loc[(d, "C")], r.loc[r.index[41], "C"])  # label = next month
    assert X.loc[d].shape[0] == 8
    assert X["rev_1"].loc[d].abs().max() <= 0.5
