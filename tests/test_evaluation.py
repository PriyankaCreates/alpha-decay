import numpy as np
import pandas as pd

from alphadecay import evaluation as ev


def test_sharpe_and_drawdown():
    r = pd.Series([0.1, -0.5, 0.2])
    assert ev.max_drawdown(r) == -0.5
    assert np.isfinite(ev.sharpe(r))


def test_dsr_below_psr_with_many_trials():
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0.01, 0.04, 300))
    psr = ev.probabilistic_sharpe_ratio(r)
    dsr = ev.deflated_sharpe_ratio(r, n_trials=100, sr_variance=0.01)
    assert 0.5 < psr <= 1 and dsr < psr


def test_pbo_noise_vs_skill():
    rng = np.random.default_rng(3)
    noise = pd.DataFrame(rng.normal(0, 0.04, (480, 10)))
    assert ev.pbo_cscv(noise, 10)["pbo"] > 0.3
    skill = noise.copy()
    skill[0] += 0.03  # one variant with a genuine, large edge
    assert ev.pbo_cscv(skill, 10)["pbo"] < 0.05


def test_alpha_regression_recovers_beta():
    rng = np.random.default_rng(1)
    f = pd.DataFrame({"m": rng.normal(0, 0.04, 600)})
    y = 0.002 + 1.5 * f["m"] + rng.normal(0, 0.01, 600)
    out = ev.alpha_regression(y, f)
    assert abs(out["m"] - 1.5) < 0.05 and abs(out["alpha"] - 0.002) < 0.001
