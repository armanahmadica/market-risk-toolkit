import numpy as np
import pytest

from riskkit import ewma_volatility, rolling_volatility


def test_ewma_matches_hand_computed_three_step_example():
    r = np.array([0.01, -0.02, 0.015])
    lam = 0.94
    # sigma^2_0 = r_0^2 = 1e-4
    # sigma^2_1 = 0.94 * 1e-4 + 0.06 * 0.01^2   = 1.00e-4
    # sigma^2_2 = 0.94 * 1e-4 + 0.06 * (-0.02)^2 = 1.18e-4
    expected_var = np.array([1.0e-4, 1.0e-4, 1.18e-4])
    vol = ewma_volatility(r, lam=lam)
    assert vol == pytest.approx(np.sqrt(expected_var), rel=1e-12)


def test_ewma_initial_var_override():
    r = np.array([0.01, 0.0])
    vol = ewma_volatility(r, lam=0.9, initial_var=4e-4)
    # sigma^2_1 = 0.9 * 4e-4 + 0.1 * 1e-4 = 3.7e-4
    assert vol[0] == pytest.approx(0.02)
    assert vol[1] == pytest.approx(np.sqrt(3.7e-4), rel=1e-12)


def test_rolling_volatility_alignment_and_values():
    r = np.array([0.01, 0.03, 0.02, 0.04, 0.00])
    vol = rolling_volatility(r, window=2)
    assert np.isnan(vol[:2]).all()
    # Entry t uses returns t-2 and t-1 only (one-step-ahead alignment).
    assert vol[2] == pytest.approx(np.std([0.01, 0.03], ddof=1))
    assert vol[3] == pytest.approx(np.std([0.03, 0.02], ddof=1))
    assert vol[4] == pytest.approx(np.std([0.02, 0.04], ddof=1))


def test_ewma_reacts_faster_than_rolling_window_after_vol_jump():
    rng = np.random.default_rng(21)
    calm = rng.normal(0.0, 0.01, 800)
    stressed = rng.normal(0.0, 0.03, 100)
    r = np.concatenate([calm, stressed])
    ewma = ewma_volatility(r, lam=0.94)
    rolling = rolling_volatility(r, window=250)
    # 20 trading days after the jump the EWMA forecast should already sit
    # well above the 250-day window, which has absorbed only 20 stressed
    # observations. Average a few days to be robust to single-day noise.
    check = slice(815, 825)
    assert ewma[check].mean() > rolling[check].mean()
