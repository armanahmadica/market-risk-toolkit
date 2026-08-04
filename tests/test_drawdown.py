import numpy as np
import pytest

from riskkit import drawdown_series, longest_underwater, max_drawdown


def test_drawdown_series_hand_computed():
    r = np.array([0.10, -0.05, -0.05, 0.08, 0.02])
    # Wealth: 1.10, 1.045, 0.99275, 1.07217, 1.093614; peak stays 1.10.
    dd = drawdown_series(r)
    assert dd[0] == pytest.approx(0.0)
    assert dd[1] == pytest.approx(0.95 - 1.0)
    assert dd[2] == pytest.approx(0.95 * 0.95 - 1.0)
    assert (dd <= 0).all()


def test_max_drawdown_known_value():
    r = np.array([0.10, -0.05, -0.05, 0.08, 0.02])
    # Trough is two consecutive -5% days off the peak: 1 - 0.95^2 = 0.0975.
    assert max_drawdown(r) == pytest.approx(0.0975)


def test_longest_underwater_counts_unrecovered_run():
    r = np.array([0.10, -0.05, -0.05, 0.08, 0.02])
    # Underwater from the first -5% day through the end (never recovers).
    assert longest_underwater(r) == 4


def test_monotonic_gains_never_underwater():
    r = np.array([0.01, 0.02, 0.005, 0.03])
    assert max_drawdown(r) == pytest.approx(0.0)
    assert longest_underwater(r) == 0
    assert (drawdown_series(r) == 0).all()


def test_recovery_resets_underwater_clock():
    r = np.array([-0.10, 0.20, -0.02, -0.02, 0.001])
    # First underwater run: 1 period (recovered by the +20% day).
    # Second run: 3 periods, still underwater at the end.
    assert longest_underwater(r) == 3
