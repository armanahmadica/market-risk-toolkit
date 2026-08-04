import numpy as np
import pytest

from riskkit import (
    basel_traffic_light,
    breach_series,
    christoffersen_independence,
    count_breaches,
    kupiec_pof,
)


def test_count_breaches_strict_inequality_and_nan_handling():
    returns = np.array([-0.03, 0.01, -0.011, -0.02, -0.05, -0.10])
    var = np.array([0.02, 0.02, 0.01, 0.02, 0.04, np.nan])
    # Breaches: -0.03 < -0.02, -0.011 < -0.01, -0.05 < -0.04.
    # -0.02 equals the threshold exactly: not a breach.
    # NaN VaR means no forecast: never a breach.
    b = breach_series(returns, var)
    assert b.tolist() == [True, False, True, False, True, False]
    assert count_breaches(returns, var) == 3


def test_breach_series_shape_mismatch_raises():
    with pytest.raises(ValueError):
        breach_series(np.zeros(5), np.zeros(4))


def test_kupiec_breaches_at_expected_rate_not_rejected():
    # 10 breaches in 1000 days is exactly the 1% expected rate.
    res = kupiec_pof(n_obs=1000, n_breaches=10, alpha=0.01)
    assert res.lr_stat == pytest.approx(0.0, abs=1e-10)
    assert res.p_value > 0.05


def test_kupiec_three_times_expected_breaches_rejected():
    res = kupiec_pof(n_obs=1000, n_breaches=30, alpha=0.01)
    assert res.p_value < 0.05


def test_kupiec_zero_breaches_edge_case():
    res = kupiec_pof(n_obs=250, n_breaches=0, alpha=0.01)
    assert np.isfinite(res.lr_stat)
    assert 0.0 <= res.p_value <= 1.0


def test_basel_traffic_light_zone_boundaries():
    assert basel_traffic_light(0, n_obs=250, alpha=0.01) == "green"
    assert basel_traffic_light(4, n_obs=250, alpha=0.01) == "green"
    assert basel_traffic_light(5, n_obs=250, alpha=0.01) == "yellow"
    assert basel_traffic_light(9, n_obs=250, alpha=0.01) == "yellow"
    assert basel_traffic_light(10, n_obs=250, alpha=0.01) == "red"
    assert basel_traffic_light(15, n_obs=250, alpha=0.01) == "red"


def test_christoffersen_rejects_clustered_breaches():
    b = np.zeros(300, dtype=bool)
    b[100:115] = True  # one solid two-week run of breaches
    res = christoffersen_independence(b)
    assert res.p_value < 0.05


def test_christoffersen_accepts_scattered_breaches():
    b = np.zeros(500, dtype=bool)
    b[::25] = True  # isolated breaches, never back to back
    res = christoffersen_independence(b)
    assert res.p_value > 0.05


def test_christoffersen_no_breaches_uninformative():
    b = np.zeros(100, dtype=bool)
    res = christoffersen_independence(b)
    assert res.lr_stat == pytest.approx(0.0)
    assert res.p_value == pytest.approx(1.0)
