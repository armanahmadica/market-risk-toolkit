import numpy as np
import pytest
from scipy import stats

from riskkit import historical_var, monte_carlo_var, parametric_var


def test_parametric_normal_matches_closed_form():
    rng = np.random.default_rng(0)
    r = rng.normal(0.0005, 0.012, 2000)
    alpha = 0.01
    mu = r.mean()
    sigma = r.std(ddof=1)
    expected = -(mu + sigma * stats.norm.ppf(alpha))
    assert parametric_var(r, alpha) == pytest.approx(expected, rel=1e-12)


def test_historical_var_matches_hand_computed_quantile():
    r = np.array([-0.05, -0.02, -0.01, 0.00, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
    # Linear interpolation: position (n-1)*alpha = 0.9 between the two
    # lowest observations: -0.05 + 0.9 * 0.03 = -0.023.
    assert historical_var(r, alpha=0.10) == pytest.approx(0.023)


def test_var_reported_as_positive_loss():
    rng = np.random.default_rng(1)
    r = rng.normal(0.0, 0.01, 1000)
    assert historical_var(r, 0.01) > 0
    assert parametric_var(r, 0.01) > 0
    assert monte_carlo_var(0.0, 0.01, 0.01, n_sims=10_000, seed=1) > 0


def test_monte_carlo_converges_to_parametric():
    mu, sigma, alpha = 0.0002, 0.02, 0.05
    closed_form = -(mu + sigma * stats.norm.ppf(alpha))
    mc = monte_carlo_var(mu, sigma, alpha, n_sims=500_000, seed=42)
    assert mc == pytest.approx(closed_form, rel=1e-2)


def test_cornish_fisher_exceeds_normal_for_skewed_fat_tailed_sample():
    rng = np.random.default_rng(3)
    r = rng.normal(0.0, 0.01, 5000)
    # Inject occasional large negative jumps: negative skew, fat tails.
    r[::100] -= 0.04
    assert stats.skew(r) < -0.5
    assert stats.kurtosis(r) > 1.0
    alpha = 0.01
    assert parametric_var(r, alpha, modified=True) > parametric_var(r, alpha)


def test_invalid_alpha_rejected():
    r = np.array([0.01, -0.01, 0.02])
    with pytest.raises(ValueError):
        historical_var(r, alpha=0.0)
    with pytest.raises(ValueError):
        parametric_var(r, alpha=1.0)
    with pytest.raises(ValueError):
        monte_carlo_var(0.0, 0.01, alpha=-0.05)
