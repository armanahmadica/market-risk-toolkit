import numpy as np
import pytest
from scipy import stats

from riskkit import historical_es, historical_var, parametric_es, parametric_var


def test_historical_es_matches_hand_computed_tail_mean():
    r = np.array([-0.04, -0.02, 0.01, 0.02, 0.03])
    # alpha = 0.2: quantile position (n-1)*0.2 = 0.8 interpolates between
    # -0.04 and -0.02 to give -0.024; only -0.04 lies at or below it.
    assert historical_es(r, alpha=0.2) == pytest.approx(0.04)
    assert historical_var(r, alpha=0.2) == pytest.approx(0.024)


def test_parametric_es_matches_closed_form():
    rng = np.random.default_rng(5)
    r = rng.normal(0.0003, 0.015, 3000)
    alpha = 0.025
    mu = r.mean()
    sigma = r.std(ddof=1)
    z = stats.norm.ppf(alpha)
    expected = sigma * stats.norm.pdf(z) / alpha - mu
    assert parametric_es(r, alpha) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("alpha", [0.01, 0.025, 0.05])
def test_es_at_least_var_historical(alpha):
    rng = np.random.default_rng(7)
    r = rng.normal(0.0, 0.012, 4000)
    es = historical_es(r, alpha)
    var = historical_var(r, alpha)
    assert es >= var
    assert es > 0 and var > 0


@pytest.mark.parametrize("alpha", [0.01, 0.025, 0.05])
def test_es_at_least_var_parametric(alpha):
    rng = np.random.default_rng(11)
    r = rng.normal(0.0005, 0.02, 4000)
    es = parametric_es(r, alpha)
    var = parametric_var(r, alpha)
    assert es >= var
    assert es > 0 and var > 0
