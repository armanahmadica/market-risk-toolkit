"""Expected shortfall (conditional VaR).

Expected shortfall answers the question VaR leaves open: given that the
loss exceeds VaR, how bad is it on average? ES is coherent (in particular
subadditive), which is why the Basel FRTB framework moved the market risk
capital measure from 99% VaR to 97.5% ES.

Same conventions as :mod:`riskkit.var`: returns are arithmetic returns,
``alpha`` is the tail probability, and ES is reported as a positive loss
number. For any fixed alpha and series, ES >= VaR.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from riskkit.var import _as_return_array, _validate_alpha

__all__ = ["historical_es", "parametric_es"]


def historical_es(returns, alpha: float = 0.05) -> float:
    """Historical expected shortfall.

    Averages the worst alpha * n returns and negates to a positive loss.
    The tail rarely holds a whole number of observations, so the last one
    enters at fractional weight: with s the sorted returns, m = alpha * n
    and k = floor(m),

        ES = -( sum(s[:k]) + (m - k) * s[k] ) / m

    This reduces to the plain mean of the k worst returns whenever
    alpha * n is an integer. The interpolation is what keeps the realized
    tail probability equal to alpha at the sample sizes supervisors
    actually use: at the FRTB configuration (n = 250, alpha = 0.025) the
    tail is 6.25 observations, and equal-weighting 7 of them instead would
    put the realized probability at 2.8% and roughly double the
    small-sample downward bias against Acerbi-Tasche.

    Because it averages the tail beyond the quantile, historical ES is
    never smaller than historical VaR at the same alpha.

    Parameters
    ----------
    returns : array_like
        Series of arithmetic returns.
    alpha : float
        Tail probability (0.025 for 97.5% ES).

    Returns
    -------
    float
        ES as a positive loss fraction.
    """
    r = _as_return_array(returns)
    _validate_alpha(alpha)
    s = np.sort(r)
    n = s.size
    m = alpha * n
    k = min(int(np.floor(m)), n - 1)
    return float(-(s[:k].sum() + (m - k) * s[k]) / m)


def parametric_es(returns, alpha: float = 0.05) -> float:
    """Closed-form normal expected shortfall from sample moments.

    For returns X ~ N(mu, sigma^2), the expected return conditional on
    landing in the alpha tail is mu - sigma * phi(z_alpha) / alpha, where
    phi is the standard normal pdf and z_alpha the alpha-quantile. As a
    positive loss:

        ES = sigma * phi(z_alpha) / alpha - mu

    mu and sigma are estimated by the sample mean and standard deviation
    (ddof=1), matching :func:`riskkit.var.parametric_var`.

    Parameters
    ----------
    returns : array_like
        Series of arithmetic returns.
    alpha : float
        Tail probability.

    Returns
    -------
    float
        ES as a positive loss fraction.
    """
    r = _as_return_array(returns)
    _validate_alpha(alpha)
    mu = r.mean()
    sigma = r.std(ddof=1)
    z = stats.norm.ppf(alpha)
    return float(sigma * stats.norm.pdf(z) / alpha - mu)
