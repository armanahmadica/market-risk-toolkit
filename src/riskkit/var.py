"""Value at Risk estimators.

Sign convention used throughout riskkit: inputs are arithmetic returns
(gains positive, losses negative) and VaR is reported as a POSITIVE loss
number. A 99% one-day VaR of 0.032 means the one-day loss is expected to
exceed 3.2% of portfolio value on the worst 1% of days.

``alpha`` is always the tail probability, not the confidence level:
alpha = 0.01 corresponds to 99% VaR, alpha = 0.05 to 95% VaR.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

__all__ = ["historical_var", "parametric_var", "monte_carlo_var"]


def _validate_alpha(alpha: float) -> None:
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")


def _as_return_array(returns) -> np.ndarray:
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1 or r.size < 2:
        raise ValueError("returns must be a 1-d array with at least 2 observations")
    return r


def historical_var(returns, alpha: float = 0.05) -> float:
    """Historical simulation VaR: the empirical alpha-quantile of returns.

    Uses linear interpolation between order statistics (numpy's default
    quantile method), so the estimate is a weighted average of the two
    nearest observed returns rather than a single order statistic.

    Parameters
    ----------
    returns : array_like
        Series of arithmetic returns.
    alpha : float
        Tail probability (0.01 for 99% VaR).

    Returns
    -------
    float
        VaR as a positive loss fraction.
    """
    r = _as_return_array(returns)
    _validate_alpha(alpha)
    return float(-np.quantile(r, alpha))


def parametric_var(returns, alpha: float = 0.05, modified: bool = False) -> float:
    """Parametric (variance-covariance) VaR from sample moments.

    Normal form: VaR = -(mu + sigma * z_alpha), where z_alpha is the
    standard normal alpha-quantile (negative in the loss tail) and mu,
    sigma are the sample mean and standard deviation (ddof=1).

    With ``modified=True`` the quantile is adjusted with the
    Cornish-Fisher expansion using sample skewness S and excess kurtosis
    K, which fattens the loss tail for negatively skewed, leptokurtic
    return distributions:

        z_cf = z + (z^2 - 1) S / 6 + (z^3 - 3 z) K / 24
                 - (2 z^3 - 5 z) S^2 / 36

    Parameters
    ----------
    returns : array_like
        Series of arithmetic returns.
    alpha : float
        Tail probability.
    modified : bool
        If True, return Cornish-Fisher modified VaR.

    Returns
    -------
    float
        VaR as a positive loss fraction.
    """
    r = _as_return_array(returns)
    _validate_alpha(alpha)
    mu = r.mean()
    sigma = r.std(ddof=1)
    z = stats.norm.ppf(alpha)
    if modified:
        s = stats.skew(r)
        k = stats.kurtosis(r)  # Fisher definition: excess kurtosis, 0 under normality
        z = (
            z
            + (z**2 - 1.0) * s / 6.0
            + (z**3 - 3.0 * z) * k / 24.0
            - (2.0 * z**3 - 5.0 * z) * s**2 / 36.0
        )
    return float(-(mu + sigma * z))


def monte_carlo_var(
    mu: float,
    sigma: float,
    alpha: float = 0.05,
    n_sims: int = 100_000,
    seed: int | None = None,
) -> float:
    """Monte Carlo VaR under a normal return model.

    Simulates ``n_sims`` one-period returns from N(mu, sigma^2) and takes
    the empirical alpha-quantile. Converges to the parametric normal VaR
    as n_sims grows; the value of the Monte Carlo route in practice is
    that the normal draw can be swapped for any richer return model
    without changing the quantile step.

    Parameters
    ----------
    mu, sigma : float
        Mean and standard deviation of one-period returns.
    alpha : float
        Tail probability.
    n_sims : int
        Number of simulated returns.
    seed : int or None
        Seed for numpy's Generator, for reproducibility.

    Returns
    -------
    float
        VaR as a positive loss fraction.
    """
    _validate_alpha(alpha)
    if sigma < 0:
        raise ValueError("sigma must be non-negative")
    if n_sims < 2:
        raise ValueError("n_sims must be at least 2")
    rng = np.random.default_rng(seed)
    sims = rng.normal(mu, sigma, n_sims)
    return float(-np.quantile(sims, alpha))
