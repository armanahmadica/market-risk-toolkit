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


def _cornish_fisher_is_monotone(s: float, k: float) -> bool:
    """Maillard (2012) domain-of-validity test for the Cornish-Fisher map.

    The expansion is a quantile function only where it is increasing in z,
    that is where

        dz_cf/dz = 1 + z S / 3 + (3 z^2 - 3) K / 24 - (6 z^2 - 5) S^2 / 36

    stays positive. That derivative is a quadratic in z whose coefficients
    depend only on S and K, so the condition reduces to a test on its
    leading coefficient and discriminant and does not depend on alpha.
    """
    a = k / 8.0 - s**2 / 6.0
    b = s / 3.0
    c = 1.0 - k / 8.0 + 5.0 * s**2 / 36.0
    if a <= 0.0:
        # Opening downward, or linear in z: the derivative turns negative
        # somewhere unless the z terms vanish entirely, which is the
        # normal case S = K = 0.
        return a == 0.0 and b == 0.0 and c > 0.0
    return b**2 - 4.0 * a * c < 0.0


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

    The expansion only has a finite region of (S, K) in which it is a
    valid quantile function; outside it the modified VaR is raised as a
    ValueError rather than returned. See :func:`_cornish_fisher_is_monotone`.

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

    Raises
    ------
    ValueError
        If ``modified`` is True and the sample skewness and kurtosis put
        the expansion outside its domain of validity.
    """
    r = _as_return_array(returns)
    _validate_alpha(alpha)
    mu = r.mean()
    sigma = r.std(ddof=1)
    z = stats.norm.ppf(alpha)
    if modified:
        s = stats.skew(r)
        k = stats.kurtosis(r)  # Fisher definition: excess kurtosis, 0 under normality
        # Applied unconditionally the polynomial stops being monotone once the
        # sample is skewed and fat-tailed enough, and then it is not a quantile
        # function at all: VaR starts falling as confidence rises, and a single
        # crash day in a two-year window is enough to push the 90% figure below
        # zero, i.e. a "loss" that is a gain. Refusing beats returning a number
        # that silently violates this module's positive-loss convention.
        if not _cornish_fisher_is_monotone(s, k):
            raise ValueError(
                f"Cornish-Fisher expansion is outside its domain of validity for "
                f"skewness {s:.3f} and excess kurtosis {k:.3f}: the expansion is "
                f"not monotone there, so it does not define a quantile. Use "
                f"modified=False, or historical_var, for a sample this heavy-tailed."
            )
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
