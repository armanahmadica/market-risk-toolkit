"""VaR backtesting: was the risk model right?

A VaR model at tail probability alpha makes a falsifiable claim: the
day-t loss should exceed the day-t VaR forecast on a fraction alpha of
days, and those breach days should be independent of each other. This
module tests both claims.

* Kupiec's proportion-of-failures (POF) test checks the breach RATE.
* Christoffersen's independence test checks breach CLUSTERING, which the
  POF test cannot see (a model can breach exactly 1% of days but do it
  ten days in a row during a crisis, which is exactly when it matters).
* The Basel traffic light maps a breach count to the supervisory
  green/yellow/red zones used to scale capital multipliers.

Breach convention: with VaR stored as a positive loss number, day t is a
breach when return_t < -VaR_t (strict inequality; a loss exactly equal
to VaR is not a breach).
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy import stats
from scipy.special import xlogy

__all__ = [
    "breach_series",
    "count_breaches",
    "kupiec_pof",
    "basel_traffic_light",
    "christoffersen_independence",
    "KupiecResult",
    "IndependenceResult",
]


class KupiecResult(NamedTuple):
    """Kupiec POF likelihood ratio statistic and its chi-square p-value."""

    lr_stat: float
    p_value: float


class IndependenceResult(NamedTuple):
    """Christoffersen independence LR statistic and its chi-square p-value."""

    lr_stat: float
    p_value: float


def breach_series(returns, var_series) -> np.ndarray:
    """Boolean breach indicator: True where return_t < -VaR_t.

    Entries where the VaR forecast is NaN (no forecast available, e.g.
    before a rolling window fills) are False. When feeding results into
    :func:`kupiec_pof`, count only days with a finite forecast as
    observations.

    Parameters
    ----------
    returns : array_like
        Realized arithmetic returns.
    var_series : array_like
        Positive-loss VaR forecasts, same shape, aligned so that
        var_series[t] is the forecast for the day of returns[t].
    """
    r = np.asarray(returns, dtype=float)
    v = np.asarray(var_series, dtype=float)
    if r.shape != v.shape:
        raise ValueError(f"shape mismatch: returns {r.shape} vs var_series {v.shape}")
    out = np.zeros(r.shape, dtype=bool)
    valid = np.isfinite(v)
    out[valid] = r[valid] < -v[valid]
    return out


def count_breaches(returns, var_series) -> int:
    """Number of days on which the loss exceeded the VaR forecast."""
    return int(breach_series(returns, var_series).sum())


def kupiec_pof(n_obs: int, n_breaches: int, alpha: float) -> KupiecResult:
    """Kupiec (1995) proportion-of-failures test.

    Under a correct model, breaches are Bernoulli(alpha), so the breach
    count x over n days is Binomial(n, alpha). The likelihood ratio

        LR = -2 ln[ (1-alpha)^(n-x) alpha^x ]
             + 2 ln[ (1-x/n)^(n-x) (x/n)^x ]

    is asymptotically chi-square with 1 degree of freedom. The test is
    two-sided: it rejects both too many breaches (VaR understates risk)
    and too few (VaR is wastefully conservative).

    Parameters
    ----------
    n_obs : int
        Number of days with a VaR forecast.
    n_breaches : int
        Number of breach days among them.
    alpha : float
        The model's stated tail probability (0.01 for 99% VaR).

    Returns
    -------
    KupiecResult
        LR statistic and p-value; small p-value rejects the model.
    """
    if n_obs <= 0:
        raise ValueError("n_obs must be positive")
    if not 0 <= n_breaches <= n_obs:
        raise ValueError("n_breaches must be between 0 and n_obs")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    x = float(n_breaches)
    n = float(n_obs)
    p_hat = x / n
    # xlogy handles the x = 0 and x = n corners via 0 * log(0) = 0.
    ll_null = xlogy(x, alpha) + xlogy(n - x, 1.0 - alpha)
    ll_alt = xlogy(x, p_hat) + xlogy(n - x, 1.0 - p_hat)
    lr = float(2.0 * (ll_alt - ll_null))
    return KupiecResult(lr_stat=lr, p_value=float(stats.chi2.sf(lr, df=1)))


def basel_traffic_light(n_breaches: int, n_obs: int = 250, alpha: float = 0.01) -> str:
    """Basel traffic-light zone for a breach count.

    The Basel Committee's 1996 backtesting framework classifies a year of
    99% VaR breaches by the cumulative binomial probability of seeing
    that many or fewer breaches under a correct model: green below 95%,
    yellow from 95% up to 99.99%, red at or above 99.99%. For the
    standard 250-day, 99% VaR case this reproduces the published table:
    0-4 breaches green, 5-9 yellow, 10 or more red. Implementing the
    probability rule rather than hard-coding the table lets the same
    zones apply to other sample sizes.

    Parameters
    ----------
    n_breaches : int
        Observed breach count.
    n_obs : int
        Number of backtest days (Basel standard is 250).
    alpha : float
        The model's stated tail probability (Basel standard is 0.01).

    Returns
    -------
    str
        "green", "yellow", or "red".
    """
    if n_obs <= 0:
        raise ValueError("n_obs must be positive")
    if not 0 <= n_breaches <= n_obs:
        raise ValueError("n_breaches must be between 0 and n_obs")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    cumulative = stats.binom.cdf(n_breaches, n_obs, alpha)
    if cumulative < 0.95:
        return "green"
    if cumulative < 0.9999:
        return "yellow"
    return "red"


def christoffersen_independence(breaches) -> IndependenceResult:
    """Christoffersen (1998) test of breach independence.

    Models the breach indicator as a two-state Markov chain and tests
    whether the probability of a breach depends on whether yesterday was
    a breach. With n_ij counting transitions from state i to state j
    (0 = no breach, 1 = breach), the unrestricted transition
    probabilities are pi01 = n01/(n00+n01) and pi11 = n11/(n10+n11); the
    null restricts both to the common breach frequency pi. The
    likelihood ratio is asymptotically chi-square with 1 degree of
    freedom. Breach clustering (pi11 > pi01) is the failure mode of
    slow-moving VaR models after a volatility regime shift.

    Parameters
    ----------
    breaches : array_like of bool
        Breach indicator series, e.g. from :func:`breach_series`.

    Returns
    -------
    IndependenceResult
        LR statistic and p-value; small p-value rejects independence.
        With no breaches (or no transitions) the test is uninformative
        and returns LR = 0, p-value = 1.
    """
    b = np.asarray(breaches).astype(bool).astype(int)
    if b.ndim != 1 or b.size < 2:
        raise ValueError("breaches must be a 1-d array with at least 2 observations")
    prev, curr = b[:-1], b[1:]
    n00 = float(np.sum((prev == 0) & (curr == 0)))
    n01 = float(np.sum((prev == 0) & (curr == 1)))
    n10 = float(np.sum((prev == 1) & (curr == 0)))
    n11 = float(np.sum((prev == 1) & (curr == 1)))

    pi01 = n01 / (n00 + n01) if (n00 + n01) > 0 else 0.0
    pi11 = n11 / (n10 + n11) if (n10 + n11) > 0 else 0.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)

    ll_null = xlogy(n01 + n11, pi) + xlogy(n00 + n10, 1.0 - pi)
    ll_alt = (
        xlogy(n01, pi01)
        + xlogy(n00, 1.0 - pi01)
        + xlogy(n11, pi11)
        + xlogy(n10, 1.0 - pi11)
    )
    # Guard tiny negative values from floating point when the null and
    # alternative likelihoods coincide.
    lr = float(max(2.0 * (ll_alt - ll_null), 0.0))
    return IndependenceResult(lr_stat=lr, p_value=float(stats.chi2.sf(lr, df=1)))
