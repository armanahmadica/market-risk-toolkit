"""Volatility estimators: RiskMetrics EWMA and rolling window.

Both estimators are aligned as one-step-ahead forecasts: the value at
index t is the volatility forecast for day t built only from returns
through day t-1. This alignment is what makes them directly usable in a
VaR backtest, where the day-t return must be compared against a forecast
that could actually have been made the evening before.
"""

from __future__ import annotations

import numpy as np

__all__ = ["ewma_volatility", "rolling_volatility"]


def ewma_volatility(returns, lam: float = 0.94, initial_var: float | None = None) -> np.ndarray:
    """RiskMetrics exponentially weighted moving average volatility.

    Variance recursion:

        sigma^2_t = lam * sigma^2_{t-1} + (1 - lam) * r^2_{t-1}

    with lam = 0.94, the RiskMetrics daily decay factor. The recursion
    assumes a zero conditional mean, standard for daily returns where the
    mean is an order of magnitude smaller than the volatility. Recent
    squared returns carry weight (1 - lam) * lam^k, so the estimator
    reacts to a volatility shift within a few weeks instead of the months
    a long equally weighted window needs.

    Parameters
    ----------
    returns : array_like
        Series of arithmetic returns.
    lam : float
        Decay factor in (0, 1). Higher means smoother and slower.
    initial_var : float or None
        Seed variance sigma^2_0. Defaults to r_0^2; the choice washes out
        at rate lam^t and is irrelevant after a modest burn-in.

    Returns
    -------
    numpy.ndarray
        Volatility (not variance) series, same length as ``returns``.
        Entry t is the forecast for day t using returns through t-1
        (entry 0 is the seed).
    """
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1 or r.size == 0:
        raise ValueError("returns must be a non-empty 1-d array")
    if not 0.0 < lam < 1.0:
        raise ValueError(f"lam must be in (0, 1), got {lam}")
    var = np.empty(r.size)
    var[0] = r[0] ** 2 if initial_var is None else float(initial_var)
    # The recursion is inherently sequential; a plain loop is the clear
    # implementation and n is small for daily data.
    for t in range(1, r.size):
        var[t] = lam * var[t - 1] + (1.0 - lam) * r[t - 1] ** 2
    return np.sqrt(var)


def rolling_volatility(returns, window: int = 250) -> np.ndarray:
    """Equally weighted rolling-window volatility.

    Entry t is the sample standard deviation (ddof=1) of the ``window``
    returns ending at t-1, i.e. a forecast for day t that uses no
    information from day t. The first ``window`` entries are NaN because
    no full window is available yet.

    This is the natural benchmark for EWMA: with a 250-day window each
    observation carries weight 1/250, so a volatility regime shift takes
    months to be fully absorbed.

    Parameters
    ----------
    returns : array_like
        Series of arithmetic returns.
    window : int
        Number of trailing observations per estimate, at least 2.

    Returns
    -------
    numpy.ndarray
        Volatility series, same length as ``returns``, NaN before the
        first full window.
    """
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1:
        raise ValueError("returns must be a 1-d array")
    if window < 2:
        raise ValueError("window must be at least 2")
    vol = np.full(r.size, np.nan)
    if r.size > window:
        windows = np.lib.stride_tricks.sliding_window_view(r, window)
        # windows[i] covers r[i : i + window]; the forecast for day t uses
        # r[t - window : t], which is windows[t - window].
        vol[window:] = windows[: r.size - window].std(axis=1, ddof=1)
    return vol
