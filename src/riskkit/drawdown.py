"""Drawdown analytics.

Drawdown measures the loss from the running peak of cumulative wealth,
the risk a VaR number does not capture: VaR looks at one-day tails,
drawdown at the cumulative path. Wealth is compounded from arithmetic
returns as W_t = prod(1 + r_s).

Conventions: the drawdown series is non-positive (0 at a new peak),
while :func:`max_drawdown` reports a positive magnitude, consistent with
the positive-loss convention used across riskkit.
"""

from __future__ import annotations

import numpy as np

__all__ = ["drawdown_series", "max_drawdown", "longest_underwater"]


def _wealth(returns) -> np.ndarray:
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1 or r.size == 0:
        raise ValueError("returns must be a non-empty 1-d array")
    return np.cumprod(1.0 + r)


def drawdown_series(returns) -> np.ndarray:
    """Drawdown at each point: wealth relative to its running peak, minus 1.

    Parameters
    ----------
    returns : array_like
        Series of arithmetic returns.

    Returns
    -------
    numpy.ndarray
        Non-positive series, 0 wherever wealth sits at a new high.
    """
    wealth = _wealth(returns)
    # Include the initial unit wealth in the running peak so that a loss
    # on the very first observation already registers as a drawdown.
    peak = np.maximum.accumulate(np.concatenate(([1.0], wealth)))[1:]
    return wealth / peak - 1.0


def max_drawdown(returns) -> float:
    """Largest peak-to-trough decline, as a positive fraction.

    A value of 0.20 means the portfolio at some point sat 20% below its
    prior peak.
    """
    return float(-drawdown_series(returns).min())


def longest_underwater(returns) -> int:
    """Length of the longest underwater stretch, in periods.

    An underwater period is a run of consecutive observations with
    strictly negative drawdown, i.e. time spent below the previous peak
    before (if ever) recovering. The run is counted even if the series
    ends before recovery.
    """
    under = drawdown_series(returns) < 0
    if not under.any():
        return 0
    # Run-length encode: +1 marks a run start, -1 a run end.
    padded = np.concatenate(([0], under.astype(int), [0]))
    edges = np.diff(padded)
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return int((ends - starts).max())
