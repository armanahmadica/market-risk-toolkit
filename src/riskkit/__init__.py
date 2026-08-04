"""riskkit: market risk measurement and validation.

Risk numbers are estimates, and estimates can be wrong. riskkit computes
the standard market risk measures (VaR three ways, expected shortfall,
EWMA volatility, drawdowns) and, just as importantly, backtests them:
Kupiec's proportion-of-failures test, Christoffersen's independence
test, and the Basel traffic-light zones.

Conventions: returns are arithmetic returns, ``alpha`` is the tail
probability (0.01 for the 99% level), and VaR/ES/max drawdown are
reported as positive loss numbers.
"""

from riskkit.backtesting import (
    IndependenceResult,
    KupiecResult,
    basel_traffic_light,
    breach_series,
    christoffersen_independence,
    count_breaches,
    kupiec_pof,
)
from riskkit.drawdown import drawdown_series, longest_underwater, max_drawdown
from riskkit.es import historical_es, parametric_es
from riskkit.ewma import ewma_volatility, rolling_volatility
from riskkit.var import historical_var, monte_carlo_var, parametric_var

__version__ = "0.1.0"

__all__ = [
    "historical_var",
    "parametric_var",
    "monte_carlo_var",
    "historical_es",
    "parametric_es",
    "ewma_volatility",
    "rolling_volatility",
    "breach_series",
    "count_breaches",
    "kupiec_pof",
    "basel_traffic_light",
    "christoffersen_independence",
    "KupiecResult",
    "IndependenceResult",
    "drawdown_series",
    "max_drawdown",
    "longest_underwater",
]
