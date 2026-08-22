# market-risk-toolkit

riskkit is a small Python library for measuring market risk and, just as importantly, validating the measurements. It computes Value at Risk three ways (historical simulation, parametric normal with a Cornish-Fisher option, Monte Carlo), expected shortfall, RiskMetrics EWMA volatility, and drawdown statistics, then turns the question around: given a series of VaR forecasts and the returns that followed, were the forecasts any good? The backtesting module answers with the Kupiec proportion-of-failures test, the Christoffersen independence test, and the Basel traffic-light zones. Everything runs offline on plain numpy arrays with a consistent convention: alpha is the tail probability (0.01 for the 99% level) and VaR, ES, and max drawdown are reported as positive loss numbers.

## What's inside

| Module | Contents |
| --- | --- |
| `riskkit.var` | `historical_var`, `parametric_var` (normal and Cornish-Fisher modified), `monte_carlo_var` |
| `riskkit.es` | `historical_es`, `parametric_es` (closed-form normal: sigma * pdf(z_alpha) / alpha - mu) |
| `riskkit.ewma` | `ewma_volatility` (RiskMetrics recursion, lambda = 0.94), `rolling_volatility` benchmark |
| `riskkit.backtesting` | `breach_series`, `count_breaches`, `kupiec_pof`, `christoffersen_independence`, `basel_traffic_light` |
| `riskkit.drawdown` | `drawdown_series`, `max_drawdown`, `longest_underwater` |

## The core method: backtesting VaR with the Kupiec POF test

A 99% VaR model makes a testable claim: losses should exceed the forecast on 1% of days. Over n days with x breaches, Kupiec's proportion-of-failures test compares the likelihood of the data under the claimed breach probability alpha against the likelihood under the observed frequency x/n:

    LR = -2 ln[ (1 - alpha)^(n - x) * alpha^x ] + 2 ln[ (1 - x/n)^(n - x) * (x/n)^x ]

Under a correct model LR is asymptotically chi-square with 1 degree of freedom, so a large LR (small p-value) rejects the model, whether it breaches too often (understates risk) or too rarely (wastes capital). Because the POF test ignores the timing of breaches, riskkit pairs it with the Christoffersen independence test, which fits a two-state Markov chain to the breach sequence and rejects when breaches cluster, the typical failure of slow-moving VaR models after a volatility regime shift. The Basel traffic light maps the breach count to the supervisory green, yellow, or red zone via the cumulative binomial probability, reproducing the published 0-4 / 5-9 / 10+ boundaries for 250 days at the 99% level.

## Install and test

Python 3.10 or newer; numpy and scipy are the only runtime dependencies.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

If you have [uv](https://docs.astral.sh/uv/getting-started/installation/) installed, the same thing in two lines:

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python -m pytest -q
```

## Example

```python
import numpy as np
from scipy import stats
import riskkit as rk

rng = np.random.default_rng(0)
returns = rng.normal(0.0002, 0.012, 1000)

var_99 = rk.historical_var(returns, alpha=0.01)
es_975 = rk.historical_es(returns, alpha=0.025)

# One-step-ahead EWMA VaR forecasts, then validate them.
sigma = rk.ewma_volatility(returns, lam=0.94)
var_series = -stats.norm.ppf(0.01) * sigma
breaches = rk.count_breaches(returns, var_series)
result = rk.kupiec_pof(n_obs=len(returns), n_breaches=breaches, alpha=0.01)
zone = rk.basel_traffic_light(breaches, n_obs=len(returns), alpha=0.01)
print(f"99% VaR {var_99:.4f}, breaches {breaches}, "
      f"Kupiec p-value {result.p_value:.3f}, zone {zone}")
```

A fuller demonstration lives in `examples/var_backtest_demo.py`: a synthetic calm-then-stressed return path where a 250-day historical VaR fails validation (too many breaches, clustered, red zone) while an EWMA parametric VaR adapts within weeks and stays green. It saves the comparison plot to `examples/var_backtest.png`.

## What the test suite verifies

- Parametric normal VaR equals the closed form -(mu + sigma * z_alpha) computed from the same sample moments
- Historical VaR of a small sample matches the hand-computed interpolated quantile
- ES >= VaR for the same alpha and series, in both historical and parametric form, both positive-loss
- Monte Carlo VaR converges to the parametric normal value within 1% at 500k seeded simulations
- The EWMA recursion reproduces a hand-computed three-step example, and EWMA volatility overtakes a 250-day rolling window within 20 days of a volatility jump
- Kupiec POF: breaches at exactly the expected rate give LR near 0 and p-value above 0.05; three times the expected rate over 1000 days is rejected
- Basel traffic-light boundaries at 250 days and 99%: 4 breaches green, 5 and 9 yellow, 10 red
- Christoffersen independence rejects a clustered breach run and accepts evenly scattered breaches
- Cornish-Fisher modified VaR exceeds normal VaR on a negatively skewed, fat-tailed sample, stays non-decreasing in confidence across a 45-point alpha sweep, and refuses a sample whose skew and kurtosis put the expansion outside its Maillard domain of validity rather than returning a negative "loss"
- Historical ES weights exactly alpha * n observations, so at the FRTB setting (250 days, 97.5%) the tail is 6.25 observations rather than 7
- Drawdown series, max drawdown, and longest underwater stretch match hand-computed values, including a run that never recovers

## Roadmap

- Christoffersen conditional coverage test (joint POF and independence LR)
- Student-t parametric VaR and ES for fat-tailed returns
- Haas time-between-failures backtest
- Optional yfinance loader for running the backtests on real return series

## License

MIT — see [LICENSE](LICENSE).
