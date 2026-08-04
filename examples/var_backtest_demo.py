"""Backtest two 99% VaR models across a volatility regime shift.

Synthetic daily returns: 750 calm days (1% vol) followed by 250 stressed
days (2% vol, the regime shift). Two one-step-ahead VaR forecasts are
compared on the same path:

* 250-day historical simulation VaR, and
* EWMA(0.94) parametric normal VaR.

Both are then validated with breach counts, the Kupiec POF test, the
Christoffersen independence test, and the Basel traffic light. The point
of the exercise: the two models look similar in the calm regime, but the
equally weighted 250-day window adapts slowly after the shift, breaches
far too often, and fails validation, while EWMA re-scales within weeks.
Computing VaR is easy; the backtest is what tells you which number to
trust.

Run from the repo root:
    .venv/bin/python examples/var_backtest_demo.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from riskkit import (
    basel_traffic_light,
    breach_series,
    christoffersen_independence,
    ewma_volatility,
    historical_var,
    kupiec_pof,
)

ALPHA = 0.01          # 99% VaR
WINDOW = 250          # historical simulation lookback
LAM = 0.94            # RiskMetrics decay
N_CALM, N_STRESS = 750, 250
SIGMA_CALM, SIGMA_STRESS = 0.010, 0.020  # vol doubles at the shift
SEED = 298


def simulate_returns() -> np.ndarray:
    rng = np.random.default_rng(SEED)
    calm = rng.normal(0.0002, SIGMA_CALM, N_CALM)
    stressed = rng.normal(0.0002, SIGMA_STRESS, N_STRESS)
    return np.concatenate([calm, stressed])


def rolling_historical_var(returns: np.ndarray) -> np.ndarray:
    """One-step-ahead historical VaR: forecast for day t uses r[t-250:t]."""
    n = returns.size
    var = np.full(n, np.nan)
    for t in range(WINDOW, n):
        var[t] = historical_var(returns[t - WINDOW : t], ALPHA)
    return var


def ewma_parametric_var(returns: np.ndarray) -> np.ndarray:
    """EWMA normal VaR with zero mean, the RiskMetrics convention."""
    sigma = ewma_volatility(returns, lam=LAM)
    return -stats.norm.ppf(ALPHA) * sigma


def validate(name: str, returns: np.ndarray, var: np.ndarray) -> dict:
    breaches = breach_series(returns, var)
    n_obs = returns.size
    n_breach = int(breaches.sum())
    kupiec = kupiec_pof(n_obs, n_breach, ALPHA)
    indep = christoffersen_independence(breaches)
    zone = basel_traffic_light(n_breach, n_obs=n_obs, alpha=ALPHA)
    return {
        "name": name,
        "n_breach": n_breach,
        "expected": n_obs * ALPHA,
        "kupiec": kupiec,
        "indep": indep,
        "zone": zone,
        "breaches": breaches,
    }


def print_table(rows: list[dict]) -> None:
    header = (
        f"{'Model':<24}{'Breaches':>9}{'Expected':>10}{'Kupiec LR':>11}"
        f"{'p-value':>9}{'Indep p':>9}{'Zone':>8}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['name']:<24}{r['n_breach']:>9d}{r['expected']:>10.1f}"
            f"{r['kupiec'].lr_stat:>11.2f}{r['kupiec'].p_value:>9.4f}"
            f"{r['indep'].p_value:>9.4f}{r['zone']:>8}"
        )


def plot(returns, var_hist, var_ewma, rows, out_path: Path) -> None:
    t = np.arange(returns.size)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(t, returns, color="0.65", lw=0.6, label="Daily return")
    ax.plot(t, -var_hist, color="tab:red", lw=1.4, label="250d historical 99% VaR")
    ax.plot(t, -var_ewma, color="tab:blue", lw=1.4, label="EWMA(0.94) 99% VaR")
    for row, color, marker in (
        (rows[0], "tab:red", "o"),
        (rows[1], "tab:blue", "x"),
    ):
        # Breach indicators were computed on the evaluation slice, which
        # starts at WINDOW; shift indices back to full-sample time.
        idx = np.flatnonzero(row["breaches"]) + WINDOW
        style = (
            {"facecolors": "none", "edgecolors": color}
            if marker == "o"
            else {"color": color}
        )
        ax.scatter(
            idx,
            returns[idx],
            s=28,
            marker=marker,
            zorder=3,
            label=f"{row['name']} breaches ({row['n_breach']})",
            **style,
        )
    ax.axvline(N_CALM, color="k", ls="--", lw=1, alpha=0.6)
    ax.text(N_CALM + 8, ax.get_ylim()[1] * 0.85, "vol doubles", fontsize=9)
    ax.set_xlim(WINDOW, returns.size)
    ax.set_xlabel("Day")
    ax.set_ylabel("Return")
    ax.set_title("99% VaR backtest across a volatility regime shift")
    ax.legend(loc="lower left", fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"\nSaved plot to {out_path}")


def main() -> None:
    returns = simulate_returns()
    var_hist = rolling_historical_var(returns)
    var_ewma = ewma_parametric_var(returns)

    # Evaluate both models only where both have a genuine forecast.
    ev = slice(WINDOW, returns.size)
    rows = [
        validate("250d historical", returns[ev], var_hist[ev]),
        validate("EWMA(0.94) normal", returns[ev], var_ewma[ev]),
    ]

    print(f"Backtest window: {returns[ev].size} days, alpha = {ALPHA:.0%} tail\n")
    print_table(rows)

    hist, ewma = rows
    print(
        "\nReading: both models track the calm regime, but after the shift the"
        "\n250-day window keeps quoting calm-market VaR for weeks, so losses"
        "\npierce it repeatedly and in clusters (Kupiec and independence both"
        f"\nreject, zone {hist['zone']}). EWMA re-scales within a few weeks and"
        f"\nstays in the {ewma['zone']} zone. Same data, same 99% label, very"
        "\ndifferent reliability: this is why VaR models are backtested."
    )

    plot(
        returns,
        var_hist,
        var_ewma,
        rows,
        Path(__file__).resolve().parent / "var_backtest.png",
    )


if __name__ == "__main__":
    main()
