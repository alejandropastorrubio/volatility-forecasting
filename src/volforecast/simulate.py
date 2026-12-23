"""Simulated prices whose true daily variance is known.

They test the code: an estimator or a model can be compared with the truth. The
settings are round numbers chosen to give clear calm and turbulent periods, not
estimates from any market, so results on these prices say nothing about markets.

Within a day the log price is a Brownian motion without drift and with constant
variance. There is no overnight move: each day opens at the previous close.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from volforecast.types import check_variance

STEPS_PER_DAY = 78
"""Five-minute steps in a trading day of six and a half hours."""


@dataclass(frozen=True)
class VarianceSettings:
    """A two-state Markov chain sets the level and an AR(1) moves around it.

    log variance on day t = log(level of the state on day t) + x_t
    x_t = persistence * x_{t-1} + shock_sd * normal noise
    """

    calm_level: float = 0.10**2 / 252
    turbulent_level: float = 0.35**2 / 252
    stay_calm: float = 0.99
    stay_turbulent: float = 0.97
    persistence: float = 0.95
    shock_sd: float = 0.10


@dataclass(frozen=True)
class SimulatedMarket:
    """One simulated asset. Every table has the same dates.

    ``intraday_returns`` has one row per day and one column per step. Each row
    adds up to that day's open-to-close log return.
    """

    prices: pd.DataFrame
    intraday_returns: pd.DataFrame
    true_variance: pd.Series
    turbulent: pd.Series


def simulate_market(
    n_days: int, seed: int, settings: VarianceSettings | None = None
) -> SimulatedMarket:
    """Simulate one asset. The same arguments always give the same result."""
    variance_seed, price_seed = np.random.SeedSequence(seed).spawn(2)
    true_variance, turbulent = simulate_variance(n_days, variance_seed, settings)
    prices, intraday_returns = simulate_prices(true_variance, price_seed)
    return SimulatedMarket(prices, intraday_returns, true_variance, turbulent)


def simulate_variance(
    n_days: int,
    seed: int | np.random.SeedSequence,
    settings: VarianceSettings | None = None,
) -> tuple[pd.Series, pd.Series]:
    """Return the true daily variance and whether each day is turbulent."""
    s = settings or VarianceSettings()
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2000-01-03", periods=n_days)

    # Day 0 comes from the long-run distribution of the chain and of the AR(1).
    leave_calm, leave_turbulent = 1 - s.stay_calm, 1 - s.stay_turbulent
    turbulent = np.empty(n_days, dtype=bool)
    state = rng.random() < leave_calm / (leave_calm + leave_turbulent)
    deviation = np.empty(n_days)
    x = rng.normal(scale=s.shock_sd / np.sqrt(1 - s.persistence**2))
    for day in range(n_days):
        turbulent[day] = state
        deviation[day] = x
        stay = s.stay_turbulent if state else s.stay_calm
        state = state if rng.random() < stay else not state
        x = s.persistence * x + rng.normal(scale=s.shock_sd)

    level = np.where(turbulent, s.turbulent_level, s.calm_level)
    variance = pd.Series(level * np.exp(deviation), index=dates, name="variance")
    return variance, pd.Series(turbulent, index=dates, name="turbulent")


def simulate_prices(
    variance: pd.Series,
    seed: int | np.random.SeedSequence,
    steps_per_day: int = STEPS_PER_DAY,
    first_open: float = 100.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return daily prices and intraday log returns for a given true variance.

    The high and low are those of the continuous path, not the largest and
    smallest of the simulated steps, which would understate the daily range.
    Between two steps the path is a Brownian bridge, whose maximum has a known
    distribution. The maximum and minimum of one step are drawn independently.
    That is an approximation, and it matters only on days when the high and the
    low fall in the same step.
    """
    check_variance(variance)
    rng = np.random.default_rng(seed)
    shape = (len(variance), steps_per_day)
    step_variance = variance.to_numpy(dtype=float)[:, None] / steps_per_day
    returns = rng.normal(size=shape) * np.sqrt(step_variance)

    # Log prices relative to the open of each day, at both ends of every step.
    end = returns.cumsum(axis=1)
    start = end - returns
    middle = (start + end) / 2
    # 1 - random() lies in (0, 1], so the logarithm is always finite.
    up, down = (
        np.sqrt(returns**2 - 2 * step_variance * np.log(1 - rng.random(shape))) / 2
        for _ in range(2)
    )
    high = (middle + up).max(axis=1)
    low = (middle - down).min(axis=1)

    close = np.log(first_open) + end[:, -1].cumsum()
    open_ = np.concatenate([[np.log(first_open)], close[:-1]])
    prices = pd.DataFrame(
        {
            "open": np.exp(open_),
            "high": np.exp(open_ + high),
            "low": np.exp(open_ + low),
            "close": np.exp(close),
        },
        index=variance.index,
    )
    # Rounding can leave the high or low a hair inside the open or close.
    prices["high"] = prices[["open", "high", "close"]].max(axis=1)
    prices["low"] = prices[["open", "low", "close"]].min(axis=1)
    return prices, pd.DataFrame(returns, index=variance.index)
