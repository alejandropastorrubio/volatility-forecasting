"""Daily variance estimated from the open, high, low and close.

The three estimators assume that the log price follows a Brownian motion with
constant variance within the day. All cover open to close and ignore the move
between days. Parkinson and Garman-Klass also assume no drift within the day.
Rogers-Satchell does not.

Two limits matter with real prices:

- Prices are seen only when someone trades, so the true high and low are missed
  and all three come out too low. ``tests/test_ranges.py`` shows the size of
  this on simulated prices.
- An estimate can be zero: always when the price does not move, and for
  Rogers-Satchell also when the day opens at its low and closes at its high, or
  the other way round. QLIKE is not defined for a realised variance of zero.
"""

import numpy as np
import pandas as pd

from volforecast.types import check_prices


def parkinson(prices: pd.DataFrame) -> pd.Series:
    """Parkinson (1980): log(high / low)^2 / (4 log 2)."""
    _, high, low, _ = _log_prices(prices)
    return ((high - low) ** 2 / (4 * np.log(2))).rename("parkinson")


def garman_klass(prices: pd.DataFrame) -> pd.Series:
    """Garman and Klass (1980), the short form.

    log(high / low)^2 / 2 - (2 log 2 - 1) log(close / open)^2
    """
    open_, high, low, close = _log_prices(prices)
    estimate = (high - low) ** 2 / 2 - (2 * np.log(2) - 1) * (close - open_) ** 2
    return estimate.rename("garman_klass")


def rogers_satchell(prices: pd.DataFrame) -> pd.Series:
    """Rogers and Satchell (1991).

    log(high / close) log(high / open) + log(low / close) log(low / open)
    """
    open_, high, low, close = _log_prices(prices)
    estimate = (high - close) * (high - open_) + (low - close) * (low - open_)
    return estimate.rename("rogers_satchell")


def _log_prices(prices: pd.DataFrame) -> tuple[pd.Series, ...]:
    check_prices(prices)
    return tuple(np.log(prices[name]) for name in ("open", "high", "low", "close"))
