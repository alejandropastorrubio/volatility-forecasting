"""The interfaces every module of the project shares.

Four tables and two protocols:

- prices: one DataFrame per asset with the columns in ``PRICE_COLUMNS``.
- variance: a Series of daily variance, not annualised, on the same dates.
- history: prices plus a ``variance`` column. It is all a model may see.
- forecasts: one row per forecast, with the columns in ``FORECAST_COLUMNS``.
- ``Forecaster``: what a model of one asset must implement.
- ``GroupForecaster``: the same for a model that learns from several assets.

Returns are natural-log returns as decimals, so a 1% daily move has variance
0.0001. Dates are timezone-naive, at midnight and strictly ascending.

Variance covers the day from open to close. It leaves out the move from one
close to the next open, because range and intraday measures cannot see it. A
model that works with returns must use log(close / open), or its forecasts will
be on a different scale from the variance it is judged against.

The ``check_*`` functions raise ``ValueError`` with the first problem they find
and return their argument, so they can wrap an expression.
"""

from collections.abc import Mapping
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd

HORIZONS = (1, 5, 22)
"""Forecast horizons in trading days: one day, one week and one month."""

PRICE_COLUMNS = ("open", "high", "low", "close")
HISTORY_COLUMNS = (*PRICE_COLUMNS, "variance")
FORECAST_COLUMNS = ("asset", "date", "horizon", "model", "forecast", "realised")


@runtime_checkable
class Forecaster(Protocol):
    """A model that forecasts variance from a history that ends at time t.

    ``history`` has the columns in ``HISTORY_COLUMNS``. Its last row is day t,
    and the caller never passes anything later.

    A model that forecasts several horizons in one pass can also have
    ``predict_all(history, horizons)``, with the list of the same forecasts. The
    walk-forward uses it when it is there, to save time.

    ``runtime_checkable`` only checks that the methods exist, not their
    signatures or results.
    """

    def fit(self, history: pd.DataFrame) -> None:
        """Estimate the parameters for every horizon in ``HORIZONS``."""
        ...

    def predict(self, history: pd.DataFrame, horizon: int) -> float:
        """Forecast the mean of ``variance`` over days t+1 to t+horizon.

        The result must be above zero. A model that can go below, such as a
        linear regression, needs its own floor.

        ``history`` may be longer than the one passed to ``fit``: parameters
        stay fixed between refits while the data moves on.
        """
        ...


@runtime_checkable
class GroupForecaster(Protocol):
    """A model that learns from every asset of a group at once.

    The rules of ``Forecaster`` hold for every history. All of them end on the
    same date, or before it if an asset has no row for that date.
    """

    def fit(self, histories: Mapping[str, pd.DataFrame]) -> None:
        """Estimate the parameters for every asset and horizon."""
        ...

    def predict(self, asset: str, history: pd.DataFrame, horizon: int) -> float:
        """Forecast one asset from its own history, as ``Forecaster`` does."""
        ...


def check_dates(index: pd.Index) -> None:
    if not isinstance(index, pd.DatetimeIndex):
        raise ValueError("the index must be a DatetimeIndex")
    if index.tz is not None:
        raise ValueError("dates must be timezone-naive")
    if index.hasnans:
        raise ValueError("the index has missing dates")
    # With numpy and not with index.normalize(), which takes ten times as long.
    # This runs before every forecast, and there are hundreds of thousands.
    dates = index.to_numpy()
    if (dates != dates.astype("datetime64[D]")).any():
        raise ValueError("dates must be at midnight")
    if not index.is_unique:
        raise ValueError("the index has repeated dates")
    if not index.is_monotonic_increasing:
        raise ValueError("dates must be in ascending order")


def check_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Check a price table: columns, dates, positive values and high/low bounds."""
    _check_columns(prices, PRICE_COLUMNS)
    check_dates(prices.index)
    _check_ohlc(prices)
    return prices


def check_variance(variance: pd.Series) -> pd.Series:
    """Check a daily variance series: dates, and finite values of zero or more."""
    check_dates(variance.index)
    _check_variance_values(variance)
    return variance


def make_history(prices: pd.DataFrame, variance: pd.Series) -> pd.DataFrame:
    """Join prices and variance into the table that models receive.

    Both must have exactly the same dates. Aligning them silently could shift
    one against the other, which is a way to leak the future.
    """
    check_prices(prices)
    check_variance(variance)
    if not prices.index.equals(variance.index):
        raise ValueError("prices and variance must have the same dates")
    return prices.loc[:, list(PRICE_COLUMNS)].assign(variance=variance)


def check_history(history: pd.DataFrame) -> pd.DataFrame:
    """Check the table that models receive."""
    _check_columns(history, HISTORY_COLUMNS)
    check_dates(history.index)
    _check_ohlc(history)
    _check_variance_values(history["variance"])
    return history


def check_forecasts(forecasts: pd.DataFrame) -> pd.DataFrame:
    """Check a forecast table.

    Forecasts must be strictly positive because QLIKE divides by them. All
    models must share the realised value of an asset, date and horizon. It may be
    zero: a loss that cannot handle that must say so itself.
    """
    _check_columns(forecasts, FORECAST_COLUMNS)
    keys = ["asset", "date", "horizon", "model"]
    if forecasts[keys].isna().any(axis=None):
        raise ValueError("asset, date, horizon and model cannot be missing")
    if forecasts.duplicated(keys).any():
        raise ValueError("there is more than one forecast for the same key")
    if not pd.api.types.is_datetime64_dtype(forecasts["date"]):
        raise ValueError("date must hold timezone-naive datetimes")
    if (forecasts["date"] != forecasts["date"].dt.normalize()).any():
        raise ValueError("dates must be at midnight")
    horizon = forecasts["horizon"]
    if not pd.api.types.is_integer_dtype(horizon) or (horizon < 1).any():
        raise ValueError("horizon must be a whole number of days, one or more")
    values = forecasts[["forecast", "realised"]].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("forecast or realised has missing or infinite values")
    if (forecasts["forecast"] <= 0).any():
        raise ValueError("forecasts must be positive")
    if (forecasts["realised"] < 0).any():
        raise ValueError("realised variance cannot be negative")
    targets = forecasts.groupby(["asset", "date", "horizon"])["realised"]
    if (targets.max() != targets.min()).any():
        raise ValueError("models are compared with different realised values")
    return forecasts


def _check_columns(table: pd.DataFrame, expected: tuple[str, ...]) -> None:
    if tuple(table.columns) != expected:
        raise ValueError(f"columns must be {expected}, got {tuple(table.columns)}")


def _check_ohlc(table: pd.DataFrame) -> None:
    # The columns are checked already, and the prices are the first ones.
    values = table.iloc[:, : len(PRICE_COLUMNS)].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("prices have missing or infinite values")
    if (values <= 0).any():
        raise ValueError("prices must be positive")
    open_, high, low, close = values.T
    if (high < np.maximum(open_, close)).any():
        raise ValueError("high is below open or close")
    if (low > np.minimum(open_, close)).any():
        raise ValueError("low is above open or close")


def _check_variance_values(variance: pd.Series) -> None:
    values = variance.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("variance has missing or infinite values")
    if (values < 0).any():
        raise ValueError("variance has negative values")
