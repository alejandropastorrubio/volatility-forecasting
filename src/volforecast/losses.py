"""Loss functions, one value per forecast. Lower is better.

Both take the realised variance first and the forecast second, and return an
array of the same shape. For either loss, the constant forecast with the lowest
average loss is the average of the realised variance. A noisy but unbiased
measure of variance therefore does not favour a model that is biased.
"""

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike


def squared_error(realised: ArrayLike, forecast: ArrayLike) -> np.ndarray:
    """Squared error. Its average is the MSE.

    Errors grow with the level of variance, so a few turbulent days can decide
    the average.
    """
    realised, forecast = _check(realised, forecast)
    return (realised - forecast) ** 2


def qlike(realised: ArrayLike, forecast: ArrayLike) -> np.ndarray:
    """QLIKE: log(forecast) + realised / forecast.

    It punishes a forecast that is too low more than one that is too high by the
    same factor.

    Another common form is realised / forecast - log(realised / forecast) - 1.
    It differs by a term that depends only on the realised variance, so the
    difference between two models is the same in both. That form is infinite when
    the realised variance is zero, which happens on real days: a range is zero
    when the price does not move. This form stays finite, so no day has to be
    dropped or replaced by a small number. Dropping those days would favour
    models that forecast too high.

    The price is that the level has no meaning: it can be negative, and it moves
    with the units and with the asset. Report the difference from a baseline
    model, never the average alone or a ratio of averages.
    """
    realised, forecast = _check(realised, forecast)
    return np.log(forecast) + realised / forecast


def _check(realised: ArrayLike, forecast: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    pandas_types = (pd.Series, pd.DataFrame)
    if isinstance(realised, pandas_types) and isinstance(forecast, pandas_types):
        if not realised.index.equals(forecast.index):
            raise ValueError("realised and forecast must have the same index")
    realised = np.asarray(realised, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    if realised.shape != forecast.shape:
        raise ValueError("realised and forecast must have the same shape")
    if not (np.isfinite(realised).all() and np.isfinite(forecast).all()):
        raise ValueError("realised or forecast has missing or infinite values")
    if (realised < 0).any():
        raise ValueError("realised variance cannot be negative")
    if (forecast <= 0).any():
        raise ValueError("forecasts must be positive")
    return realised, forecast
