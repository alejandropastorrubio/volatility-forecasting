"""The quantity every model forecasts, defined once so no model redefines it."""

import numpy as np
import pandas as pd

from volforecast.types import check_variance


def forward_mean_variance(variance: pd.Series, horizon: int) -> pd.Series:
    """Mean daily variance over days t+1 to t+horizon, indexed by t.

    The value at t is known only at the close of day t+horizon. When fitting on
    a history that ends at day T, use the targets dated T-horizon or earlier.
    Passing the variance up to T gives exactly those: the last ``horizon``
    values are missing because their window is not complete.
    """
    check_variance(variance)
    if horizon < 1:
        raise ValueError("horizon must be one day or more")
    target = np.full(len(variance), np.nan)
    if len(variance) > horizon:
        after_today = variance.to_numpy(dtype=float)[1:]
        windows = np.lib.stride_tricks.sliding_window_view(after_today, horizon)
        target[:-horizon] = windows.mean(axis=1)
    return pd.Series(target, index=variance.index, name="target")
