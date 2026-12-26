"""Heterogeneous autoregression of daily variance (HAR-RV, Corsi 2009)."""

import numpy as np
import pandas as pd

from volforecast.targets import forward_mean_variance
from volforecast.types import HORIZONS, check_history

WINDOWS = {"daily": 1, "weekly": 5, "monthly": 22}
"""Trading days in the average behind each feature."""

LONGEST_WINDOW = max(WINDOWS.values())


def har_features(variance: pd.Series) -> pd.DataFrame:
    """Mean variance over the last 1, 5 and 22 days, day t included.

    The first 21 rows are missing because their month is not complete.
    """
    values = variance.to_numpy(dtype=float)
    features = np.full((len(values), len(WINDOWS)), np.nan)
    for column, days in enumerate(WINDOWS.values()):
        if len(values) >= days:
            windows = np.lib.stride_tricks.sliding_window_view(values, days)
            features[days - 1 :, column] = windows.mean(axis=1)
    return pd.DataFrame(features, index=variance.index, columns=list(WINDOWS))


class HAR:
    """One linear regression per horizon, fitted by ordinary least squares.

        mean variance over t+1..t+h =
            intercept + b_d * daily_t + b_w * weekly_t + b_m * monthly_t

    Each horizon has its own coefficients (a direct forecast), so nothing is
    iterated. With a history that ends at day T, the regression for horizon h
    uses the days up to T-h, the last one whose target is known.

    Everything is in units of variance, not volatility or logs, because the
    target is a mean of variances. No correction for the bias of a transformed
    forecast is needed, but turbulent days weigh more in the fit.

    A linear forecast can fall to zero or below. Each horizon has a floor: the
    smallest positive target it was fitted on. The model never forecasts a calmer
    period than any it has seen. There is no cap on the way up.

    After ``fit``, ``coefficients`` has one row per horizon and ``floors`` one
    value per horizon. A forecast equal to its floor is one the floor changed.
    """

    def __init__(self) -> None:
        self.coefficients: pd.DataFrame | None = None
        self.floors: pd.Series | None = None

    def fit(self, history: pd.DataFrame) -> None:
        variance = check_history(history)["variance"]
        features = har_features(variance)
        coefficients, floors = {}, {}
        for horizon in HORIZONS:
            target = forward_mean_variance(variance, horizon)
            known = features["monthly"].notna() & target.notna()
            coefficients[horizon], floors[horizon] = self._estimate(
                features[known].to_numpy(), target[known].to_numpy()
            )
        columns = ["intercept", *WINDOWS]
        self.coefficients = pd.DataFrame.from_dict(
            coefficients, orient="index", columns=columns
        )
        self.floors = pd.Series(floors)

    def predict(self, history: pd.DataFrame, horizon: int) -> float:
        if self.coefficients is None or self.floors is None:
            raise RuntimeError("call fit before predict")
        if horizon not in self.coefficients.index:
            raise ValueError(f"horizon must be one of {HORIZONS}")
        if len(history) < LONGEST_WINDOW:
            raise ValueError(f"the history needs {LONGEST_WINDOW} days or more")
        recent = check_history(history)["variance"].iloc[-LONGEST_WINDOW:]
        today = har_features(recent).iloc[-1].to_numpy()
        intercept, *slopes = self.coefficients.loc[horizon]
        return float(max(intercept + today @ slopes, self.floors[horizon]))

    def _estimate(
        self, features: np.ndarray, target: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """Return the intercept and slopes, and the smallest positive target."""
        if len(target) <= features.shape[1] + 1:
            raise ValueError("the history is too short to fit every horizon")
        positive = target[target > 0]
        if not len(positive):
            raise ValueError("the history has no target above zero")
        coefficients, *_ = np.linalg.lstsq(with_intercept(features), target)
        return coefficients, float(positive.min())


def with_intercept(features: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(features)), features])
