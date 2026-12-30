"""HAR on logarithms with one set of coefficients for every asset of a group."""

from collections.abc import Mapping

import numpy as np
import pandas as pd

from volforecast.models.har import LONGEST_WINDOW, WINDOWS, har_features, with_intercept
from volforecast.targets import forward_mean_variance
from volforecast.types import HORIZONS, check_history


class PooledHARLog:
    """Follows ``types.GroupForecaster``.

    The variance of each asset is divided by its mean over the training days.
    After that the assets are on one scale, and a single regression fits all of
    their days. The regression and the correction of the level are those of
    ``HARLog``.

    A network trained on many assets has more data than a model of one asset. This
    is the classic model with the same advantage: without it, a win of the network
    could come from the data and not from the network.
    """

    def __init__(self) -> None:
        self.coefficients: pd.DataFrame | None = None
        """One row per horizon, in logarithms and without the correction."""
        self.corrections: dict[int, float] = {}
        self.levels: dict[str, float] = {}
        self.smallest: dict[str, float] = {}
        """Smallest positive day of each asset, on the common scale."""

    def fit(self, histories: Mapping[str, pd.DataFrame]) -> None:
        scaled = {}
        levels, smallest = {}, {}
        for asset, history in histories.items():
            variance = check_history(history)["variance"]
            if not (variance > 0).any():
                raise ValueError(f"the variance of {asset} is zero on every day")
            levels[asset] = float(variance.mean())
            scaled[asset] = variance / levels[asset]
            smallest[asset] = float(scaled[asset][variance > 0].min())
        coefficients, corrections = {}, {}
        for horizon in HORIZONS:
            designs, targets, logs = [], [], []
            for asset, variance in scaled.items():
                features = har_features(variance)
                target = forward_mean_variance(variance, horizon)
                known = features["monthly"].notna() & target.notna()
                designs.append(_log(features[known], smallest[asset]))
                logs.append(_log(target[known], smallest[asset]))
                targets.append(target[known].to_numpy())
            design, target = (
                with_intercept(np.concatenate(designs)),
                np.concatenate(logs),
            )
            if len(target) <= design.shape[1]:
                raise ValueError("the histories are too short to fit every horizon")
            fitted, *_ = np.linalg.lstsq(design, target)
            coefficients[horizon] = fitted
            ratio = np.concatenate(targets) / np.exp(design @ fitted)
            corrections[horizon] = float(ratio.mean())
        self.coefficients = pd.DataFrame.from_dict(
            coefficients, orient="index", columns=["intercept", *WINDOWS]
        )
        self.corrections = corrections
        self.levels, self.smallest = levels, smallest

    def predict(self, asset: str, history: pd.DataFrame, horizon: int) -> float:
        if self.coefficients is None:
            raise RuntimeError("call fit before predict")
        if asset not in self.levels:
            raise ValueError(f"the model was fitted without {asset}")
        if horizon not in self.coefficients.index:
            raise ValueError(f"horizon must be one of {HORIZONS}")
        if len(history) < LONGEST_WINDOW:
            raise ValueError(f"the history needs {LONGEST_WINDOW} days or more")
        recent = check_history(history)["variance"].iloc[-LONGEST_WINDOW:]
        today = har_features(recent / self.levels[asset]).iloc[-1]
        intercept, *slopes = self.coefficients.loc[horizon]
        log_forecast = intercept + _log(today, self.smallest[asset]) @ slopes
        return float(
            self.levels[asset] * self.corrections[horizon] * np.exp(log_forecast)
        )


def _log(values: pd.DataFrame | pd.Series, smallest: float) -> np.ndarray:
    return np.log(np.maximum(values.to_numpy(dtype=float), smallest))
