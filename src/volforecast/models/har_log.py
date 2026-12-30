"""HAR on logarithms of variance, with a correction of the level."""

import numpy as np
import pandas as pd

from volforecast.models.har import LONGEST_WINDOW, WINDOWS, har_features, with_intercept
from volforecast.targets import forward_mean_variance
from volforecast.types import HORIZONS, check_history


class HARLog:
    """The regression of ``HAR``, with every variable in logarithms.

        log(mean variance over t+1..t+h) = intercept
            + b_d * log(daily_t) + b_w * log(weekly_t) + b_m * log(monthly_t)

    The three averages are those of ``HAR``, and the logarithm comes after the
    average, as it does in the target. Each horizon has its own coefficients,
    fitted by least squares on the same days as in ``HAR``.

    In logarithms the errors on calm and turbulent days are closer in size, so a
    few turbulent days do not decide the coefficients. The effect of each average
    is a power: the inputs multiply each other instead of adding up.

    **The correction.** The exponential of a forecast of the logarithm is too low
    on average, because the mean of a variable is above the exponential of the
    mean of its logarithm. So the forecast is multiplied by the mean of target /
    exp(fitted logarithm) over the days used for fitting, the smearing estimate of
    Duan (1983). It does not assume normal errors, as the usual formula does,
    exp(residual variance / 2). It is also the multiplier with the lowest mean
    QLIKE on those days.

    It gives the right mean if the errors are alike on calm and turbulent days. If
    they are more skewed on calm days, the mean forecast is too high: by 1%, 5% and
    8% at 1, 5 and 22 days on simulated prices, as ``tests/test_har_log.py`` shows.

    **Days close to zero.** The forecast is above zero without a floor, but zero
    has no logarithm. So any average below the smallest positive daily variance
    seen in ``fit`` counts as that one. One very calm day, such as a short session
    before a holiday, lowers the next forecasts much more than in ``HAR``.

    After ``fit``, ``coefficients`` has one row per horizon, in logarithms and
    without the correction. ``corrections`` has one multiplier per horizon.
    """

    def __init__(self) -> None:
        self.coefficients: pd.DataFrame | None = None
        self.corrections: pd.Series | None = None
        self.smallest: float | None = None

    def fit(self, history: pd.DataFrame) -> None:
        variance = check_history(history)["variance"]
        features = har_features(variance)
        smallest = variance[variance > 0].min()
        coefficients, corrections = {}, {}
        for horizon in HORIZONS:
            target = forward_mean_variance(variance, horizon)
            known = features["monthly"].notna() & target.notna()
            if known.sum() <= len(WINDOWS) + 1:
                raise ValueError("the history is too short to fit every horizon")
            if not (target[known] > 0).any():
                raise ValueError("the history has no target above zero")
            design = with_intercept(_log(features[known], smallest))
            fitted, *_ = np.linalg.lstsq(design, _log(target[known], smallest))
            coefficients[horizon] = fitted
            # The target itself, not its floor, so a day of zero counts as zero.
            corrections[horizon] = np.mean(target[known] / np.exp(design @ fitted))
        self.coefficients = pd.DataFrame.from_dict(
            coefficients, orient="index", columns=["intercept", *WINDOWS]
        )
        self.corrections = pd.Series(corrections)
        self.smallest = float(smallest)

    def predict(self, history: pd.DataFrame, horizon: int) -> float:
        if self.coefficients is None or self.corrections is None:
            raise RuntimeError("call fit before predict")
        if horizon not in self.coefficients.index:
            raise ValueError(f"horizon must be one of {HORIZONS}")
        if len(history) < LONGEST_WINDOW:
            raise ValueError(f"the history needs {LONGEST_WINDOW} days or more")
        recent = check_history(history)["variance"].iloc[-LONGEST_WINDOW:]
        today = _log(har_features(recent).iloc[-1], self.smallest)
        intercept, *slopes = self.coefficients.loc[horizon]
        return float(self.corrections[horizon] * np.exp(intercept + today @ slopes))


def _log(values: pd.DataFrame | pd.Series, smallest: float) -> np.ndarray:
    return np.log(np.maximum(values.to_numpy(dtype=float), smallest))
