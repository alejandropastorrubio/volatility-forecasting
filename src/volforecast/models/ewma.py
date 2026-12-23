"""Exponentially weighted moving average of daily variance (RiskMetrics)."""

import pandas as pd

from volforecast.types import check_history

RISKMETRICS_DECAY = 0.94
"""The decay RiskMetrics uses for daily data."""


class EWMA:
    """The RiskMetrics recursion, run on the ``variance`` column.

        forecast_{t+1} = decay * forecast_t + (1 - decay) * variance_t

    RiskMetrics smooths squared daily returns. This class smooths whatever
    variance measure the history holds, so it sees the same data as the other
    models and its forecast is on the scale of the target.

    The recursion starts at the variance of the first day, which keeps a weight
    of decay^(n-1) after n days: 27% after 22 days and 0.2% after 100 with a
    decay of 0.94.

    The forecast is the same for every horizon, because the model has no level
    to return to: the expected variance of each future day is that of tomorrow.

    The decay is fixed, not estimated, so ``fit`` only checks the history. The
    forecast is a weighted mean of past variances, so it is above zero without a
    floor unless every day has zero variance. That history is refused.
    """

    def __init__(self, decay: float = RISKMETRICS_DECAY) -> None:
        if not 0 <= decay < 1:
            raise ValueError("decay must be at least 0 and below 1")
        self.decay = decay

    def fit(self, history: pd.DataFrame) -> None:
        check_history(history)

    def predict(self, history: pd.DataFrame, horizon: int) -> float:
        if horizon < 1:
            raise ValueError("horizon must be one day or more")
        variance = check_history(history)["variance"]
        if not (variance > 0).any():
            raise ValueError("the history has no day with variance above zero")
        smoothed = variance.ewm(alpha=1 - self.decay, adjust=False).mean()
        return float(smoothed.iloc[-1])
