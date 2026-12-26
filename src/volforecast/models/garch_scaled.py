"""GARCH(1,1) moved to the scale of the variance it is judged against.

GARCH forecasts squared open-to-close returns. The target is another measure of
the same day, such as realised variance from 5-minute returns, and its mean can
be higher or lower: noise in traded prices raises it, for example. Plain GARCH
carries that gap as a bias in every forecast, which has nothing to do with how
well it follows the variance over time.
"""

import pandas as pd

from volforecast.models.garch import GARCH, open_to_close_returns


class ScaledGARCH(GARCH):
    """GARCH(1,1) times one number, measured on the days it is fitted on.

        ratio = mean variance / mean squared open-to-close return

    The parameters are those of ``GARCH``, so the two forecasts differ by the
    ratio alone. It stays fixed between refits, like the parameters.

    A few extreme days weigh a lot in both means, so the ratio is a noisy
    number in a short window. It is one constant: it cannot follow a gap that
    changes over time.
    """

    def __init__(self) -> None:
        super().__init__()
        self.ratio: float | None = None

    def fit(self, history: pd.DataFrame) -> None:
        super().fit(history)
        squared = open_to_close_returns(history) ** 2
        variance = history["variance"].to_numpy(dtype=float)
        if not (variance > 0).any():
            raise ValueError("the history has no day with variance above zero")
        self.ratio = float(variance.mean() / squared.mean())

    def predict(self, history: pd.DataFrame, horizon: int) -> float:
        forecast = super().predict(history, horizon)
        if self.ratio is None:
            raise RuntimeError("call fit before predict")
        return self.ratio * forecast
