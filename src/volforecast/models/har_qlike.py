"""HAR fitted on QLIKE, the loss the networks are trained on."""

import numpy as np

from volforecast.losses import qlike
from volforecast.models.har import HAR, with_intercept

SMALLEST_GAIN = 1e-10
"""The search stops when no step lowers the mean loss by more than this."""

STEP_SIZES = 0.5 ** np.arange(20)


class HARQLIKE(HAR):
    """The regression of ``HAR``, fitted by QLIKE instead of least squares.

    The networks are trained on QLIKE and ``HAR`` is not, so a network could beat
    it on QLIKE because of the loss and not because of the model. This one takes
    that explanation away. The inputs, the days used for fitting, the floor and
    ``predict`` are those of ``HAR``. Only the coefficients differ.

    They minimise the mean QLIKE of the forecasts of ``predict``, floor included,
    on the days used for fitting. Least squares looks for the same conditional
    mean, but a few turbulent days decide its fit. QLIKE looks at the ratio of
    target to forecast, so calm days count as much as turbulent ones.

    The loss can have several minima, mostly after one extreme day. The search
    therefore starts from the least squares fit and from three forecasts that
    follow the last day, week and month. It keeps the best result, so on the days
    used for fitting QLIKE is never above that of ``HAR``.
    """

    def _estimate(
        self, features: np.ndarray, target: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """Return the intercept and slopes, and the smallest positive target."""
        least_squares, floor = super()._estimate(features, target)
        level = np.full((features.shape[1], 1), 0.1 * target.mean())
        follow_one_input = np.hstack([level, 0.9 * np.eye(features.shape[1])])
        design = with_intercept(features)
        found = [
            _search(start, design, target, floor)
            for start in (least_squares, *follow_one_input)
        ]
        best, _ = min(found, key=lambda result: result[1])
        return best, floor


def _search(
    coefficients: np.ndarray, design: np.ndarray, target: np.ndarray, floor: float
) -> tuple[np.ndarray, float]:
    """Return a minimum of the mean QLIKE near the start, and the loss there.

    Each step is the least squares regression of the errors on the inputs, with
    every day weighted by one over its squared forecast (Fisher scoring). Days on
    the floor have no weight, because a small change in the coefficients does not
    move them. A step that does not lower the loss is halved until it does.
    """

    def mean_loss(coefficients: np.ndarray) -> float:
        return qlike(target, np.maximum(design @ coefficients, floor)).mean()

    loss = mean_loss(coefficients)
    while True:
        linear = design @ coefficients
        root_weight = (linear > floor) / np.maximum(linear, floor)
        step, *_ = np.linalg.lstsq(
            design * root_weight[:, None], (target - linear) * root_weight
        )
        for size in STEP_SIZES:
            closer = coefficients + size * step
            closer_loss = mean_loss(closer)
            if closer_loss < loss - SMALLEST_GAIN:
                break
        else:
            return coefficients, loss
        coefficients, loss = closer, closer_loss
