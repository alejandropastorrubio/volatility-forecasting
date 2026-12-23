"""GARCH(1,1), fitted by Gaussian quasi maximum likelihood.

The variance of day t+1 depends on the return and the variance of day t:

    variance[t+1] = omega + alpha * return[t]**2 + beta * variance[t]

with omega > 0, alpha >= 0, beta >= 0 and alpha + beta < 1. The sum alpha + beta
is the persistence: how much of a shock to the variance is left a day later.

The model sees daily returns only, from open to close, and ignores the
``variance`` column. That is the classic GARCH, and it puts the model at a
disadvantage against those that read a range or intraday measure. The mean
return is taken as zero: over one day it is small next to the noise.
"""

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter

from volforecast.types import check_history

MIN_DAYS = 250
"""Shortest history the model accepts, about one trading year.

With less, many estimates end at a limit of the search instead of a maximum, and
the starting variance still weighs on the forecast.
"""

MAX_PERSISTENCE = 0.9999
"""Upper limit of alpha + beta. Half of a shock is still left after 27 years."""

MIN_OMEGA, MAX_OMEGA = 1e-8, 2.0
"""Limits of omega, as shares of the mean squared return.

The lower one keeps every forecast above zero, even after years without a price
move. The upper one only stops the search from running away: a constant variance
needs a share of one.
"""

STARTS = ((0.95, 0.1), (0.5, 0.7))
"""Persistence and alpha's share of it where the search starts.

The likelihood can have more than one peak. The first start suits the slow decay
of daily returns, the second a variance that reacts strongly and forgets fast.
"""


@dataclass(frozen=True)
class GARCHParameters:
    """Parameters in the units of the returns, so omega is a daily variance."""

    omega: float
    alpha: float
    beta: float


class GARCH:
    """GARCH(1,1) behind the ``Forecaster`` interface.

    After ``fit``, ``parameters`` holds the estimates and ``converged`` says
    whether the optimiser reached a maximum of the likelihood.
    """

    def __init__(self) -> None:
        self.parameters: GARCHParameters | None = None
        self.converged = False

    def fit(self, history: pd.DataFrame) -> None:
        """Estimate omega, alpha and beta. One fit serves every horizon.

        Raises ``ValueError`` if no day has a price move. If the optimiser stops
        early, it keeps the best parameters found, sets ``converged`` to False
        and warns, so one bad refit does not end a long evaluation but is not
        hidden either.
        """
        self.parameters, self.converged = fit_garch(open_to_close_returns(history))
        if not self.converged:
            last_day = history.index[-1].date()
            warnings.warn(
                f"GARCH did not converge on the history up to {last_day}",
                RuntimeWarning,
                stacklevel=2,
            )

    def predict(self, history: pd.DataFrame, horizon: int) -> float:
        """Forecast the mean variance over days t+1 to t+horizon."""
        if self.parameters is None:
            raise RuntimeError("call fit before predict")
        squared = open_to_close_returns(history) ** 2
        next_variance = variance_path(squared, self.parameters)[-1]
        return mean_of_forecast_path(next_variance, self.parameters, horizon)


def open_to_close_returns(history: pd.DataFrame) -> np.ndarray:
    check_history(history)
    if len(history) < MIN_DAYS:
        raise ValueError(f"GARCH needs {MIN_DAYS} days or more, got {len(history)}")
    prices = history[["open", "close"]].to_numpy(dtype=float)
    return np.log(prices[:, 1] / prices[:, 0])


def variance_path(squared: np.ndarray, parameters: GARCHParameters) -> np.ndarray:
    """Variance of days 1 to n+1 given the squared returns of days 1 to n.

    Day 1 has no past, so it starts at the mean squared return of the sample.
    """
    p = parameters
    start = squared.mean()
    inputs = p.omega + p.alpha * squared
    # lfilter runs the recursion v[t+1] = inputs[t] + beta * v[t] in C.
    later, _ = lfilter([1.0], [1.0, -p.beta], inputs, zi=[p.beta * start])
    return np.concatenate([[start], later])


def mean_of_forecast_path(
    next_variance: float, parameters: GARCHParameters, horizon: int
) -> float:
    """Mean expected variance over the next ``horizon`` days.

    Each day further ahead, the expected variance is omega plus the persistence
    times that of the day before. So the first day keeps a weight of
    persistence**k after k days, and omega enters once for each of those days.
    """
    if horizon < 1:
        raise ValueError("horizon must be one day or more")
    weights = (parameters.alpha + parameters.beta) ** np.arange(horizon)
    omega_weights = weights.cumsum() - weights
    return float((weights * next_variance + omega_weights * parameters.omega).mean())


def fit_garch(returns: np.ndarray) -> tuple[GARCHParameters, bool]:
    """Return the estimates and whether the optimiser converged.

    The returns are scaled to a mean square of one, because the optimiser
    struggles with variances near 0.0001. It then searches over log(omega), the
    persistence and alpha's share of it. In those terms every restriction on the
    parameters is a separate lower or upper limit.
    """
    squared = returns**2
    scale = float(squared.mean())
    if scale == 0:
        raise ValueError("GARCH needs returns that are not all zero")
    squared = squared / scale

    results = [
        minimize(
            _loss_and_gradient,
            np.array([np.log(1 - persistence), persistence, share]),
            args=(squared,),
            jac=True,
            method="L-BFGS-B",
            bounds=[
                (np.log(MIN_OMEGA), np.log(MAX_OMEGA)),
                (0, MAX_PERSISTENCE),
                (0, 1),
            ],
        )
        for persistence, share in STARTS
    ]
    best = min(results, key=lambda result: result.fun)
    scaled = _to_parameters(best.x)
    estimates = GARCHParameters(scaled.omega * scale, scaled.alpha, scaled.beta)
    return estimates, bool(best.success)


def _to_parameters(point: np.ndarray) -> GARCHParameters:
    log_omega, persistence, share = point.tolist()
    return GARCHParameters(
        omega=float(np.exp(log_omega)),
        alpha=persistence * share,
        beta=persistence * (1 - share),
    )


def _loss_and_gradient(
    point: np.ndarray, squared: np.ndarray
) -> tuple[float, np.ndarray]:
    """Mean negative Gaussian log likelihood, without its constant."""
    _, persistence, share = point
    p = _to_parameters(point)
    variance = variance_path(squared, p)[:-1]
    ratio = squared / variance
    loss = (np.log(variance) + ratio).mean() / 2

    # Each day's variance feeds all later ones. Running the recursion backwards
    # adds up those effects, so one pass gives all three derivatives. Day 1 is
    # left out because its variance does not depend on the parameters.
    own_effect = (1 - ratio) / variance / (2 * len(squared))
    effect = lfilter([1.0], [1.0, -p.beta], own_effect[:0:-1])[::-1]
    by_omega = effect.sum()
    by_alpha = effect @ squared[:-1]
    by_beta = effect @ variance[:-1]
    gradient = np.array(
        [
            p.omega * by_omega,
            share * by_alpha + (1 - share) * by_beta,
            persistence * (by_alpha - by_beta),
        ]
    )
    return loss, gradient
