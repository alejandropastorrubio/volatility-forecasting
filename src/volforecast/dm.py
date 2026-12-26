"""Diebold-Mariano test: do two models have the same expected loss?

The test divides the mean loss difference by its standard error. The hard part
is the standard error. A forecast for the next 22 days made every day shares 21
days with the one made the day before, so loss differences are autocorrelated,
and the usual standard error of a mean is far too small.

The textbook answer adds up the first horizon - 1 autocovariances and applies the
correction of Harvey, Leybourne and Newbold (1997). It has two problems here:

- It assumes the autocorrelation ends where the overlap ends. If a model's
  errors last for days or weeks, it does not, even at a horizon of one day.
- The estimated variance can be zero or negative.

This module uses the equal-weighted cosine estimator instead, which Lazarus,
Lewis, Stock and Watson (2018, "HAR Inference: Recommendations for Practice")
recommend for tests of a single mean. It projects the differences on slow cosine
waves and averages the squares, so it cannot be negative. With k waves the
statistic is compared with a t distribution with k degrees of freedom, which
accounts for the noise in the variance estimate.

Their rule is k = 0.4 n^(2/3). ``cosine_terms`` adds two caps, both choices of
this project:

- k is at most n / (2 horizon). Every wave then lasts at least four horizons, too
  slow for the overlap to flatten it much.
- k is at most ``MAX_TERMS``. With 2,600 days the rule gives 76 waves, and the
  fastest of them last ten weeks. If a model stays too high or too low for
  months, those fast waves are smaller than the slow ones, so the standard error
  comes out too small. The autocorrelation of the loss differences does not
  reveal it: the noise of each day hides it.

From 528 days on, the second cap is the lowest limit at every horizon up to 22
days, so the horizon no longer changes the test.

``python -m volforecast.dm_simulation`` measures how often the test rejects when
two models are equally good, next to the textbook version.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy import fft, stats

MAX_TERMS = 12
"""Most cosine waves in the standard error. Chosen on simulated losses, before any
result on real prices.

With 2,500 days and errors that have an autocorrelation of 0.99 from one day to
the next, the rule without this cap rejects equal models about a quarter of the
time at the 5% level. The price of the cap is a little power."""

ROUNDING = 1e-9
"""A gap below this share of the day's loss, or of a typical loss, is rounding.

A squared error can multiply the rounding of a forecast a hundred times or more,
so the limit is far above the precision of the numbers."""


@dataclass(frozen=True)
class DMResult:
    """Result of a two-sided Diebold-Mariano test of model A against model B."""

    mean_difference: float
    """Mean loss of A minus mean loss of B. Below zero, A is better."""
    standard_error: float
    statistic: float
    p_value: float
    degrees_of_freedom: int


def diebold_mariano(
    loss_a: ArrayLike,
    loss_b: ArrayLike,
    horizon: int,
    max_terms: float = MAX_TERMS,
) -> DMResult:
    """Test whether two models have the same expected loss.

    Pass one loss per forecast for one asset, in date order, with a forecast made
    every day. ``horizon`` is the number of days each forecast covers. The order
    is checked when both losses are a Series, whose index must be ascending.

    ``max_terms`` is there to see how much a result depends on that cap, with
    ``math.inf`` for none. Every published test uses the default.

    Two models with the same losses give a statistic of 0 and a p-value of 1. A
    difference that is constant but not zero has no variance to test against, so
    it raises ``ValueError``.
    """
    if isinstance(loss_a, pd.Series) and isinstance(loss_b, pd.Series):
        if not loss_a.index.equals(loss_b.index):
            raise ValueError("the two losses must have the same index")
        if not loss_a.index.is_monotonic_increasing or not loss_a.index.is_unique:
            raise ValueError("losses must be in date order, one per date")
    loss_a = np.asarray(loss_a, dtype=float)
    loss_b = np.asarray(loss_b, dtype=float)
    if loss_a.ndim != 1 or loss_a.shape != loss_b.shape:
        raise ValueError("losses must be one-dimensional and of the same length")
    if not (np.isfinite(loss_a).all() and np.isfinite(loss_b).all()):
        raise ValueError("losses have missing or infinite values")
    terms = cosine_terms(len(loss_a), horizon, max_terms)

    difference = loss_a - loss_b
    if not difference.any():
        return DMResult(0.0, 0.0, 0.0, 1.0, terms)
    # Day by day, so that one day with a huge loss cannot hide the others. The
    # median covers days when a loss is near zero but the numbers behind it are
    # not. It skips zeros, which mark the days outside the period under test.
    size = np.maximum(np.abs(loss_a), np.abs(loss_b))
    rounding = ROUNDING * np.maximum(size, np.median(size[size > 0]))
    if (np.abs(difference) <= rounding).all():
        return DMResult(0.0, 0.0, 0.0, 1.0, terms)
    if (np.abs(difference - np.median(difference)) <= rounding).all():
        raise ValueError("the loss difference is constant, so it cannot be tested")

    mean, standard_error = mean_and_standard_error(difference, horizon, max_terms)
    statistic = mean / standard_error
    p_value = 2 * stats.t.sf(abs(statistic), terms)
    return DMResult(
        float(mean), float(standard_error), float(statistic), float(p_value), terms
    )


def cosine_terms(n: int, horizon: int, max_terms: float = MAX_TERMS) -> int:
    """Number of cosine waves, which is also the degrees of freedom."""
    if horizon < 1:
        raise ValueError("horizon must be one day or more")
    # np.cbrt is exact for perfect cubes: 1000 ** (2 / 3) is just below 100.
    terms = int(min(0.4 * np.cbrt(n) ** 2, n / (2 * horizon), max_terms))
    if terms < 2:
        raise ValueError(f"{n} forecasts are too few to test a horizon of {horizon}")
    return terms


def mean_and_standard_error(
    differences: np.ndarray, horizon: int, max_terms: float = MAX_TERMS
) -> tuple[np.ndarray, np.ndarray]:
    """Mean of autocorrelated loss differences and its standard error.

    Time runs along the first axis. Any other axis is a separate series, which
    lets a simulation test thousands of series at once.
    """
    n = len(differences)
    terms = cosine_terms(n, horizon, max_terms)
    # The orthonormal type 2 transform gives sqrt(n) times the mean first, then
    # sqrt(2 / n) times the sum of x[t] cos(pi j (t + 1/2) / n) for j = 1, 2, ...
    waves = fft.dct(differences, type=2, norm="ortho", axis=0)
    long_run_variance = (waves[1 : terms + 1] ** 2).mean(axis=0)
    return waves[0] / np.sqrt(n), np.sqrt(long_run_variance / n)
