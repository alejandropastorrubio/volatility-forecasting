"""The model confidence set of Hansen, Lunde and Nason (2011).

Given the losses of several models on the same dates, the method returns a set
that contains every model with the lowest expected loss with probability of at
least 1 - alpha, as the sample grows. It is about the whole group of best
models: with several equally good ones, all of them must be in the set. A model
in the set is not proven good. The data could not tell it apart from the best.

The procedure tests whether all models have the same expected loss. If not, it
removes the worst one and tests again. The p-value of a model is the largest one
seen up to its removal, so the p-values do not depend on alpha.

The paper has two statistics, and they fail in different ways:

- ``max`` (T_max) compares each model with the average of the models still in. A
  model with very noisy losses makes that average noisy, and can keep a clearly
  worse model in the set.
- ``range`` (T_R) compares each pair of models, so it does not have that problem.
  With overlapping losses it leaves out good models more often than ``max``.

Report both. If only ``range`` removes a model, either a noisy model was hiding
it from ``max``, or the sample holds too few independent blocks to trust that.

Losses of forecasts for the next 5 or 22 days overlap, so they are
autocorrelated. The distribution of the mean losses therefore comes from a
circular block bootstrap (Politis and Romano, 1992) that moves whole blocks of
days, the same ones for every model.

The set is too small when the sample holds few independent blocks: at
22 days, or when one model stays worse than another for weeks. Run
``python -m volforecast.mcs_simulation`` to see by how much, and read p-values
just below alpha with that in mind.

References:

- Hansen, P. R., Lunde, A. and Nason, J. M. (2011). The model confidence set.
  Econometrica 79(2), 453-497.
- Politis, D. N. and Romano, J. P. (1992). A circular block-resampling
  procedure for stationary data. In Exploring the limits of bootstrap, Wiley.
"""

import math
from typing import Literal

import numpy as np
import pandas as pd

from volforecast.types import check_dates

MIN_BLOCKS = 10
"""Fewest blocks the sample must hold. With fewer, the bootstrap understates how
much the mean losses vary and the set leaves out good models too often."""

Statistic = Literal["max", "range"]


def default_block_length(n_dates: int, horizon: int) -> int:
    """Block length in days: the larger of sqrt(n_dates) and three horizons.

    It depends only on the shape of the table, so it is fixed before any loss is
    seen. Three horizons, because a block of length b keeps the share 1 - k/b of
    the autocorrelation at lag k, and overlapping forecasts are correlated up to
    lag horizon - 1. The square root covers persistence beyond the overlap.
    """
    return max(math.ceil(math.sqrt(n_dates)), 3 * horizon)


def model_confidence_set(
    losses: pd.DataFrame,
    horizon: int,
    *,
    statistic: Statistic = "max",
    block_length: int | None = None,
    n_boot: int = 10_000,
    seed: int = 0,
) -> pd.Series:
    """Confidence set p-value of every model.

    ``losses`` has one row per forecast date and one column per model. The rows
    must be consecutive forecast dates of one asset, because blocks of rows are
    resampled as blocks of time. ``horizon`` is the forecast horizon in days.

    The set at level 1 - alpha holds the models with a p-value of alpha or more:
    ``p[p >= alpha]``. The last model left always has a p-value of 1. P-values
    are multiples of 1 / ``n_boot``, so 0 means below that.
    """
    _check_losses(losses)
    if statistic not in ("max", "range"):
        raise ValueError("statistic must be 'max' or 'range'")
    if horizon < 1:
        raise ValueError("horizon must be one day or more")
    if n_boot < 1:
        raise ValueError("n_boot must be one or more")
    if block_length is None:
        block_length = default_block_length(len(losses), horizon)
    if block_length < 1:
        raise ValueError("block_length must be one day or more")
    if len(losses) < MIN_BLOCKS * block_length:
        raise ValueError(
            f"{len(losses)} dates are too few for blocks of {block_length} days: "
            f"at least {MIN_BLOCKS} blocks are needed"
        )
    values = losses.to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    p_values = _p_values(values, statistic, block_length, n_boot, rng)
    return pd.Series(p_values, index=losses.columns, name="p_value")


def _p_values(
    losses: np.ndarray,
    statistic: Statistic,
    block_length: int,
    n_boot: int,
    rng: np.random.Generator,
) -> np.ndarray:
    # Differences below this are rounding, for example between identical models.
    # The rounding of a mean grows with the mean absolute value, not the median,
    # which is zero if most days are masked.
    tolerance = max(1e-12 * np.abs(losses).mean(), np.finfo(float).tiny)
    # Models are only compared with each other. Taking out what they share each
    # day keeps one huge shared loss from drowning the other days in rounding.
    losses = losses - losses.mean(axis=1, keepdims=True)
    n_models = losses.shape[1]
    means = losses.mean(axis=0)
    # How far each resampled mean loss falls from the mean loss in the sample.
    errors = _block_bootstrap_means(losses - means, block_length, n_boot, rng)

    p_values = np.ones(n_models)
    remaining = np.arange(n_models)
    largest = 0.0
    while len(remaining) > 1:
        worst, p_value = _test_equal_losses(
            means[remaining], errors[:, remaining], statistic, tolerance
        )
        largest = max(largest, p_value)
        p_values[remaining[worst]] = largest
        remaining = np.delete(remaining, worst)
    return p_values


def _test_equal_losses(
    means: np.ndarray, errors: np.ndarray, statistic: Statistic, tolerance: float
) -> tuple[int, float]:
    """Position of the worst model, and the p-value of all being equally good."""
    if statistic == "max":
        gaps = means - means.mean()
        gap_errors = errors - errors.mean(axis=1, keepdims=True)
    else:
        gaps = means[:, None] - means[None, :]
        gap_errors = errors[:, :, None] - errors[:, None, :]
    gaps[np.abs(gaps) <= tolerance] = 0.0
    gap_errors[np.abs(gap_errors) <= tolerance] = 0.0
    scale = np.maximum(np.sqrt((gap_errors**2).mean(axis=0)), tolerance)

    scaled = gaps / scale
    # The distribution of the largest scaled gap if all models were equal.
    null = (gap_errors / scale).reshape(len(errors), -1).max(axis=1)
    worst = int(np.unravel_index(scaled.argmax(), scaled.shape)[0])
    return worst, float((null >= scaled.max()).mean())


def _block_bootstrap_means(
    values: np.ndarray, block_length: int, n_boot: int, rng: np.random.Generator
) -> np.ndarray:
    """Column means of ``n_boot`` circular block resamples, one row each.

    Every resample has as many rows as ``values``: the last block is cut short.
    Block sums come from cumulative sums, so no resample is ever built.
    """
    n_rows, n_columns = values.shape
    n_blocks = math.ceil(n_rows / block_length)
    lengths = np.full(n_blocks, block_length)
    lengths[-1] = n_rows - block_length * (n_blocks - 1)
    wrapped = np.concatenate([values, values[:block_length]])
    totals = np.zeros((len(wrapped) + 1, n_columns))
    np.cumsum(wrapped, axis=0, out=totals[1:])
    starts = rng.integers(n_rows, size=(n_boot, n_blocks))
    return (totals[starts + lengths] - totals[starts]).sum(axis=1) / n_rows


def _check_losses(losses: pd.DataFrame) -> None:
    check_dates(losses.index)
    if losses.shape[1] == 0:
        raise ValueError("there are no models to compare")
    if not losses.columns.is_unique:
        raise ValueError("two models have the same name")
    if not np.isfinite(losses.to_numpy(dtype=float)).all():
        raise ValueError("losses have missing or infinite values")
