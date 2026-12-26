"""How often does the Diebold-Mariano test reject, when it should and should not?

Run ``uv run python -m volforecast.dm_simulation``. It prints the share of
simulated samples in which each test rejects at the 5% level.

Two kinds of loss differences have an expected value of exactly zero:

- ``overlapping_differences``: moving sums of independent noise. All the
  autocorrelation comes from the overlap, which is what the textbook test assumes.
- ``forecast_differences`` with equal errors: two forecasts of a variance that
  moves over time, each with its own persistent error of the same size.

With unequal errors the second kind measures power: the chance of finding the
better model.

The persistence of the errors is assumed, not measured on real models. When it is
very high (0.97 a day or more) the textbook test rejects far too often.
"""

import math

import numpy as np
from scipy import signal, stats

from volforecast.dm import MAX_TERMS, cosine_terms, mean_and_standard_error
from volforecast.losses import qlike
from volforecast.types import HORIZONS

LEVEL = 0.05


def overlapping_differences(
    n: int, horizon: int, samples: int, rng: np.random.Generator
) -> np.ndarray:
    """Moving sums of ``horizon`` independent normal values, one sample per column."""
    noise = rng.standard_normal((n + horizon - 1, samples))
    return _moving_sum(noise, horizon)


def forecast_differences(
    n: int,
    horizon: int,
    samples: int,
    rng: np.random.Generator,
    persistence: float = 0.9,
    errors: tuple[float, float] = (0.3, 0.3),
) -> np.ndarray:
    """QLIKE differences between two forecasts of the next ``horizon`` days.

    ``errors`` are the standard deviations of each forecast's log error and
    ``persistence`` is the daily autocorrelation of that error. When both errors
    have the same size, swapping the models changes nothing, so the expected
    difference is zero.
    """
    log_variance = 0.8 * _autoregression(n + horizon, samples, 0.98, rng)
    # Gamma noise with mean 1: the daily measure is unbiased but noisy.
    realised = np.exp(log_variance) * rng.gamma(2.5, 1 / 2.5, log_variance.shape)
    target = _moving_sum(realised[1:], horizon) / horizon
    centre = np.exp(log_variance[:n] * 0.98 ** (horizon / 2))
    first, second = (
        qlike(
            target,
            centre * np.exp(size * _autoregression(n, samples, persistence, rng)),
        )
        for size in errors
    )
    return first - second


def rejection_rate(
    differences: np.ndarray, horizon: int, max_terms: float = MAX_TERMS
) -> float:
    """Share of columns in which the test in ``volforecast.dm`` rejects."""
    mean, standard_error = mean_and_standard_error(differences, horizon, max_terms)
    terms = cosine_terms(len(differences), horizon, max_terms)
    critical = stats.t.isf(LEVEL / 2, terms)
    return float((np.abs(mean) > critical * standard_error).mean())


def textbook_rejection_rate(differences: np.ndarray, horizon: int) -> float:
    """The same for the Harvey, Leybourne and Newbold version, for comparison.

    A sample whose estimated variance is not positive counts as no rejection.
    """
    n = len(differences)
    mean = differences.mean(axis=0)
    centred = differences - mean
    variance = (centred**2).sum(axis=0) / n
    for lag in range(1, horizon):
        variance += 2 * (centred[lag:] * centred[:-lag]).sum(axis=0) / n
    # The expected value of the estimate, over the truth, for independent values.
    correction = (n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n
    critical = stats.t.isf(LEVEL / 2, n - 1)
    usable = variance > 0
    statistic_squared = correction * mean[usable] ** 2 / (variance[usable] / n)
    return float((statistic_squared > critical**2).sum() / differences.shape[1])


def _moving_sum(values: np.ndarray, window: int) -> np.ndarray:
    total = np.cumsum(values, axis=0)
    total[window:] -= total[:-window].copy()
    return total[window - 1 :]


def _autoregression(
    n: int, samples: int, persistence: float, rng: np.random.Generator
) -> np.ndarray:
    """First-order autoregressions with variance 1, started in equilibrium."""
    shocks = rng.standard_normal((n, samples))
    shocks[1:] *= np.sqrt(1 - persistence**2)
    return signal.lfilter([1], [1, -persistence], shocks, axis=0)


def main(samples: int = 5000, seed: int = 20261223) -> None:
    designs = {
        "equal, overlap only": lambda n, h, rng: overlapping_differences(
            n, h, samples, rng
        ),
        "equal, errors last days (0.5)": lambda n, h, rng: forecast_differences(
            n, h, samples, rng, persistence=0.5
        ),
        "equal, errors last weeks (0.9)": lambda n, h, rng: forecast_differences(
            n, h, samples, rng, persistence=0.9
        ),
        "equal, errors last months (0.97)": lambda n, h, rng: forecast_differences(
            n, h, samples, rng, persistence=0.97
        ),
        "equal, errors last a season (0.99)": lambda n, h, rng: forecast_differences(
            n, h, samples, rng, persistence=0.99
        ),
        "second worse (error 0.5, not 0.3)": lambda n, h, rng: forecast_differences(
            n, h, samples, rng, errors=(0.3, 0.5)
        ),
        "second a bit worse (0.4, not 0.3)": lambda n, h, rng: forecast_differences(
            n, h, samples, rng, errors=(0.3, 0.4)
        ),
    }
    noise = np.sqrt(LEVEL * (1 - LEVEL) / samples)
    print(f"Share of {samples} samples rejected at the {LEVEL:.0%} level, seed {seed}.")
    print(f"A correct test gives {LEVEL:.1%} +- {1.96 * noise:.1%} on the equal rows.")
    print("Each cell: this project's test / without its cap on the waves / textbook.\n")
    print("| Models | Forecasts |", " | ".join(f"{h} d" for h in HORIZONS), "|")
    print("| --- | ---: |" + " ---: |" * len(HORIZONS))
    rng = np.random.default_rng(seed)
    for name, design in designs.items():
        for n in (250, 500, 1000, 2500):
            cells = []
            for horizon in HORIZONS:
                sample = design(n, horizon, rng)
                rates = (
                    rejection_rate(sample, horizon),
                    rejection_rate(sample, horizon, math.inf),
                    textbook_rejection_rate(sample, horizon),
                )
                cells.append(" / ".join(f"{rate:.1%}" for rate in rates))
            print(f"| {name} | {n} |", " | ".join(cells), "|", flush=True)


if __name__ == "__main__":
    main()
