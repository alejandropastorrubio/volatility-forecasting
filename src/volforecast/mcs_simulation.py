"""How often the model confidence set keeps what it should, on simulated losses.

Run it with ``python -m volforecast.mcs_simulation``. It says nothing about
markets: it checks the method where the best models are known.

The losses are normal draws averaged over the forecast horizon, so losses of
nearby dates overlap as they do for real multi-day forecasts. Models share part
of the draws, as real losses share the surprise of the day. With persistence the
daily draws follow an AR(1) process, as when a model stays worse for weeks.
"""

import argparse
import math
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from volforecast.mcs import Statistic, model_confidence_set


def simulate_losses(
    excess: Sequence[float],
    n_dates: int,
    horizon: int,
    rng: np.random.Generator,
    *,
    noise: Sequence[float] | None = None,
    persistence: float = 0.0,
) -> pd.DataFrame:
    """Losses of ``len(excess)`` models whose expected loss is 1 + excess.

    ``noise`` is the standard deviation of each model's own part of a one-day
    loss, 1 by default. ``persistence`` is the correlation between one day and the
    next before averaging over the horizon.
    """
    n_draws = n_dates + horizon - 1
    shared = rng.standard_normal((n_draws, 1))
    own = rng.standard_normal((n_draws, len(excess)))
    daily = shared + own * (1.0 if noise is None else np.asarray(noise))
    daily[1:] *= math.sqrt(1 - persistence**2)
    daily = lfilter([1.0], [1.0, -persistence], daily, axis=0)
    windows = np.lib.stride_tricks.sliding_window_view(daily, horizon, axis=0)
    dates = pd.date_range("2000-01-03", periods=n_dates, freq="D")
    names = [f"m{i}" for i in range(len(excess))]
    values = 1.0 + np.asarray(excess, dtype=float) + windows.mean(axis=-1)
    return pd.DataFrame(values, index=dates, columns=names)


def survival(
    excess: Sequence[float],
    n_dates: int,
    horizon: int,
    *,
    statistic: Statistic = "max",
    alpha: float = 0.10,
    n_repeats: int = 500,
    n_boot: int = 500,
    block_length: int | None = None,
    noise: Sequence[float] | None = None,
    persistence: float = 0.0,
    seed: int = 0,
) -> tuple[float, float]:
    """Share of repeats that keep all the best models, and share of the others kept.

    The best models are those with the lowest ``excess``.
    """
    rng = np.random.default_rng(seed)
    best = np.asarray(excess) == min(excess)
    all_best_kept = 0
    others_kept = 0
    for repeat in range(n_repeats):
        losses = simulate_losses(
            excess, n_dates, horizon, rng, noise=noise, persistence=persistence
        )
        p_values = model_confidence_set(
            losses,
            horizon,
            statistic=statistic,
            block_length=block_length,
            n_boot=n_boot,
            seed=repeat,
        )
        kept = p_values.to_numpy() >= alpha
        all_best_kept += kept[best].all()
        others_kept += kept[~best].sum()
    n_others = n_repeats * int((~best).sum())
    return all_best_kept / n_repeats, others_kept / n_others if n_others else math.nan


class Case(NamedTuple):
    name: str
    excess: tuple[float, ...]
    noise: tuple[float, ...] | None = None
    persistence: float = 0.0


CASES = (
    Case("4 equal", (0.0, 0.0, 0.0, 0.0)),
    Case("4 equal, persistent", (0.0, 0.0, 0.0, 0.0), persistence=0.9),
    Case("3 best, 2 worse", (0.0, 0.0, 0.0, 0.1, 0.3)),
    Case("1 best, 3 worse", (0.0, 0.1, 0.1, 0.3)),
    Case("2 best (1 noisy), 1 worse", (0.0, 0.0, 0.3), noise=(1.0, 10.0, 1.0)),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repeats", type=int, default=2000)
    parser.add_argument("--boot", type=int, default=1000)
    parser.add_argument("--alpha", type=float, default=0.10)
    args = parser.parse_args()
    print(f"level {1 - args.alpha:.0%}, {args.repeats} repeats, {args.boot} resamples")
    print("best: share of repeats that keep all the best models")
    print("others: share of the other models kept")
    print(f"{'':<43}{'max':>15}{'range':>15}")
    columns = f"{'best':>8}{'others':>7}" * 2
    print(f"{'case':<27}{'dates':>7}{'horizon':>9}{columns}")
    for case in CASES:
        for n_dates in (750, 2500):
            for horizon in (1, 5, 22):
                print(f"{case.name:<27}{n_dates:>7}{horizon:>9}", end="")
                for statistic in ("max", "range"):
                    best, others = survival(
                        case.excess,
                        n_dates,
                        horizon,
                        statistic=statistic,
                        alpha=args.alpha,
                        n_repeats=args.repeats,
                        n_boot=args.boot,
                        noise=case.noise,
                        persistence=case.persistence,
                    )
                    others_text = "-" if math.isnan(others) else f"{others:.3f}"
                    print(f"{best:>8.3f}{others_text:>7}", end="")
                print(flush=True)


if __name__ == "__main__":
    main()
