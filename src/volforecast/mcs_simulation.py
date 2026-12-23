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

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from volforecast.mcs import default_block_length, model_confidence_set


def simulate_losses(
    excess: Sequence[float],
    n_dates: int,
    horizon: int,
    rng: np.random.Generator,
    *,
    persistence: float = 0.0,
) -> pd.DataFrame:
    """Losses of ``len(excess)`` models whose expected loss is 1 + excess.

    Excess is in units of the standard deviation of a model's own part of a
    one-day loss. ``persistence`` is the correlation between one day and the next
    before averaging over the horizon.
    """
    n_draws = n_dates + horizon - 1
    shared = rng.standard_normal((n_draws, 1))
    daily = rng.standard_normal((n_draws, len(excess))) + shared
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
    alpha: float = 0.10,
    n_repeats: int = 500,
    n_boot: int = 500,
    block_length: int | None = None,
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
        losses = simulate_losses(excess, n_dates, horizon, rng, persistence=persistence)
        p_values = model_confidence_set(
            losses, horizon, block_length=block_length, n_boot=n_boot, seed=repeat
        )
        kept = p_values.to_numpy() >= alpha
        all_best_kept += kept[best].all()
        others_kept += kept[~best].sum()
    n_others = n_repeats * int((~best).sum())
    return all_best_kept / n_repeats, others_kept / n_others if n_others else math.nan


CASES = (
    ("4 equal", (0.0, 0.0, 0.0, 0.0), 0.0),
    ("4 equal, persistent", (0.0, 0.0, 0.0, 0.0), 0.9),
    ("3 best, 2 worse", (0.0, 0.0, 0.0, 0.1, 0.3), 0.0),
    ("1 best, 3 worse", (0.0, 0.1, 0.1, 0.3), 0.0),
)
"""Name, excess loss of each model, and persistence."""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repeats", type=int, default=2000)
    parser.add_argument("--boot", type=int, default=1000)
    parser.add_argument("--alpha", type=float, default=0.10)
    args = parser.parse_args()
    print(f"level {1 - args.alpha:.0%}, {args.repeats} repeats, {args.boot} resamples")
    print("case                 dates horizon block  all best kept  others kept")
    for name, excess, persistence in CASES:
        for n_dates in (750, 2500):
            for horizon in (1, 5, 22):
                best, others = survival(
                    excess,
                    n_dates,
                    horizon,
                    alpha=args.alpha,
                    n_repeats=args.repeats,
                    n_boot=args.boot,
                    persistence=persistence,
                )
                others_text = "-" if math.isnan(others) else f"{others:.3f}"
                print(
                    f"{name:<20} {n_dates:>5} {horizon:>7} "
                    f"{default_block_length(n_dates, horizon):>5} "
                    f"{best:>15.3f} {others_text:>12}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
