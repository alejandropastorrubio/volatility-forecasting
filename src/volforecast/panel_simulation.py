"""How often does the rule for many assets give a wrong answer?

    uv run python -m volforecast.panel_simulation

simulates the losses of the transformer and its seven rivals on 40 shares, 5
futures and 5 exchange rates, and applies the rule in ``volforecast.panel`` to
them. When no model is better than the transformer and it is not better than all
of them, any answer but ``cannot tell`` is a mistake. When the transformer is
better or worse than the others, it says how often the rule finds out.

Assets move together: half of the variance of each log variance is common to all
of them. So are the errors of a model: half of each error is the same for every
asset, because a model that is late in a crisis is late everywhere. The sizes of
the errors are assumed, not measured on real models.

The last column is what a plain t-test says if every asset on every day counts as
separate evidence. It shows why the rule averages over the assets first.
"""

from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from multiprocessing import get_context

import numpy as np
import pandas as pd
from scipy import signal, stats

from volforecast.losses import qlike
from volforecast.panel import (
    RIVALS,
    against_rivals,
    decide,
    mean_over_group,
    mean_over_groups,
)
from volforecast.types import HORIZONS
from volforecast.verdict import CHALLENGER, LEVEL

DAYS = 1974
"""Forecast days of the shares, which have the shortest history."""

GROUPS = {"stocks": 40, "futures": 5, "forex": 5}
MODELS = (CHALLENGER, *RIVALS)
ERROR = 0.3
"""Standard deviation of the log error of a forecast, for most models."""


def simulate_losses(
    errors: Mapping[str, float], persistence: float, rng: np.random.Generator
) -> dict[int, dict[str, dict[str, pd.DataFrame]]]:
    """QLIKE by horizon, group and asset, with one column per model.

    ``errors`` is the size of the log error of each model and ``persistence`` its
    autocorrelation from one day to the next. Models with the same size have the
    same expected loss.
    """
    n_assets = sum(GROUPS.values())
    longest = max(HORIZONS)

    def shared_and_own(shape: tuple[int, ...], n: int, of_a_day: float) -> np.ndarray:
        shared = _autoregression((*shape, 1, n), of_a_day, rng)
        own = _autoregression((*shape, n_assets, n), of_a_day, rng)
        return np.sqrt(0.5) * (shared + own)

    log_variance = 0.8 * shared_and_own((), DAYS + longest, 0.98)
    # Gamma noise with mean 1: the daily measure is unbiased but noisy.
    realised = np.exp(log_variance) * rng.gamma(2.5, 1 / 2.5, log_variance.shape)
    total = np.cumsum(realised, axis=1)
    sizes = np.array([errors[model] for model in MODELS])[:, None, None]
    wrong_by = np.exp(sizes * shared_and_own((len(MODELS),), DAYS, persistence))

    dates = pd.bdate_range("2000-01-03", periods=DAYS)
    losses = {}
    for horizon in HORIZONS:
        target = (total[:, horizon : DAYS + horizon] - total[:, :DAYS]) / horizon
        centre = np.exp(log_variance[:, :DAYS] * 0.98 ** (horizon / 2))
        forecasts = centre * wrong_by
        loss = qlike(np.broadcast_to(target, forecasts.shape), forecasts)
        tables = [
            pd.DataFrame(loss[:, asset].T, dates, MODELS) for asset in range(n_assets)
        ]
        losses[horizon] = {}
        for name, size in GROUPS.items():
            members, tables = tables[:size], tables[size:]
            losses[horizon][name] = {str(n): table for n, table in enumerate(members)}
    return losses


def answers(losses: dict[int, dict[str, dict[str, pd.DataFrame]]]) -> pd.DataFrame:
    """The answer of the rule at each horizon, next to that of a plain t-test.

    ``gap`` is the QLIKE of the transformer minus the mean of its rivals.
    """
    tests, plain = {}, {}
    for horizon, groups in losses.items():
        of_groups = {name: mean_over_group(assets) for name, assets in groups.items()}
        tests[horizon] = against_rivals(mean_over_groups(of_groups), horizon)
        every = pd.concat([t for assets in groups.values() for t in assets.values()])
        gaps = -every[list(RIVALS)].sub(every[CHALLENGER], axis=0)
        t_values = gaps.mean() / (gaps.std() / np.sqrt(len(gaps)))
        p_values = 2 * stats.norm.sf(np.abs(t_values))
        plain[horizon] = pd.DataFrame(
            {"difference": gaps.mean(), "p_value": p_values}, index=list(RIVALS)
        )
    return pd.DataFrame(
        {
            "answer": decide(tests)["answer"],
            "plain": decide(plain)["answer"],
            "gap": {h: table["difference"].mean() for h, table in tests.items()},
        }
    )


def _autoregression(
    shape: tuple[int, ...], persistence: float, rng: np.random.Generator
) -> np.ndarray:
    """First-order autoregressions along the last axis, with variance 1."""
    shocks = rng.standard_normal(shape)
    shocks[..., 1:] *= np.sqrt(1 - persistence**2)
    return signal.lfilter([1], [1, -persistence], shocks, axis=-1)


EQUAL = dict.fromkeys(MODELS, ERROR)
LEVEL_WITH_THE_BEST = dict.fromkeys(MODELS, 0.4) | {CHALLENGER: ERROR, "har-log": ERROR}
DESIGNS = {
    "all equal, errors last months (0.97)": (EQUAL, 0.97),
    "all equal, errors last a season (0.99)": (EQUAL, 0.99),
    "level with the best rival, others worse (0.97)": (LEVEL_WITH_THE_BEST, 0.97),
    "level with the best rival, others worse (0.99)": (LEVEL_WITH_THE_BEST, 0.99),
    "transformer a bit better (0.25, not 0.3)": (EQUAL | {CHALLENGER: 0.25}, 0.97),
    "transformer better (0.2, not 0.3)": (EQUAL | {CHALLENGER: 0.2}, 0.97),
    "transformer a bit worse (0.35, not 0.3)": (EQUAL | {CHALLENGER: 0.35}, 0.97),
    "transformer worse (0.4, not 0.3)": (EQUAL | {CHALLENGER: 0.4}, 0.97),
}
"""The size of the log error of each model, and how long errors last.

In the first four the transformer is not better than every rival, so ``wins`` is a
mistake, and no rival is better than it, so ``loses`` is one too. The hardest case
for ``wins`` is a transformer level with a single rival: one lucky test is enough.
"""


def shares(name: str, samples: int, seed: int) -> list[str]:
    """Three rows: how often each answer comes out in one design, and the gap."""
    errors, persistence = DESIGNS[name]
    rng = np.random.default_rng([seed, list(DESIGNS).index(name)])
    found = [answers(simulate_losses(errors, persistence, rng)) for _ in range(samples)]
    rows = []
    for answer in ("wins", "loses"):
        given = np.array([table["answer"] == answer for table in found])
        plain = np.array([table["plain"] == answer for table in found])
        numbers = [*given.mean(axis=0), given.any(axis=1).mean()]
        numbers.append(plain.any(axis=1).mean())
        cells = " | ".join(f"{number:.1%}" for number in numbers)
        rows.append(f"| {name} | {answer} | {cells} |")
    gaps = np.mean([table["gap"] for table in found], axis=0)
    rows.append(f"| {name} | gap | {' | '.join(f'{gap:+.4f}' for gap in gaps)} | | |")
    return rows


def main(samples: int = 400, seed: int = 20261230) -> None:
    n_assets = sum(GROUPS.values())
    print(f"{samples} samples of {DAYS} days and {n_assets} assets, seed {seed}.")
    print(f"Each claim at the {LEVEL:.0%} level. Any horizon: one or more of three.")
    print("The number in brackets is the autocorrelation of the errors, or their")
    print("size where two are given. Gap: QLIKE of the transformer minus the mean of")
    print("its rivals.\n")
    print("| Models | Answer |", " | ".join(f"{h} d" for h in HORIZONS), end=" | ")
    print("Any horizon | Any horizon, plain t-test |")
    print("| --- | --- |" + " ---: |" * (len(HORIZONS) + 2), flush=True)
    with ProcessPoolExecutor(mp_context=get_context("spawn")) as pool:
        for rows in pool.map(shares, DESIGNS, repeat(samples), repeat(seed)):
            print(*rows, sep="\n", flush=True)


if __name__ == "__main__":
    main()
