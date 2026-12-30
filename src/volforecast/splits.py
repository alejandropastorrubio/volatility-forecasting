"""Walk-forward splits: on which days a model is refitted and what it may see.

A forecast made on day t uses data up to the close of day t. The model is
refitted every ``refit_every`` days and keeps its parameters in between, while
the data it forecasts from moves on every day.

No gap is needed between training and forecast days. ``forward_mean_variance``
on a history that ends at day t has no target for the last ``horizon`` days, so
a model cannot train on a target that is not known yet.
"""

from dataclasses import dataclass
from typing import Literal

from volforecast.types import HORIZONS


@dataclass(frozen=True)
class WalkForward:
    """A rule that turns a number of days into splits. It never sees a price.

    ``window`` says where the history of day t starts: ``rolling`` keeps the
    last ``train_days`` days and ``expanding`` keeps every day so far. With the
    same ``train_days`` and ``refit_every``, both forecast on the same days, so
    their forecasts can be compared one by one.
    """

    window: Literal["rolling", "expanding"]
    train_days: int
    refit_every: int

    def __post_init__(self) -> None:
        if self.window not in ("rolling", "expanding"):
            raise ValueError(f"window must be rolling or expanding, not {self.window}")
        if self.train_days < 1 or self.refit_every < 1:
            raise ValueError("train_days and refit_every must be one or more")

    def first_day(self, day: int) -> int:
        """Position of the first day in the history that ends on ``day``."""
        return day - self.train_days + 1 if self.window == "rolling" else 0

    def folds(self, n_days: int, longest_horizon: int = max(HORIZONS)) -> list[range]:
        """Positions of the forecast days, grouped by the refit they share.

        The model is fitted at the close of the first day of each group and
        forecasts on every day of it. The first forecast is on the first day
        with ``train_days`` days of history. The last one is ``longest_horizon``
        days before the end, for shorter horizons too, so that every horizon is
        judged on the same days.
        """
        if longest_horizon < 1:
            raise ValueError("longest_horizon must be one day or more")
        start, stop = self.train_days - 1, n_days - longest_horizon
        if stop <= start:
            needed = self.train_days + longest_horizon
            raise ValueError(f"{n_days} days are too few, at least {needed} are needed")
        return [
            range(first, min(first + self.refit_every, stop))
            for first in range(start, stop, self.refit_every)
        ]


EXPANDING = WalkForward("expanding", train_days=1000, refit_every=66)
ROLLING = WalkForward("rolling", train_days=1000, refit_every=66)
"""The splits for the main results, chosen before any result existed.

1,000 days is about four years of trading and 66 days is one quarter. They are
a compromise: refitting more often would cost the neural models too much time on
a CPU. All models share them. Changing them after seeing a result would be a way
to pick the winner, so a change needs a reason in the journal and a full rerun.
"""

EXPANDING_2000 = WalkForward("expanding", train_days=2000, refit_every=66)
ROLLING_2000 = WalkForward("rolling", train_days=2000, refit_every=66)
"""The check with twice the training days, also chosen before any result.

It never replaces the main one. The first forecast is 1,000 days later, so
compare the two only on the days they share.
"""

EXPANDING_YEARLY = WalkForward("expanding", train_days=1000, refit_every=252)
ROLLING_YEARLY = WalkForward("rolling", train_days=1000, refit_every=252)
"""The splits for many assets, chosen before any two models were compared on them.

252 days is a year of trading. A refit every quarter, as above, would take four
times as long, and training a network on 40 assets is already slow.
"""
