"""Run forecasters over walk-forward splits, and check that nothing looks ahead.

``walk_forward`` runs models that learn from one asset, and ``walk_forward_group``
models that learn from several at once.
"""

from collections.abc import Callable, Mapping, Sequence
from functools import partial

import numpy as np
import pandas as pd

from volforecast.splits import WalkForward
from volforecast.targets import forward_mean_variance
from volforecast.types import (
    FORECAST_COLUMNS,
    HISTORY_COLUMNS,
    HORIZONS,
    PRICE_COLUMNS,
    Forecaster,
    GroupForecaster,
    check_forecasts,
    check_history,
)


class LookAheadError(ValueError):
    """A forecast depends on data from after the day it was made."""


def walk_forward(
    asset: str,
    history: pd.DataFrame,
    models: Mapping[str, Callable[[], Forecaster]],
    splits: WalkForward,
    horizons: Sequence[int] = HORIZONS,
) -> pd.DataFrame:
    """Forecast one asset with every model and return the forecast table.

    ``models`` maps a name to something that builds the model, such as its
    class. Each refit builds a new one, so nothing learned in one training
    window reaches another.

    Every call to a model gets its own copy of the days it may see. A model can
    change or keep its copy without affecting other forecasts, and the copy has
    no link in memory to later days, which a slice of the full table would have.
    """
    days = _Days(history, splits, horizons)
    rows = []
    for name, build in models.items():
        for fold in splits.folds(len(history), max(horizons)):
            model = build()
            model.fit(days.seen_on(fold[0]))
            for day in fold:
                forecasts = _predict(model, (), partial(days.seen_on, day), horizons)
                for horizon, forecast in zip(horizons, forecasts, strict=True):
                    judged = days.judge(name, forecast, day, horizon)
                    rows.append((asset, name, *judged))
    return _forecast_table(rows)


def walk_forward_group(
    histories: Mapping[str, pd.DataFrame],
    models: Mapping[str, Callable[[], GroupForecaster]],
    splits: WalkForward,
    horizons: Sequence[int] = HORIZONS,
) -> pd.DataFrame:
    """Forecast every asset of a group with models that learn from all of them.

    Each asset has forecasts on exactly the days that ``walk_forward`` gives it.
    The refits follow the dates, not the positions, because assets can miss
    different days: the first is on the first date with a forecast, and then one
    every ``refit_every`` dates on which any asset has one. A model is fitted on
    what every asset had shown by the end of that date.
    """
    days = {name: _Days(table, splits, horizons) for name, table in histories.items()}
    made_on = {}
    for asset, history in histories.items():
        folds = splits.folds(len(history), max(horizons))
        made_on[asset] = history.index[folds[0].start : folds[-1].stop]
    calendar = pd.DatetimeIndex(np.unique(np.concatenate(list(made_on.values()))))

    rows = []
    for name, build in models.items():
        for first in range(0, len(calendar), splits.refit_every):
            fold = calendar[first : first + splits.refit_every]
            shown = {asset: of.last(fold[0]) for asset, of in days.items()}
            for asset, day in shown.items():
                if day < 0:
                    raise ValueError(f"{asset} has no day up to {fold[0].date()}")
            model = build()
            model.fit({asset: days[asset].seen_on(day) for asset, day in shown.items()})
            for asset, of in days.items():
                for date in made_on[asset].intersection(fold):
                    day = of.last(date)
                    see = partial(of.seen_on, day)
                    forecasts = _predict(model, (asset,), see, horizons)
                    for horizon, forecast in zip(horizons, forecasts, strict=True):
                        judged = of.judge(name, forecast, day, horizon)
                        rows.append((asset, name, *judged))
    return _forecast_table(rows)


def _predict(
    model: Forecaster | GroupForecaster,
    asset: tuple[str, ...],
    see: Callable[[], pd.DataFrame],
    horizons: Sequence[int],
) -> list[float]:
    """The forecasts of one day, one per horizon.

    A network gives every horizon in one pass, so it can have a ``predict_all``
    that saves two of three. Every call to a model sees a new copy of the days.
    """
    if hasattr(model, "predict_all"):
        return model.predict_all(*asset, see(), horizons)
    return [float(model.predict(*asset, see(), horizon)) for horizon in horizons]


class _Days:
    """One asset: what a model may see on each day, and what came after it."""

    def __init__(
        self, history: pd.DataFrame, splits: WalkForward, horizons: Sequence[int]
    ) -> None:
        check_history(history)
        self._splits = splits
        self._dates = history.index
        self._values = history.to_numpy(dtype=float)
        self._targets = {
            horizon: forward_mean_variance(history["variance"], horizon).to_numpy()
            for horizon in horizons
        }

    def last(self, date: pd.Timestamp) -> int:
        """Position of the last day up to ``date``."""
        return int(self._dates.searchsorted(date, side="right")) - 1

    def seen_on(self, day: int) -> pd.DataFrame:
        """A copy of the days a model may see on ``day``, which is the last one."""
        # In a group, an asset can have fewer days than a rolling window asks for.
        window = slice(max(self._splits.first_day(day), 0), day + 1)
        dates = self._dates.to_numpy()[window]
        index = pd.DatetimeIndex(dates, name=self._dates.name, copy=True)
        values = self._values[window]
        return pd.DataFrame(values, index, list(HISTORY_COLUMNS), copy=True)

    def judge(
        self, model: str, forecast: float, day: int, horizon: int
    ) -> tuple[pd.Timestamp, int, float, float]:
        """Date, horizon, forecast and realised value, if the forecast is possible."""
        date = self._dates[day]
        if not (np.isfinite(forecast) and forecast > 0):
            raise ValueError(
                f"{model} forecast {forecast} for {horizon} days on "
                f"{date.date()}: it must be finite and above zero"
            )
        return date, horizon, forecast, self._targets[horizon][day]


def _forecast_table(rows: list[tuple]) -> pd.DataFrame:
    columns = ["asset", "model", "date", "horizon", "forecast", "realised"]
    table = pd.DataFrame(rows, columns=columns)
    return check_forecasts(table[list(FORECAST_COLUMNS)])


def check_no_look_ahead(
    run: Callable[[pd.DataFrame], pd.DataFrame],
    table: pd.DataFrame,
    dates: Sequence[pd.Timestamp] | None = None,
    seed: int = 0,
) -> None:
    """Raise ``LookAheadError`` if a forecast changes when only its future does.

    ``run`` turns prices, or a history, into a forecast table. For each date the
    check changes every later row of ``table``, runs again and requires the
    forecasts made up to that date to stay the same. A leak of a single day only
    shows in the forecasts made on the date itself, so the choice of dates
    matters. By default they are five of the forecast days, evenly spaced from
    the first, which is a refit day, to the last. A leak on a few days only needs
    many dates. A pass is evidence, not proof.

    ``run`` must build everything from the table it receives: features, scaling
    and models. The check changes nothing else, so it cannot see a leak through
    data taken from outside. It only notices when all the forecasts of a model
    at one horizon ignore the table, and for that one of the dates must have
    later forecasts.

    It calls ``run`` twice before the first change, then once per date. Problems
    that would make the result meaningless raise a plain ``ValueError``: two
    equal runs that differ, or realised values or later forecasts that do not
    react to the change.
    """
    before = _by_key(run(table))
    if _moved(before, _by_key(run(table)), "forecast").any():
        raise ValueError("two runs on the same data differ, so fix the seeds first")

    made_on = before.index.unique("date").sort_values()
    if dates is None:
        spaced = np.linspace(0, len(made_on) - 1, num=5).round().astype(int)
        dates = made_on[np.unique(spaced)]
    dates = pd.DatetimeIndex(dates)
    if dates.empty or not dates.isin(made_on).all():
        raise ValueError("dates must name one or more days with a forecast")

    unmoved = before.index.droplevel("date").unique()
    rng = np.random.default_rng(seed)
    for date in dates:
        after = _by_key(run(_change_after(table, date, rng)))
        past, past_after = _made_by(before, date), _made_by(after, date)
        day = date.date()
        if not past.index.equals(past_after.index):
            raise LookAheadError(f"prices after {day} decide the forecast days")

        today = past.index.get_level_values("date") == date
        if not _moved(past, past_after, "realised")[today].all():
            raise ValueError(
                f"changing the prices after {day} did not change the realised "
                "values, so this check cannot see a leak"
            )
        leaks = past.index[_moved(past, past_after, "forecast")]
        if len(leaks):
            asset, made, horizon, model = leaks[-1]
            raise LookAheadError(
                f"{model} looks ahead: its {horizon}-day forecast for {asset} made "
                f"on {made.date()} changed when only prices after {day} did "
                f"({len(leaks)} forecasts changed)"
            )

        later = before.index.difference(past.index).intersection(after.index)
        moved = later[_moved(before.loc[later], after.loc[later], "forecast")]
        unmoved = unmoved.difference(moved.droplevel("date"))
    if len(unmoved):
        names = ", ".join(f"{model} at {days} days" for _, days, model in unmoved)
        raise ValueError(
            f"no later forecast changed with the prices for {names}, so this check "
            "cannot see a leak: they ignore the table, or no date checked has a "
            "later forecast"
        )


def _by_key(forecasts: pd.DataFrame) -> pd.DataFrame:
    keys = ["asset", "date", "horizon", "model"]
    return check_forecasts(forecasts).set_index(keys).sort_index()


def _made_by(forecasts: pd.DataFrame, date: pd.Timestamp) -> pd.DataFrame:
    return forecasts[forecasts.index.get_level_values("date") <= date]


def _moved(before: pd.DataFrame, after: pd.DataFrame, column: str) -> np.ndarray:
    """Ignore differences the size of rounding errors."""
    return ~np.isclose(before[column], after[column], rtol=1e-9, atol=0)


def _change_after(
    table: pd.DataFrame, date: pd.Timestamp, rng: np.random.Generator
) -> pd.DataFrame:
    """Change every value after ``date`` and keep the table valid.

    Each later day opens at another price, its moves are multiplied by a number
    between zero and three, and its range is widened. Any measure of its
    variance changes, up on some days and down on others.
    """
    later = table.index > date
    stretch = rng.uniform(0, 3, size=later.sum())
    wider = rng.uniform(0.01, 0.02, size=later.sum())
    log_prices = np.log(table.loc[later, list(PRICE_COLUMNS)])
    log_open = log_prices["open"]
    new_open = log_open + rng.normal(scale=0.05, size=later.sum())

    changed = table.astype(float)
    for column, extra in zip(PRICE_COLUMNS, (0, wider, -wider, 0), strict=True):
        move = (log_prices[column] - log_open) * stretch + extra
        changed.loc[later, column] = np.exp(new_open + move)
    if "variance" in table:
        variance = table.loc[later, "variance"]
        changed.loc[later, "variance"] = stretch**2 * variance + wider**2
    return changed
