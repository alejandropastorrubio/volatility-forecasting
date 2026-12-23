"""Run forecasters over walk-forward splits, and check that nothing looks ahead."""

from collections.abc import Callable, Mapping, Sequence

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
    check_history(history)
    folds = splits.folds(len(history), max(horizons))
    targets = {
        horizon: forward_mean_variance(history["variance"], horizon).to_numpy()
        for horizon in horizons
    }
    values = history.to_numpy(dtype=float)
    dates = history.index.to_numpy()

    def seen_on(day: int) -> pd.DataFrame:
        window = slice(splits.first_day(day), day + 1)
        index = pd.DatetimeIndex(dates[window], name=history.index.name, copy=True)
        return pd.DataFrame(values[window], index, list(HISTORY_COLUMNS), copy=True)

    rows = []
    for name, build in models.items():
        for days in folds:
            model = build()
            model.fit(seen_on(days[0]))
            for day in days:
                date = history.index[day]
                for horizon in horizons:
                    forecast = float(model.predict(seen_on(day), horizon))
                    if not (np.isfinite(forecast) and forecast > 0):
                        raise ValueError(
                            f"{name} forecast {forecast} for {horizon} days on "
                            f"{date.date()}: it must be finite and above zero"
                        )
                    realised = targets[horizon][day]
                    rows.append((asset, date, horizon, name, forecast, realised))
    return check_forecasts(pd.DataFrame(rows, columns=list(FORECAST_COLUMNS)))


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
