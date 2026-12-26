"""Run every model and seed in processes of their own, and read runs back.

A run is one set of models over one set of splits. Its table has the columns in
``RUN_COLUMNS``: the forecast table that all modules share, plus the data, the
window, the seed and the number of warnings. Each seed of a network keeps its own
forecasts. A model without random numbers has a single seed, 0. ``warnings``
counts the times that model and seed gave a ``RuntimeWarning`` on the asset, over
the whole run: a fit whose search stops early keeps its forecasts, and the count
says that it happened.

Training takes most of the time, so a run is saved before anything is tested.
``read_run`` brings it back, and only if it holds exactly what the same command
would forecast again.
"""

import os
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from volforecast.splits import WalkForward
from volforecast.targets import forward_mean_variance
from volforecast.types import FORECAST_COLUMNS, HORIZONS, Forecaster, check_forecasts
from volforecast.walkforward import walk_forward

RUN_COLUMNS = (
    "data",
    "window",
    "asset",
    "date",
    "horizon",
    "model",
    "seed",
    "warnings",
    "forecast",
    "realised",
)

Builders = Mapping[tuple[str, int], Callable[[], Forecaster]]
"""What builds each model, by name and seed. It must be possible to pickle it."""


def make_run(
    histories: Mapping[str, pd.DataFrame],
    builders: Builders,
    splits: WalkForward,
    processes: int,
    data: str,
    window: str,
) -> pd.DataFrame:
    """Forecast every asset with every model and seed, and return the run.

    Each combination is one job for one of ``processes`` processes. The result
    is the same for any number of them: a job shares nothing with the others,
    uses one thread and takes its place in the table by name, not by when it
    ends. Jobs start from the last builder, so put the slowest models at the
    end: a long job that starts late leaves the other processes idle.
    """
    jobs = [(asset, *key) for asset in histories for key in builders]
    tables = {}
    # A forked copy of a process with threads can hang, and PyTorch starts some.
    context = get_context("spawn")
    with (
        _one_thread_per_process(),
        ProcessPoolExecutor(min(processes, len(jobs)), context) as pool,
    ):
        futures = {}
        for asset, name, seed in reversed(jobs):
            build = {name: builders[name, seed]}
            future = pool.submit(_run_job, asset, histories[asset], build, splits)
            futures[future] = (asset, name, seed)
        try:
            for future in as_completed(futures):
                asset, name, seed = futures[future]
                table, messages = future.result()
                table = table.assign(seed=seed, warnings=len(messages))
                tables[asset, name, seed] = table
                done = f"{len(tables)} of {len(jobs)}"
                print(f"{done}: {name}, seed {seed}, on {asset}", flush=True)
                for message in messages:
                    print(f"  warning: {message}", flush=True)
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    forecasts = pd.concat([tables[job] for job in jobs], ignore_index=True)
    return check_run(forecasts.assign(data=data, window=window)[list(RUN_COLUMNS)])


def _run_job(
    asset: str,
    history: pd.DataFrame,
    build: Mapping[str, Callable[[], Forecaster]],
    splits: WalkForward,
) -> tuple[pd.DataFrame, list[str]]:
    """The forecasts of one model and the text of every ``RuntimeWarning``."""
    with warnings.catch_warnings(record=True) as caught:
        # By default Python shows a repeated warning only once.
        warnings.simplefilter("always", RuntimeWarning)
        table = walk_forward(asset, history, build, splits)
    messages = []
    for warning in caught:
        if issubclass(warning.category, RuntimeWarning):
            messages.append(str(warning.message))
        else:
            warnings.warn_explicit(
                warning.message, warning.category, warning.filename, warning.lineno
            )
    return table, messages


def read_run(
    paths: Sequence[Path],
    histories: Mapping[str, pd.DataFrame],
    wanted: Sequence[tuple[str, int]],
    splits: WalkForward,
    data: str,
    window: str,
) -> pd.DataFrame:
    """Read saved forecasts of the ``wanted`` models and seeds from one or more files.

    Everything a file says is checked against ``histories`` and ``splits``: the
    same assets, days and horizons, and the same realised values. What cannot be
    checked is whether the code of a model has changed since the file was saved.
    """
    files = [pd.read_csv(path, parse_dates=["date"]) for path in paths]
    # The same model from the same run can be in two files.
    saved = pd.concat(files, ignore_index=True).drop_duplicates()
    if tuple(saved.columns) != RUN_COLUMNS:
        raise ValueError(f"a saved run has the columns {RUN_COLUMNS}")
    saved = saved[(saved["data"] == data) & (saved["window"] == window)]

    keys = ["asset", "date", "horizon"]
    expected = _targets(histories, splits).set_index(keys)["realised"].sort_index()
    tables = []
    for name, seed in wanted:
        table = saved[(saved["model"] == name) & (saved["seed"] == seed)]
        if table.empty:
            raise ValueError(
                f"no saved forecasts of {name}, seed {seed}, with the {window} "
                f"window on {data} data"
            )
        realised = table.set_index(keys)["realised"].sort_index()
        same_days = realised.index.equals(expected.index)
        if not same_days or not np.allclose(realised, expected, rtol=1e-9, atol=0):
            raise ValueError(
                f"the saved forecasts of {name}, seed {seed}, are for other days, "
                "assets or prices than this command asks for, or two files differ"
            )
        tables.append(table)
    return check_run(pd.concat(tables, ignore_index=True))


def forecast_days(history: pd.DataFrame, splits: WalkForward) -> pd.DatetimeIndex:
    """The dates on which ``walk_forward`` forecasts."""
    folds = splits.folds(len(history))
    return history.index[folds[0].start : folds[-1].stop]


def check_run(run: pd.DataFrame) -> pd.DataFrame:
    """Check the table of one run and return it."""
    if tuple(run.columns) != RUN_COLUMNS:
        raise ValueError(f"columns must be {RUN_COLUMNS}, got {tuple(run.columns)}")
    if len(run[["data", "window"]].drop_duplicates()) != 1:
        raise ValueError("a run has one kind of data and one window")
    for column in ("seed", "warnings"):
        if not pd.api.types.is_integer_dtype(run[column]) or (run[column] < 0).any():
            raise ValueError(f"{column} must be a whole number, zero or more")
    counts = run.groupby(["asset", "model", "seed"])["warnings"]
    if (counts.min() != counts.max()).any():
        raise ValueError("a model and seed has one count of warnings per asset")
    # Each seed counts as a model here, so all of them share the realised values.
    each_seed = run["model"] + " " + run["seed"].astype(str)
    check_forecasts(run.assign(model=each_seed)[list(FORECAST_COLUMNS)])
    return run


def _targets(
    histories: Mapping[str, pd.DataFrame], splits: WalkForward
) -> pd.DataFrame:
    """Every asset, date and horizon a run must forecast, with the realised value."""
    tables = []
    for asset, history in histories.items():
        days = forecast_days(history, splits)
        for horizon in HORIZONS:
            target = forward_mean_variance(history["variance"], horizon).loc[days]
            table = {"date": target.index, "realised": target.to_numpy()}
            tables.append(pd.DataFrame(table).assign(asset=asset, horizon=horizon))
    return pd.concat(tables, ignore_index=True)


@contextmanager
def _one_thread_per_process() -> Iterator[None]:
    """Make processes started inside do their linear algebra in one thread.

    Several threads would compete with the other processes. They also add
    numbers in another order, which can change the last digits of a result.
    """
    names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    before = {name: os.environ.get(name) for name in names}
    os.environ.update(dict.fromkeys(names, "1"))
    try:
        yield
    finally:
        for name, value in before.items():
            if value is None:
                del os.environ[name]
            else:
                os.environ[name] = value
