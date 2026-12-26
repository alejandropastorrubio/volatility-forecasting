import os
import warnings
from functools import partial

import numpy as np
import pandas as pd
import pytest

from volforecast.evaluate import simulated_histories
from volforecast.models.ewma import EWMA
from volforecast.models.har import HAR
from volforecast.runs import RUN_COLUMNS, check_run, make_run, read_run
from volforecast.splits import WalkForward
from volforecast.walkforward import walk_forward

SPLITS = WalkForward("expanding", train_days=300, refit_every=10)
OF_RUN = {"data": "simulated", "window": "expanding"}


class Seeded:
    """The last variance times a random number that depends on the seed alone."""

    def __init__(self, seed: int) -> None:
        self.factor = np.random.default_rng(seed).uniform(0.5, 2)

    def fit(self, history: pd.DataFrame) -> None:
        pass

    def predict(self, history: pd.DataFrame, horizon: int) -> float:
        return self.factor * history["variance"].iloc[-1]


class ThreadCount(Seeded):
    """Forecasts the number of threads its process was told to use."""

    def predict(self, history: pd.DataFrame, horizon: int) -> float:
        return float(os.environ["OMP_NUM_THREADS"])


class Warns(Seeded):
    """Warns on every fit, always with the same text."""

    def fit(self, history: pd.DataFrame) -> None:
        warnings.warn("the search stopped early", RuntimeWarning, stacklevel=2)


class Broken(Seeded):
    def fit(self, history: pd.DataFrame) -> None:
        raise ArithmeticError("this model cannot be fitted")


BUILDERS = {
    ("ewma", 0): EWMA,
    ("har", 0): HAR,
    ("seeded", 0): partial(Seeded, 0),
    ("seeded", 1): partial(Seeded, 1),
}


@pytest.fixture(scope="module")
def histories() -> dict[str, pd.DataFrame]:
    return simulated_histories(2, 340, seed=6)


@pytest.fixture(scope="module")
def run(histories) -> pd.DataFrame:
    return make_run(histories, BUILDERS, SPLITS, processes=3, **OF_RUN)


@pytest.fixture
def saved(run, tmp_path):
    path = tmp_path / "forecasts.csv"
    run.to_csv(path, index=False)
    return path


def test_a_run_holds_every_model_and_seed_in_the_order_asked(run, histories):
    assert tuple(run.columns) == RUN_COLUMNS
    jobs = run[["asset", "model", "seed"]].drop_duplicates()
    assert list(jobs.itertuples(index=False, name=None)) == [
        (asset, name, seed) for asset in histories for name, seed in BUILDERS
    ]
    assert run.groupby(["asset", "model", "seed"]).size().eq(19 * 3).all()


def test_the_number_of_processes_does_not_change_a_run(run, histories):
    alone = make_run(histories, BUILDERS, SPLITS, processes=1, **OF_RUN)
    pd.testing.assert_frame_equal(alone, run, check_exact=True)


def test_each_forecast_comes_from_its_own_asset_model_and_seed(run, histories):
    for asset, history in histories.items():
        for (name, seed), build in BUILDERS.items():
            alone = walk_forward(asset, history, {name: build}, SPLITS)
            labels = run[["asset", "model", "seed"]]
            rows = run[(labels == [asset, name, seed]).all(axis=1)]
            np.testing.assert_allclose(rows["forecast"], alone["forecast"], rtol=1e-12)
            np.testing.assert_array_equal(rows["realised"], alone["realised"])


def test_processes_use_one_thread_and_leave_the_setting_alone(histories, monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    builders = {("threads", 0): partial(ThreadCount, 0)}
    run = make_run(histories, builders, SPLITS, processes=2, **OF_RUN)
    assert (run["forecast"] == 1).all()
    assert os.environ["OMP_NUM_THREADS"] == "7"
    assert "OPENBLAS_NUM_THREADS" not in os.environ


def test_every_warning_is_counted_and_shown(histories, capfd):
    builders = {("ewma", 0): EWMA, ("warns", 0): partial(Warns, 0)}
    run = make_run(histories, builders, SPLITS, processes=1, **OF_RUN)
    counts = run.groupby(["asset", "model"])["warnings"].unique()
    # 19 forecast days with a refit every 10.
    assert {key: list(value) for key, value in counts.items()} == {
        (asset, model): [2 if model == "warns" else 0]
        for asset in histories
        for model in ("ewma", "warns")
    }
    assert capfd.readouterr().out.count("warning: the search stopped early") == 4


def test_the_error_of_a_model_is_not_lost(histories):
    builders = {("ewma", 0): EWMA, ("broken", 0): partial(Broken, 0)}
    with pytest.raises(ArithmeticError, match="cannot be fitted"):
        make_run(histories, builders, SPLITS, processes=2, **OF_RUN)


def test_a_saved_run_comes_back_to_the_last_digit(run, histories, saved):
    back = read_run([saved], histories, list(BUILDERS), SPLITS, **OF_RUN)
    keys = ["asset", "model", "seed", "horizon", "date"]
    pd.testing.assert_frame_equal(
        back.sort_values(keys, ignore_index=True),
        run.sort_values(keys, ignore_index=True),
        check_exact=True,
        check_dtype=False,
    )


def test_only_the_models_asked_for_are_read(histories, saved):
    back = read_run([saved], histories, [("seeded", 1)], SPLITS, **OF_RUN)
    assert set(back["model"]) == {"seeded"}
    assert set(back["seed"]) == {1}


def test_models_can_come_from_several_files(run, histories, tmp_path):
    parts = {"a.csv": ["ewma", "har"], "b.csv": ["har", "seeded"]}
    for name, models in parts.items():
        run[run["model"].isin(models)].to_csv(tmp_path / name, index=False)
    paths = [tmp_path / name for name in parts]
    back = read_run(paths, histories, list(BUILDERS), SPLITS, **OF_RUN)
    assert len(back) == len(run)

    # The same model with other forecasts: there is no way to choose one.
    other = run[run["model"] == "har"].assign(forecast=1.0)
    other.to_csv(tmp_path / "b.csv", index=False)
    with pytest.raises(ValueError, match="har, seed 0"):
        read_run(paths, histories, [("har", 0)], SPLITS, **OF_RUN)


@pytest.mark.parametrize(
    "changed",
    [{"data": "other"}, {"window": "rolling"}, {"wanted": [("seeded", 2)]}],
)
def test_forecasts_that_are_not_in_the_file_are_missed(histories, saved, changed):
    options = {"wanted": [("seeded", 1)], "splits": SPLITS, **OF_RUN, **changed}
    with pytest.raises(ValueError, match="no saved forecasts of seeded"):
        read_run([saved], histories, **options)


def test_a_file_made_from_other_days_or_prices_is_refused(run, histories, tmp_path):
    def read(table: pd.DataFrame, histories=histories, splits=SPLITS) -> None:
        table.to_csv(tmp_path / "forecasts.csv", index=False)
        paths = [tmp_path / "forecasts.csv"]
        read_run(paths, histories, [("har", 0)], splits, **OF_RUN)

    read(run)
    asset = next(iter(histories))
    revised = {name: history.copy() for name, history in histories.items()}
    revised[asset].iloc[-1, revised[asset].columns.get_loc("variance")] *= 1.001
    later = WalkForward("expanding", train_days=301, refit_every=10)
    for arguments in (
        {"table": run.iloc[1:].query("model == 'har'").iloc[1:]},
        {"table": run, "histories": revised},
        {"table": run, "histories": {asset: histories[asset]}},
        {"table": run, "histories": {**histories, "another": histories[asset]}},
        {"table": run, "splits": later},
    ):
        with pytest.raises(ValueError, match="other days, assets or prices"):
            read(**arguments)


def test_a_bad_run_is_refused(run):
    first = run.iloc[:1]
    for table, reason in (
        (run.drop(columns="seed"), "columns"),
        (pd.concat([run, first.assign(window="rolling")]), "one window"),
        (pd.concat([run, first]), "more than one forecast"),
        (run.assign(seed=0.5), "seed must be a whole number"),
        (run.assign(warnings=-1), "warnings must be a whole number"),
        (run.assign(warnings=range(len(run))), "one count of warnings"),
        (run.assign(realised=run["realised"] * (1 + run["seed"])), "different"),
    ):
        with pytest.raises(ValueError, match=reason):
            check_run(table)
