"""Assets of a group can miss different days, which is where positions go wrong."""

import numpy as np
import pandas as pd
import pytest

from volforecast.models.har_pooled import PooledHARLog
from volforecast.simulate import simulate_market
from volforecast.splits import WalkForward
from volforecast.types import GroupForecaster, make_history
from volforecast.walkforward import (
    LookAheadError,
    check_no_look_ahead,
    walk_forward,
    walk_forward_group,
)

EXPANDING = WalkForward("expanding", train_days=60, refit_every=9)
ROLLING = WalkForward("rolling", train_days=60, refit_every=9)
both_windows = pytest.mark.parametrize("splits", [EXPANDING, ROLLING])


@pytest.fixture(scope="module")
def table():
    market = simulate_market(150, seed=1)
    return make_history(market.prices, market.true_variance)


def group(table):
    """Three assets made from one table, the last two without some of the days."""
    twice = table.assign(variance=2 * table["variance"])
    days = np.arange(len(table))
    return {"all": table, "holes": twice[days % 11 != 3], "late": table[days >= 25]}


class Last:
    """Honest: the last variance, times what the whole group did up to the fit."""

    def fit(self, histories):
        self.level = np.mean([h["variance"].mean() for h in histories.values()])

    def predict(self, asset, history, horizon):
        return history["variance"].iloc[-1] + self.level


class Recorder(Last):
    calls: list

    def fit(self, histories):
        self.calls.append(("fit", {a: h.copy() for a, h in histories.items()}))
        super().fit(histories)

    def predict(self, asset, history, horizon):
        self.calls.append(("predict", asset, horizon, history.copy()))
        return super().predict(asset, history, horizon)


def test_the_example_model_follows_the_protocol():
    assert isinstance(Last(), GroupForecaster)
    assert isinstance(PooledHARLog(), GroupForecaster)


@both_windows
def test_every_asset_is_judged_on_the_days_of_walk_forward(table, splits):
    class Alone:
        def fit(self, history): ...

        def predict(self, history, horizon):
            return history["variance"].iloc[-1]

    together = walk_forward_group(group(table), {"m": Last}, splits)
    for asset, history in group(table).items():
        alone = walk_forward(asset, history, {"m": Alone}, splits)
        keys = ["asset", "date", "horizon", "realised"]
        found = together[together["asset"] == asset][keys]
        pd.testing.assert_frame_equal(found.reset_index(drop=True), alone[keys])


@both_windows
def test_a_fit_sees_every_asset_up_to_its_date_and_no_more(table, splits):
    Recorder.calls = []
    histories = group(table)
    forecasts = walk_forward_group(histories, {"m": Recorder}, splits)
    calendar = np.sort(forecasts["date"].unique())
    fits = [call[1] for call in Recorder.calls if call[0] == "fit"]
    expected_dates = calendar[:: splits.refit_every]
    assert len(fits) == len(expected_dates)
    for date, seen in zip(expected_dates, fits, strict=True):
        assert set(seen) == set(histories)
        for asset, history in histories.items():
            expected = history[:date]
            if splits.window == "rolling":
                expected = expected[-splits.train_days :]
            pd.testing.assert_frame_equal(seen[asset], expected, check_freq=False)
    # "late" had fewer days than the window at the first fit, and kept them all.
    assert len(fits[0]["late"]) < splits.train_days


@both_windows
def test_a_forecast_uses_the_last_fit_and_the_history_of_its_asset(table, splits):
    Recorder.calls = []
    histories = group(table)
    forecasts = walk_forward_group(histories, {"m": Recorder}, splits)
    fitted_on = None
    seen = {}
    for kind, *call in Recorder.calls:
        if kind == "fit":
            fitted_on = max(history.index[-1] for history in call[0].values())
            continue
        asset, horizon, history = call
        date = history.index[-1]
        assert fitted_on <= date
        assert len(forecasts[forecasts["date"].between(fitted_on, date)]) > 0
        full = histories[asset][:date]
        expected = full[-splits.train_days :] if splits.window == "rolling" else full
        pd.testing.assert_frame_equal(history, expected, check_freq=False)
        seen[asset, date, horizon] = fitted_on
    keys = forecasts[["asset", "date", "horizon"]].itertuples(index=False, name=None)
    assert set(seen) == set(keys)
    # Assets with the same date share the same fit.
    of_date = pd.Series(seen).groupby(level=1).nunique()
    assert (of_date == 1).all()


@both_windows
def test_an_honest_model_passes_the_check(table, splits):
    for model in (Last, PooledHARLog):
        check_no_look_ahead(
            lambda changed, model=model: walk_forward_group(
                group(changed), {"m": model}, splits
            ),
            table,
        )


def test_a_model_that_reads_another_asset_too_late_is_caught(table):
    histories = {}

    class Peeks(Last):
        def predict(self, asset, history, horizon):
            tomorrow = histories["holes"][history.index[-1] :]["variance"].iloc[1]
            return super().predict(asset, history, horizon) + tomorrow

    def run(changed):
        histories.update(group(changed))
        return walk_forward_group(histories, {"m": Peeks}, EXPANDING)

    with pytest.raises(LookAheadError):
        check_no_look_ahead(run, table)


def test_later_days_of_one_asset_change_no_earlier_forecast_of_another(table):
    histories = group(table)
    before = walk_forward_group(histories, {"m": PooledHARLog}, EXPANDING)
    date = np.sort(before["date"].unique())[20]
    other = histories["holes"].copy()
    other.loc[other.index > date, "variance"] *= 7
    after = walk_forward_group(
        histories | {"holes": other}, {"m": PooledHARLog}, EXPANDING
    )
    of_all = before["asset"] == "all"
    early = before["date"] <= date
    same = before["forecast"] == after["forecast"]
    assert same[of_all & early].all()
    # The next refit learns from the changed days, so the test could have failed.
    assert not same[of_all & ~early].all()


def test_an_impossible_forecast_is_refused(table):
    class Zero(Last):
        def predict(self, asset, history, horizon):
            return 0.0

    with pytest.raises(ValueError, match="m forecast 0.0"):
        walk_forward_group(group(table), {"m": Zero}, EXPANDING)


def test_an_asset_that_starts_after_the_first_fit_is_refused(table):
    longer = {"early": table, "late": table[62:]}
    with pytest.raises(ValueError, match="late has no day up to"):
        walk_forward_group(longer, {"m": Last}, EXPANDING)
