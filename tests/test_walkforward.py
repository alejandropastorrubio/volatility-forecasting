"""The leaky forecasters here are leaky on purpose. Each has an honest twin."""

import numpy as np
import pandas as pd
import pytest

from volforecast.simulate import simulate_market
from volforecast.splits import WalkForward
from volforecast.targets import forward_mean_variance
from volforecast.types import FORECAST_COLUMNS, HORIZONS, make_history
from volforecast.walkforward import (
    LookAheadError,
    check_no_look_ahead,
    walk_forward,
)

SPLITS = WalkForward("rolling", train_days=40, refit_every=7)


@pytest.fixture(scope="module")
def history():
    market = simulate_market(120, seed=1)
    return make_history(market.prices, market.true_variance)


class Mean:
    """Honest: the mean of the variance it was fitted on and of the last day."""

    def fit(self, history):
        self.level = history["variance"].mean()

    def predict(self, history, horizon):
        return (self.level + history["variance"].iloc[-1]) / 2


class Recorder(Mean):
    """Writes down what every call received."""

    fits: list
    predictions: list

    def fit(self, history):
        self.fits.append(history)
        super().fit(history)

    def predict(self, history, horizon):
        self.predictions.append((self, horizon, history))
        return super().predict(history, horizon)


class Vandal(Mean):
    """Overwrites every table after using it, and keeps them all."""

    def __init__(self):
        self.kept = []

    def fit(self, history):
        super().fit(history)
        self._ruin(history)

    def predict(self, history, horizon):
        forecast = super().predict(history, horizon)
        self._ruin(history)
        return forecast

    def _ruin(self, history):
        history.loc[:, :] = 1e9
        history.columns.name = "ruined"
        self.kept.append(history)


class PerfectForesight(Mean):
    """Leaky: holds the full table and reads the answer from it."""

    def __init__(self, full):
        self.full = full

    def predict(self, history, horizon):
        targets = forward_mean_variance(self.full["variance"], horizon)
        return targets.loc[history.index[-1]]


class LeakyFit(Mean):
    """Leaky: the level is the mean of the full sample, not of the training days."""

    def __init__(self, full):
        self.full = full

    def fit(self, history):
        self.level = self.full["variance"].mean()


class OneCell(Mean):
    """Leaky: a small part of the forecast is one value of a later day."""

    def __init__(self, full, column, days_ahead, horizon):
        self.full, self.column = full, column
        self.days_ahead, self.horizon = days_ahead, horizon

    def predict(self, history, horizon):
        honest = super().predict(history, horizon)
        if horizon != self.horizon:
            return honest
        day = self.full.index.get_loc(history.index[-1]) + self.days_ahead
        return honest * (1 + 1e-4 * self.full[self.column].iloc[day])


def run_with(model, splits=SPLITS):
    """A pipeline whose model may look at the full table."""
    return lambda table: walk_forward(
        "A", table, {"honest": Mean, "suspect": lambda: model(table)}, splits
    )


@pytest.mark.parametrize("window", ["rolling", "expanding"])
def test_models_receive_the_days_up_to_the_forecast_and_no_more(history, window):
    class Fresh(Recorder):
        fits, predictions = [], []

    table = walk_forward("A", history, {"m": Fresh}, WalkForward(window, 40, 7))
    # Days 39 to 97: 120 days, less 22 for the longest horizon, in refits of 7.
    assert len(Fresh.fits) == 9
    assert len(Fresh.predictions) == len(table) == 59 * len(HORIZONS)

    def start(day):
        return day - 39 if window == "rolling" else 0

    for refit, seen in enumerate(Fresh.fits):
        day = 39 + 7 * refit
        pd.testing.assert_frame_equal(
            seen, history.iloc[start(day) : day + 1], check_freq=False
        )
    for call, (_, horizon, seen) in enumerate(Fresh.predictions):
        day = 39 + call // len(HORIZONS)
        assert horizon == HORIZONS[call % len(HORIZONS)]
        pd.testing.assert_frame_equal(
            seen, history.iloc[start(day) : day + 1], check_freq=False
        )
    assert len({id(model) for model, _, _ in Fresh.predictions}) == 9


def test_the_table_has_the_forecasts_and_the_shared_target(history):
    table = walk_forward("A", history, {"m": Mean, "n": Mean}, SPLITS)
    assert tuple(table.columns) == FORECAST_COLUMNS
    assert set(table["asset"]) == {"A"}
    variance = history["variance"].to_numpy()
    for row in table.itertuples():
        day = history.index.get_loc(row.date)
        fitted_on = 39 + (day - 39) // 7 * 7
        level = variance[fitted_on - 39 : fitted_on + 1].mean()
        assert row.forecast == pytest.approx((level + variance[day]) / 2)
        after = variance[day + 1 : day + 1 + row.horizon]
        assert row.realised == pytest.approx(after.mean())


def test_a_model_cannot_change_what_others_see(history):
    original = history.copy()
    alone = walk_forward("A", history, {"m": Mean}, SPLITS)
    both = walk_forward("A", history, {"vandal": Vandal, "m": Mean}, SPLITS)
    pd.testing.assert_frame_equal(history, original)
    for name in ("vandal", "m"):
        forecasts = both.loc[both["model"] == name, "forecast"]
        np.testing.assert_array_equal(forecasts, alone["forecast"])


def test_a_model_cannot_reach_later_days_through_memory(history):
    """A slice of a table points at the whole table through ``.base``."""

    def rows_in_reach(array):
        while isinstance(array.base, np.ndarray):
            array = array.base
        return max(array.shape)

    class Digger(Mean):
        def predict(self, seen, horizon):
            for array in (seen["variance"].to_numpy(), seen.index.to_numpy()):
                assert rows_in_reach(array) == len(seen)
            return super().predict(seen, horizon)

    walk_forward("A", history, {"m": Digger}, SPLITS)
    sliced = history.iloc[:40]
    for array in (sliced["variance"].to_numpy(), sliced.index.to_numpy()):
        assert rows_in_reach(array) == len(history)


@pytest.mark.parametrize("bad", [0.0, -1e-4, np.nan, np.inf])
def test_an_impossible_forecast_is_refused_with_its_day(history, bad):
    class Broken(Mean):
        def predict(self, history, horizon):
            return bad if horizon == 5 else 1e-4

    with pytest.raises(ValueError, match="m forecast .* for 5 days on 2000-02-25"):
        walk_forward("A", history, {"m": Broken}, SPLITS)


@pytest.mark.parametrize("window", ["rolling", "expanding"])
def test_an_honest_forecaster_passes(history, window):
    splits = WalkForward(window, 40, 7)
    check_no_look_ahead(run_with(lambda table: Mean(), splits), history)


def test_perfect_foresight_is_caught(history):
    run = run_with(PerfectForesight)
    table = run(history).query("model == 'suspect'")
    np.testing.assert_allclose(table["forecast"], table["realised"])
    # The first date checked is the first forecast day, so the message names it.
    message = "suspect looks ahead: its 22-day forecast for A made on 2000-02-25"
    with pytest.raises(LookAheadError, match=message):
        check_no_look_ahead(run, history)


def test_a_leak_in_the_fit_is_caught(history):
    with pytest.raises(LookAheadError, match="suspect looks ahead"):
        check_no_look_ahead(run_with(LeakyFit), history)


@pytest.mark.parametrize(
    ("column", "days_ahead", "horizon"),
    [("open", 1, 1), ("high", 1, 5), ("low", 5, 5), ("close", 22, 22)]
    + [("variance", 1, 22)],
)
def test_one_value_of_a_later_day_is_enough(history, column, days_ahead, horizon):
    run = run_with(lambda table: OneCell(table, column, days_ahead, horizon))
    with pytest.raises(LookAheadError, match=f"suspect .* {horizon}-day forecast"):
        check_no_look_ahead(run, history)


def test_a_day_without_moves_does_not_hide_a_leak(history):
    still = history.copy()
    still.iloc[40] = [100.0, 100.0, 100.0, 100.0, 0.0]
    run = run_with(lambda table: OneCell(table, "variance", 1, 1))
    with pytest.raises(LookAheadError, match="suspect .* 1-day forecast"):
        check_no_look_ahead(run, still, dates=[still.index[39]])


def test_a_feature_built_with_later_days_is_caught(history):
    """A centred moving average looks harmless and uses the two days after t."""

    def run(table, center):
        smooth = table["variance"].rolling(5, center=center, min_periods=1).mean()
        return walk_forward("A", table.assign(variance=smooth), {"m": Mean}, SPLITS)

    check_no_look_ahead(lambda table: run(table, center=False), history)
    with pytest.raises(LookAheadError, match="m looks ahead"):
        check_no_look_ahead(lambda table: run(table, center=True), history)


def test_the_check_accepts_a_pipeline_that_starts_from_prices(history):
    def run(prices):
        variance = np.log(prices["high"] / prices["low"]) ** 2 / (4 * np.log(2))
        return walk_forward("A", make_history(prices, variance), {"m": Mean}, SPLITS)

    check_no_look_ahead(run, history.drop(columns="variance"))


def test_a_random_forecaster_is_not_reported_as_a_leak(history):
    rng = np.random.default_rng(0)

    class Noisy(Mean):
        def predict(self, history, horizon):
            return super().predict(history, horizon) * rng.uniform(0.9, 1.1)

    run = run_with(lambda table: Noisy())
    with pytest.raises(ValueError, match="fix the seeds") as caught:
        check_no_look_ahead(run, history)
    assert not isinstance(caught.value, LookAheadError)


def test_the_check_says_when_it_cannot_see_a_leak(history):
    """Both pipelines keep the original table, which the check does not change."""

    def ignores_the_table(table):
        return run_with(PerfectForesight)(history)

    with pytest.raises(ValueError, match="did not change the realised"):
        check_no_look_ahead(ignores_the_table, history)

    outside = run_with(lambda table: PerfectForesight(history))
    message = "for suspect at 1 days, suspect at 5 days, suspect at 22 days, so"
    with pytest.raises(ValueError, match=message):
        check_no_look_ahead(outside, history)


def test_one_honest_horizon_does_not_hide_outside_data_at_another(history):
    class HonestAtOneDay(PerfectForesight):
        def predict(self, seen, horizon):
            if horizon == 1:
                return Mean.predict(self, seen, horizon)
            return super().predict(seen, horizon)

    run = run_with(lambda table: HonestAtOneDay(history))
    with pytest.raises(ValueError, match="for suspect at 5 days, suspect at 22 days,"):
        check_no_look_ahead(run, history)


def test_a_date_without_later_forecasts_is_not_enough(history):
    """After the last forecast day nothing can react, so outside data can hide."""
    run = run_with(lambda table: PerfectForesight(history))
    last = run(history)["date"].max()
    with pytest.raises(ValueError, match="no date checked has a later forecast"):
        check_no_look_ahead(run, history, dates=[last])
    one_day = history.iloc[: SPLITS.train_days + max(HORIZONS)]
    with pytest.raises(ValueError, match="no date checked has a later forecast"):
        check_no_look_ahead(run, one_day)


def test_the_forecast_days_must_not_depend_on_later_prices(history):
    def run(table):
        forecasts = walk_forward("A", table, {"m": Mean}, SPLITS)
        return forecasts[forecasts["realised"] < table["variance"].median()]

    with pytest.raises(LookAheadError, match="decide the forecast days"):
        check_no_look_ahead(run, history)


def test_the_check_needs_a_day_with_a_forecast(history):
    run = run_with(lambda table: Mean())
    for dates in ([], [history.index[0]]):
        with pytest.raises(ValueError, match="days with a forecast"):
            check_no_look_ahead(run, history, dates=dates)
