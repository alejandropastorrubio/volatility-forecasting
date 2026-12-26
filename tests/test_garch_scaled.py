import numpy as np
import pandas as pd
import pytest

from volforecast.losses import qlike
from volforecast.models.garch import GARCH
from volforecast.models.garch_scaled import ScaledGARCH
from volforecast.simulate import simulate_market
from volforecast.splits import WalkForward
from volforecast.types import HORIZONS, Forecaster, make_history
from volforecast.walkforward import check_no_look_ahead, walk_forward

FACTOR = 1.4


def simulated_history(n_days: int, seed: int, factor: float = 1.0) -> pd.DataFrame:
    """Simulated prices whose realised variance is ``factor`` times too high."""
    market = simulate_market(n_days, seed)
    realised = (market.intraday_returns**2).sum(axis=1)
    return make_history(market.prices, factor * realised)


@pytest.fixture(scope="module")
def history() -> pd.DataFrame:
    return simulated_history(800, seed=1)


def test_forecast_is_garch_times_a_ratio_worked_out_by_hand(history):
    training = history.iloc[:500]
    scaled, plain = ScaledGARCH(), GARCH()
    scaled.fit(training)
    plain.fit(training)
    assert isinstance(scaled, Forecaster)

    squares = [np.log(day.close / day.open) ** 2 for day in training.itertuples()]
    expected = sum(training["variance"]) / sum(squares)
    assert scaled.ratio == pytest.approx(expected)
    assert scaled.parameters == plain.parameters
    # Later days move the forecast but not the ratio.
    for horizon in HORIZONS:
        assert scaled.predict(history, horizon) == pytest.approx(
            expected * plain.predict(history, horizon)
        )


def test_forecast_follows_the_scale_of_the_variance_measure(history):
    """Plain GARCH never reads that column, so its forecast stays the same."""
    higher = history.assign(variance=FACTOR * history["variance"])
    for build, change in ((ScaledGARCH, FACTOR), (GARCH, 1.0)):
        before, after = build(), build()
        before.fit(history)
        after.fit(higher)
        for horizon in HORIZONS:
            assert after.predict(higher, horizon) == pytest.approx(
                change * before.predict(history, horizon)
            )


def test_scaling_removes_most_of_the_bias_out_of_sample():
    """Ten markets, because the ratio of one is noisy. Every fifth day.

    The measure is 1.4 times too high, so plain GARCH forecasts about 1/1.4 =
    0.71 of it on average.
    """
    share, loss = [], []
    for seed in range(10):
        history = simulated_history(2000, seed, FACTOR)
        rows = []
        for refit in range(1000, 2000, 250):
            model = ScaledGARCH()
            model.fit(history.iloc[:refit])
            for seen in range(refit, refit + 250, 5):
                forecast = model.predict(history.iloc[:seen], 1)
                realised = history["variance"].iloc[seen]
                rows.append((forecast / model.ratio, forecast, realised))
        table = pd.DataFrame(rows, columns=["plain", "scaled", "realised"])
        models = ("plain", "scaled")
        share.append([table[m].mean() / table["realised"].mean() for m in models])
        loss.append([qlike(table["realised"], table[m]).mean() for m in models])
    share, loss = np.array(share), np.array(loss)
    assert share.mean(axis=0) == pytest.approx([1 / FACTOR, 1], abs=0.08)
    assert (loss[:, 1] < loss[:, 0]).all()


def test_does_not_look_ahead():
    history = simulated_history(340, seed=4)
    splits = WalkForward("rolling", train_days=300, refit_every=10)

    def run(table: pd.DataFrame) -> pd.DataFrame:
        return walk_forward("A", table, {"garch-scaled": ScaledGARCH}, splits)

    made_on = run(history)["date"].unique()
    assert len(made_on) == 19
    check_no_look_ahead(run, history, dates=made_on[:-1])


def test_refuses_what_it_cannot_scale(history):
    model = ScaledGARCH()
    with pytest.raises(RuntimeError, match="fit"):
        model.predict(history, 1)
    with pytest.raises(ValueError, match="above zero"):
        model.fit(history.assign(variance=0.0))
    with pytest.raises(RuntimeError, match="fit"):
        model.predict(history, 1)
