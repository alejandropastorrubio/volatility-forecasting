import numpy as np
import pandas as pd
import pytest

from volforecast.models.ewma import EWMA
from volforecast.simulate import simulate_market
from volforecast.types import HORIZONS, Forecaster, make_history


def history_of(variance: list[float]) -> pd.DataFrame:
    """A history with the given variance and prices that never move."""
    dates = pd.bdate_range("2024-01-01", periods=len(variance))
    prices = pd.DataFrame(100.0, index=dates, columns=["open", "high", "low", "close"])
    return make_history(prices, pd.Series(variance, index=dates, dtype=float))


@pytest.fixture(scope="module")
def history() -> pd.DataFrame:
    market = simulate_market(300, seed=1)
    return make_history(market.prices, market.true_variance)


def test_matches_a_hand_worked_example():
    # Start at 1. Then 0.5 * 1 + 0.5 * 3 = 2, and 0.5 * 2 + 0.5 * 8 = 5.
    assert EWMA(decay=0.5).predict(history_of([1, 3, 8]), 1) == pytest.approx(5)


def test_default_decay_is_the_riskmetrics_one(history):
    forecast = history["variance"].iloc[0]
    for variance in history["variance"].iloc[1:]:
        forecast = 0.94 * forecast + 0.06 * variance
    assert EWMA().predict(history, 1) == pytest.approx(forecast, rel=1e-12)


def test_first_day_keeps_the_documented_weight():
    # Only the first day has variance, so the forecast is its weight.
    for days, weight in [(22, 0.27), (100, 0.002)]:
        forecast = EWMA().predict(history_of([1] + [0] * (days - 1)), 1)
        assert forecast == pytest.approx(0.94 ** (days - 1))
        assert forecast == pytest.approx(weight, abs=0.005)


def test_forecast_is_flat_over_horizons(history):
    model = EWMA()
    model.fit(history)
    assert isinstance(model, Forecaster)
    assert len({model.predict(history, horizon) for horizon in HORIZONS}) == 1


def test_forecast_ignores_what_happens_after_today(history):
    today = 200
    changed = history.copy()
    changed.iloc[today + 1 :] *= 7
    forecasts = []
    for table in (history, changed):
        model = EWMA()
        model.fit(table.iloc[: today + 1])
        forecasts.append(model.predict(table.iloc[: today + 1], 5))
    assert forecasts[0] == forecasts[1]


def test_forecast_uses_today(history):
    changed = history.copy()
    changed.iloc[-1, changed.columns.get_loc("variance")] *= 2
    today = history["variance"].iloc[-1]
    difference = EWMA().predict(changed, 1) - EWMA().predict(history, 1)
    assert difference == pytest.approx(0.06 * today)


def test_constant_variance_is_its_own_forecast():
    assert EWMA().predict(history_of([2e-4] * 50), 22) == pytest.approx(2e-4)


def test_refuses_what_it_cannot_forecast(history):
    with pytest.raises(ValueError, match="above zero"):
        EWMA().predict(history_of([0, 0, 0]), 1)
    with pytest.raises(ValueError, match="horizon"):
        EWMA().predict(history, 0)
    for decay in (-0.1, 1.0, np.nan):
        with pytest.raises(ValueError, match="decay"):
            EWMA(decay=decay)
