"""The recovery tests simulate 20 series whose coefficients are known.

The tolerance is four standard errors of the mean estimate, computed from the
spread across the series.
"""

import numpy as np
import pandas as pd
import pytest
from scipy.signal import lfilter

from volforecast.models.har import HAR, har_features
from volforecast.simulate import simulate_market
from volforecast.types import HORIZONS, Forecaster, make_history

INTERCEPT, DAILY, WEEKLY, MONTHLY = 1e-5, 0.40, 0.30, 0.20
N_SERIES, N_DAYS = 20, 20_000


def history_of(variance: np.ndarray) -> pd.DataFrame:
    """A history with the given variance and prices that never move."""
    dates = pd.bdate_range("1950-01-02", periods=len(variance))
    prices = pd.DataFrame(100.0, index=dates, columns=["open", "high", "low", "close"])
    return make_history(prices, pd.Series(variance, index=dates))


def simulate_har(daily: float, weekly: float, monthly: float, seed: int) -> np.ndarray:
    """Variance that follows a HAR process exactly.

    variance_{t+1} = daily, weekly and monthly terms at t + INTERCEPT * shock

    The shock is exponential with mean 1: always positive and skewed. A HAR
    process is an autoregression on 22 days whose weights fall in two steps.
    """
    weights = np.full(22, monthly / 22)
    weights[:5] += weekly / 5
    weights[0] += daily
    shocks = np.random.default_rng(seed).exponential(size=N_DAYS + 500)
    # The first 500 days only move the series away from its start at zero.
    return lfilter([1.0], [1.0, *-weights], INTERCEPT * shocks)[500:]


def estimates(daily: float, weekly: float, monthly: float) -> dict[int, np.ndarray]:
    """Fitted coefficients per horizon, one row per series."""
    rows = {horizon: [] for horizon in HORIZONS}
    for seed in range(N_SERIES):
        model = HAR()
        model.fit(history_of(simulate_har(daily, weekly, monthly, seed)))
        for horizon in HORIZONS:
            rows[horizon].append(model.coefficients.loc[horizon].to_numpy())
    return {horizon: np.array(values) for horizon, values in rows.items()}


def assert_recovers(fitted: np.ndarray, expected: list[float]) -> None:
    error = fitted.std(axis=0, ddof=1) / np.sqrt(N_SERIES)
    # Without this, a noisy estimate would pass because its tolerance is wide.
    assert (4 * error[1:] < 0.05).all()
    assert (np.abs(fitted.mean(axis=0) - expected) < 4 * error).all()


@pytest.fixture(scope="module")
def history() -> pd.DataFrame:
    market = simulate_market(600, seed=1)
    realised = (market.intraday_returns**2).sum(axis=1)
    return make_history(market.prices, realised)


def test_recovers_the_coefficients_of_a_har_process():
    fitted = estimates(DAILY, WEEKLY, MONTHLY)
    assert_recovers(fitted[1], [INTERCEPT, DAILY, WEEKLY, MONTHLY])


def test_recovers_the_coefficients_at_every_horizon():
    """With only a daily term, the coefficient has a formula at every horizon.

    The expected gap to the mean shrinks by DAILY each day, so the coefficient
    for the mean of h days is (DAILY + DAILY^2 + ... + DAILY^h) / h.
    """
    daily = 0.9
    fitted = estimates(daily, 0, 0)
    mean = INTERCEPT / (1 - daily)
    for horizon in HORIZONS:
        slope = np.mean(daily ** np.arange(1, horizon + 1))
        assert_recovers(fitted[horizon], [mean * (1 - slope), slope, 0, 0])


def test_fit_matches_a_regression_written_day_by_day(history):
    """Each row is built with plain loops, so a shift of one day would show."""
    model = HAR()
    model.fit(history)
    variance = history["variance"].tolist()
    last = len(variance) - 1
    for horizon in HORIZONS:
        rows, targets = [], []
        for day in range(21, last - horizon + 1):
            past = [sum(variance[day - k] for k in range(n)) / n for n in (1, 5, 22)]
            rows.append([1e-4, *past])
            ahead = [variance[day + k] for k in range(1, horizon + 1)]
            targets.append(sum(ahead) / horizon)
        solution = np.linalg.lstsq(np.array(rows), np.array(targets))[0]
        expected = solution * [1e-4, 1, 1, 1]
        np.testing.assert_allclose(model.coefficients.loc[horizon], expected, rtol=1e-6)
        assert model.floors[horizon] == pytest.approx(min(targets))


def test_features_at_t_ignore_later_days(history):
    today = 300
    variance = history["variance"]
    changed = variance.copy()
    changed.iloc[today + 1 :] *= 7
    before, after = har_features(variance), har_features(changed)
    pd.testing.assert_frame_equal(
        before.iloc[: today + 1], after.iloc[: today + 1], check_exact=True
    )
    assert (before.iloc[today + 1] != after.iloc[today + 1]).all()


@pytest.mark.parametrize("horizon", HORIZONS)
def test_forecast_ignores_what_happens_after_today(history, horizon):
    today = 300
    changed = history.copy()
    changed.iloc[today + 1 :] *= 7
    forecasts = []
    for table in (history, changed):
        model = HAR()
        model.fit(table.iloc[: today + 1])
        forecasts.append(model.predict(table.iloc[: today + 1], horizon))
    assert forecasts[0] == forecasts[1]


def test_predict_applies_the_coefficients_to_the_last_days(history):
    model = HAR()
    model.fit(history.iloc[:400])
    assert isinstance(model, Forecaster)
    variance = history["variance"]
    today = [variance.iloc[-1], variance.iloc[-5:].mean(), variance.iloc[-22:].mean()]
    for horizon in HORIZONS:
        intercept, *slopes = model.coefficients.loc[horizon]
        expected = intercept + np.dot(slopes, today)
        assert expected > model.floors[horizon]
        assert model.predict(history, horizon) == pytest.approx(expected)


def test_a_linear_forecast_below_zero_becomes_the_floor(history):
    model = HAR()
    model.fit(history)
    model.coefficients["intercept"] = -1.0
    for horizon in HORIZONS:
        assert model.predict(history, horizon) == model.floors[horizon] > 0


def test_floor_skips_days_with_zero_variance(history):
    still = history.copy()
    still.iloc[100, still.columns.get_loc("variance")] = 0
    model = HAR()
    model.fit(still)
    positive = still["variance"].iloc[22:]
    assert model.floors[1] == positive[positive > 0].min() > 0


def test_floor_rarely_acts_on_simulated_prices():
    """Refit every 22 days on the last 500, as an evaluation would."""
    forecasts, floored, below_zero = 0, 0, 0
    for seed in range(4):
        market = simulate_market(3000, seed)
        variance = (market.intraday_returns**2).sum(axis=1)
        history = make_history(market.prices, variance)
        features = har_features(variance)
        for start in range(500, 3000, 22):
            model = HAR()
            model.fit(history.iloc[start - 500 : start])
            for horizon in HORIZONS:
                intercept, *slopes = model.coefficients.loc[horizon]
                linear = intercept + features.iloc[start - 1 : start + 21] @ slopes
                forecasts += len(linear)
                floored += (linear < model.floors[horizon]).sum()
                below_zero += (linear <= 0).sum()
    print(f"{forecasts} forecasts, {floored} floored, {below_zero} below zero")
    assert 0 < floored / forecasts < 0.005


@pytest.mark.parametrize("factor", [1e4, 1e-8])
def test_units_do_not_matter(history, factor):
    scaled = history.assign(variance=history["variance"] * factor)
    model, model_scaled = HAR(), HAR()
    model.fit(history)
    model_scaled.fit(scaled)
    for horizon in HORIZONS:
        forecast = model_scaled.predict(scaled, horizon)
        assert forecast == pytest.approx(factor * model.predict(history, horizon))


def test_constant_variance_is_its_own_forecast():
    history = history_of(np.full(100, 2e-4))
    model = HAR()
    model.fit(history)
    for horizon in HORIZONS:
        assert model.predict(history, horizon) == pytest.approx(2e-4)


def test_shortest_history_it_accepts(history):
    # 21 days without a month behind them, 22 without a target, 5 to fit on.
    HAR().fit(history.iloc[:48])
    with pytest.raises(ValueError, match="too short"):
        HAR().fit(history.iloc[:47])
    with pytest.raises(ValueError, match="too short"):
        HAR().fit(history.iloc[:10])


def test_refuses_what_it_cannot_forecast(history):
    model = HAR()
    with pytest.raises(RuntimeError, match="fit"):
        model.predict(history, 1)
    with pytest.raises(ValueError, match="above zero"):
        model.fit(history_of(np.zeros(100)))
    model.fit(history)
    with pytest.raises(ValueError, match="horizon"):
        model.predict(history, 2)
    with pytest.raises(ValueError, match="22 days"):
        model.predict(history.iloc[-21:], 1)
