"""The recovery tests simulate 20 series whose coefficients are known.

The tolerance is four standard errors of the mean estimate, computed from the
spread across the series.
"""

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

from volforecast.losses import qlike
from volforecast.models.har import HAR, har_features, with_intercept
from volforecast.models.har_qlike import HARQLIKE, _search
from volforecast.simulate import simulate_market
from volforecast.splits import WalkForward
from volforecast.targets import forward_mean_variance
from volforecast.types import HORIZONS, Forecaster, make_history
from volforecast.walkforward import check_no_look_ahead, walk_forward

INTERCEPT, DAILY, WEEKLY, MONTHLY = 1e-5, 0.40, 0.30, 0.20
N_SERIES, N_DAYS = 20, 20_000


def history_of(variance: np.ndarray) -> pd.DataFrame:
    """A history with the given variance and prices that never move."""
    dates = pd.bdate_range("1950-01-02", periods=len(variance))
    prices = pd.DataFrame(100.0, index=dates, columns=["open", "high", "low", "close"])
    return make_history(prices, pd.Series(variance, index=dates))


def simulate_har(daily: float, weekly: float, monthly: float) -> np.ndarray:
    """Variance around a HAR forecast, one column per series.

    variance_{t+1} = (INTERCEPT + daily, weekly and monthly terms at t) * shock

    The shock is above zero with mean 1. It multiplies the forecast, so turbulent
    days are noisier than calm ones, as in real prices.
    """
    n_days = N_DAYS + 500
    shocks = np.random.default_rng(0).gamma(10, 1 / 10, size=(n_days, N_SERIES))
    variance = np.empty_like(shocks)
    variance[:22] = INTERCEPT / (1 - daily - weekly - monthly)
    for day in range(22, n_days):
        past = variance[day - 22 : day]
        expected = INTERCEPT + daily * past[-1]
        expected += weekly * past[-5:].mean(axis=0) + monthly * past.mean(axis=0)
        variance[day] = expected * shocks[day]
    # The first 500 days only move the series away from where it starts.
    return variance[500:]


def estimates(model_class: type[HAR], variance: np.ndarray) -> np.ndarray:
    """Fitted coefficients by series, horizon and coefficient."""
    fitted = []
    for series in variance.T:
        model = model_class()
        model.fit(history_of(series))
        fitted.append(model.coefficients.to_numpy())
    return np.array(fitted)


def assert_recovers(fitted: np.ndarray, expected: list[float]) -> None:
    error = fitted.std(axis=0, ddof=1) / np.sqrt(N_SERIES)
    # Without this, a noisy estimate would pass because its tolerance is wide.
    assert (4 * error[1:] < 0.05).all()
    assert (np.abs(fitted.mean(axis=0) - expected) < 4 * error).all()


def simulated_history(n_days: int, seed: int) -> pd.DataFrame:
    market = simulate_market(n_days, seed)
    return make_history(market.prices, (market.intraday_returns**2).sum(axis=1))


def with_one_day(history: pd.DataFrame, factor: float) -> pd.DataFrame:
    """The same history with the variance of one day multiplied."""
    changed = history.copy()
    changed.iloc[len(history) // 2, changed.columns.get_loc("variance")] *= factor
    return changed


def loss_when_fitted(
    history: pd.DataFrame, horizon: int, coefficients: np.ndarray, floor: float
) -> float:
    """Mean QLIKE on the days the models are fitted on, floor included."""
    features = har_features(history["variance"])
    target = forward_mean_variance(history["variance"], horizon)
    known = features["monthly"].notna() & target.notna()
    linear = coefficients[0] + features[known].to_numpy() @ coefficients[1:]
    return qlike(target[known].to_numpy(), np.maximum(linear, floor)).mean()


@pytest.fixture(scope="module")
def history() -> pd.DataFrame:
    return simulated_history(600, seed=1)


def test_recovers_the_coefficients_of_a_har_process():
    variance = simulate_har(DAILY, WEEKLY, MONTHLY)
    fitted = estimates(HARQLIKE, variance)[:, 0]
    assert_recovers(fitted, [INTERCEPT, DAILY, WEEKLY, MONTHLY])
    # Least squares recovers them too, but turbulent days make it noisier.
    least_squares = estimates(HAR, variance)[:, 0]
    assert (fitted.std(axis=0) < least_squares.std(axis=0)).all()


def test_recovers_the_coefficients_at_every_horizon():
    """With only a daily term, the coefficient has a formula at every horizon.

    The expected gap to the mean shrinks by the daily coefficient each day, so
    the coefficient for the mean of h days is (daily + ... + daily^h) / h.
    """
    daily = 0.8
    fitted = estimates(HARQLIKE, simulate_har(daily, 0, 0))
    mean = INTERCEPT / (1 - daily)
    for number, horizon in enumerate(HORIZONS):
        slope = np.mean(daily ** np.arange(1, horizon + 1))
        assert_recovers(fitted[:, number], [mean * (1 - slope), slope, 0, 0])


@pytest.mark.parametrize("n_days", [100, 500, 2000])
@pytest.mark.parametrize("factor", [1, 0, 30, 1000])
def test_never_worse_than_least_squares_on_the_days_it_was_fitted_on(n_days, factor):
    for seed in range(5):
        history = with_one_day(simulated_history(n_days, seed), factor)
        least_squares, model = HAR(), HARQLIKE()
        least_squares.fit(history)
        model.fit(history)
        pd.testing.assert_series_equal(model.floors, least_squares.floors)
        for horizon in HORIZONS:
            ours, theirs = (
                loss_when_fitted(
                    history,
                    horizon,
                    fitted.coefficients.loc[horizon].to_numpy(),
                    fitted.floors[horizon],
                )
                for fitted in (model, least_squares)
            )
            assert ours <= theirs


def test_the_forecasts_themselves_have_the_lower_loss(history):
    """The same check through ``predict``, one day at a time."""
    least_squares, model = HAR(), HARQLIKE()
    least_squares.fit(history)
    model.fit(history)
    assert isinstance(model, Forecaster)
    for horizon in HORIZONS:
        target = forward_mean_variance(history["variance"], horizon)
        days = range(21, len(history) - horizon)
        ours, theirs = (
            [fitted.predict(history.iloc[: day + 1], horizon) for day in days]
            for fitted in (model, least_squares)
        )
        realised = target.iloc[21 : len(history) - horizon]
        gain = (qlike(realised, theirs) - qlike(realised, ours)).mean()
        assert gain > 0.001


def test_a_general_optimiser_finds_nothing_better(history):
    """Nelder-Mead uses no gradient, so it shares nothing with the search here."""
    model = HARQLIKE()
    model.fit(history)
    units = np.array([history["variance"].mean(), 1, 1, 1])
    for horizon in HORIZONS:
        floor = model.floors[horizon]

        def loss(point, horizon=horizon, floor=floor):
            return loss_when_fitted(history, horizon, point * units, floor)

        ours = model.coefficients.loc[horizon].to_numpy() / units
        found = minimize(loss, [0.2, 0.3, 0.3, 0.2], method="Nelder-Mead")
        polished = minimize(loss, ours, method="Nelder-Mead")
        assert loss(ours) < min(found.fun, polished.fun) + 1e-8


def test_rarely_misses_a_better_minimum_after_an_extreme_day():
    """An extreme day gives the loss several minima. Look for a better one."""
    rng = np.random.default_rng(0)
    gaps, one_start = [], []
    for seed in range(30):
        history = with_one_day(simulated_history(1000, seed), 100)
        features = har_features(history["variance"])
        for horizon in HORIZONS:
            target = forward_mean_variance(history["variance"], horizon)
            known = features["monthly"].notna() & target.notna()
            inputs, outcomes = features[known].to_numpy(), target[known].to_numpy()
            fitted, floor = HARQLIKE()._estimate(inputs, outcomes)
            first, _ = HAR()._estimate(inputs, outcomes)
            design = with_intercept(inputs)
            starts = rng.dirichlet(np.ones(4), size=20) * [outcomes.mean(), 1, 1, 1]
            losses = [_search(start, design, outcomes, floor)[1] for start in starts]
            ours = loss_when_fitted(history, horizon, fitted, floor)
            alone = _search(first, design, outcomes, floor)[1]
            best = min(*losses, ours)
            gaps.append(ours - best)
            one_start.append(alone - best)
    missed = [np.mean(np.array(found) > 1e-3) for found in (gaps, one_start)]
    print(f"QLIKE more than 0.001 above the best of 20 random starts: {missed[0]:.1%}")
    print(f"the same with the least squares start alone: {missed[1]:.1%}")
    print(f"largest gap: {max(gaps):.4f}, alone: {max(one_start):.4f}")
    assert missed[0] <= 0.05


def test_forecasts_use_no_later_day():
    splits = WalkForward("rolling", train_days=300, refit_every=20)

    def run(history: pd.DataFrame) -> pd.DataFrame:
        return walk_forward("simulated", history, {"har-qlike": HARQLIKE}, splits)

    history = simulated_history(382, seed=2)
    dates = run(history)["date"].unique()
    check_no_look_ahead(run, history, dates=dates[::8])


@pytest.mark.parametrize("factor", [1e4, 1e-8])
def test_units_do_not_matter(history, factor):
    scaled = history.assign(variance=history["variance"] * factor)
    model, model_scaled = HARQLIKE(), HARQLIKE()
    model.fit(history)
    model_scaled.fit(scaled)
    for horizon in HORIZONS:
        forecast = model_scaled.predict(scaled, horizon)
        expected = factor * model.predict(history, horizon)
        assert forecast == pytest.approx(expected, rel=1e-3)


def test_constant_variance_is_its_own_forecast():
    history = history_of(np.full(100, 2e-4))
    model = HARQLIKE()
    model.fit(history)
    for horizon in HORIZONS:
        assert model.predict(history, horizon) == pytest.approx(2e-4)


def test_refuses_the_histories_that_least_squares_refuses(history):
    HARQLIKE().fit(history.iloc[:48])
    with pytest.raises(ValueError, match="too short"):
        HARQLIKE().fit(history.iloc[:47])
    with pytest.raises(ValueError, match="above zero"):
        HARQLIKE().fit(history_of(np.zeros(100)))
