"""The recovery tests simulate 20 series whose coefficients are known.

The tolerance is four standard errors of the mean estimate, computed from the
spread across the series.
"""

import math

import numpy as np
import pandas as pd
import pytest
from scipy.special import digamma, polygamma

from volforecast.losses import qlike
from volforecast.models.har import HAR, har_features, with_intercept
from volforecast.models.har_log import HARLog
from volforecast.simulate import simulate_market
from volforecast.splits import WalkForward
from volforecast.targets import forward_mean_variance
from volforecast.types import HORIZONS, Forecaster, make_history
from volforecast.walkforward import check_no_look_ahead, walk_forward

LEVEL, DAILY, WEEKLY, MONTHLY = -0.9, 0.40, 0.30, 0.20
N_SERIES, N_DAYS = 20, 20_000


def history_of(variance: np.ndarray) -> pd.DataFrame:
    """A history with the given variance and prices that never move."""
    dates = pd.bdate_range("1950-01-02", periods=len(variance))
    prices = pd.DataFrame(100.0, index=dates, columns=["open", "high", "low", "close"])
    return make_history(prices, pd.Series(variance, index=dates))


def simulate_log_har(
    daily: float, weekly: float, monthly: float, shape: float
) -> np.ndarray:
    """Variance around a HAR forecast in logarithms, one column per series.

    variance_{t+1} = exp(LEVEL + daily, weekly and monthly terms at t) * shock

    The terms are logarithms of the averages. The shock is a gamma variable with
    mean 1, so the exponential is the true expected variance. Its logarithm is
    skewed to the left and not normal. The larger ``shape``, the smaller the noise.
    """
    n_days = N_DAYS + 500
    rng = np.random.default_rng(0)
    shocks = rng.gamma(shape, 1 / shape, size=(n_days, N_SERIES))
    variance = np.empty_like(shocks)
    variance[:22] = np.exp(LEVEL / (1 - daily - weekly - monthly))
    for day in range(22, n_days):
        past = variance[day - 22 : day]
        expected = LEVEL + daily * np.log(past[-1])
        expected += weekly * np.log(past[-5:].mean(axis=0))
        expected += monthly * np.log(past.mean(axis=0))
        variance[day] = np.exp(expected) * shocks[day]
    # The first 500 days only move the series away from where it starts.
    return variance[500:]


def assert_recovers(fitted: np.ndarray, expected: list[float]) -> None:
    error = fitted.std(axis=0, ddof=1) / np.sqrt(N_SERIES)
    # Without this, a noisy estimate would pass because its tolerance is wide. The
    # intercept is noisier: it is the forecast where every logarithm is zero, far
    # from any day.
    assert (4 * error[-3:] < 0.05).all()
    assert (np.abs(fitted.mean(axis=0) - expected) < 4 * error).all()


def simulated_history(n_days: int, seed: int) -> pd.DataFrame:
    market = simulate_market(n_days, seed)
    return make_history(market.prices, (market.intraday_returns**2).sum(axis=1))


def pairs_of(model: HARLog, variance: pd.Series, horizon: int) -> pd.DataFrame:
    """The forecast of every day, as ``predict`` makes it but faster, and its target.

    The first 21 days have no forecast and the last ones have no target.
    """
    logs = np.log(np.maximum(har_features(variance), model.smallest))
    linear = with_intercept(logs.to_numpy()) @ model.coefficients.loc[horizon]
    return pd.DataFrame(
        {
            "forecast": model.corrections[horizon] * np.exp(linear),
            "target": forward_mean_variance(variance, horizon),
        }
    )


@pytest.fixture(scope="module")
def history() -> pd.DataFrame:
    return simulated_history(600, seed=1)


@pytest.fixture(scope="module")
def noisy() -> np.ndarray:
    """Shocks with a standard deviation of 71%, far from normal in logarithms."""
    return simulate_log_har(DAILY, WEEKLY, MONTHLY, shape=2)


def test_recovers_the_coefficients_and_the_correction(noisy):
    """The mean logarithm of the shocks goes to the intercept, and comes back.

    A forecast without a correction is too low by that mean, digamma(2) - log(2).
    """
    of_shocks = digamma(2) - np.log(2)
    fitted, corrections = [], []
    for series in noisy.T:
        model = HARLog()
        model.fit(history_of(series))
        fitted.append(model.coefficients.loc[1].to_numpy())
        corrections.append(model.corrections[1])
    assert_recovers(np.array(fitted), [LEVEL + of_shocks, DAILY, WEEKLY, MONTHLY])
    assert np.mean(corrections) == pytest.approx(np.exp(-of_shocks), rel=0.005)
    # The usual formula assumes normal errors. Here it would be 5% too high.
    normal_formula = np.exp(polygamma(1, 2) / 2)
    assert normal_formula / np.mean(corrections) == pytest.approx(1.05, abs=0.01)


def test_recovers_the_coefficients_at_every_horizon():
    """With only a daily term and little noise, there is a formula at any horizon.

    The expected gap to the mean shrinks by the daily coefficient each day, so
    the coefficient for the mean of h days is (daily + ... + daily^h) / h. That
    is exact for the mean of the logarithms. With shocks of 1% the logarithm of
    the mean is nearly the same.
    """
    daily = 0.8
    variance = simulate_log_har(daily, 0, 0, shape=10_000)
    fitted = {horizon: [] for horizon in HORIZONS}
    for series in variance.T:
        model = HARLog()
        model.fit(history_of(series))
        for horizon in HORIZONS:
            fitted[horizon].append(model.coefficients.loc[horizon].iloc[1:])
    for horizon in HORIZONS:
        slope = np.mean(daily ** np.arange(1, horizon + 1))
        assert_recovers(np.array(fitted[horizon]), [slope, 0, 0])


def test_mean_forecast_is_close_to_the_mean_target_on_later_days(noisy):
    """Fitted on the first half of each series and judged on the second."""
    half = N_DAYS // 2
    for horizon in HORIZONS:
        ratios, uncorrected = [], []
        for series in noisy.T:
            variance = history_of(series)["variance"]
            model = HARLog()
            model.fit(history_of(series[:half]))
            pairs = pairs_of(model, variance, horizon)
            mean = pairs.iloc[half:].dropna().mean()
            ratios.append(mean["forecast"] / mean["target"])
            uncorrected.append(ratios[-1] / model.corrections[horizon])
        print(
            f"{horizon} days: mean forecast / mean target {np.mean(ratios):.3f}, "
            f"without the correction {np.mean(uncorrected):.3f}"
        )
        assert np.mean(ratios) == pytest.approx(1, abs=0.03)
        assert np.mean(uncorrected) < 0.97


def test_level_on_simulated_prices():
    """The level now jumps between calm and turbulent periods.

    From a calm day the variance can only jump up, so the errors are not alike on
    calm and turbulent days. The correction gives every day the same weight, and
    the mean forecast ends up a little too high. It must not be too low.
    """
    totals = pd.DataFrame(0.0, index=HORIZONS, columns=["forecast", "target"])
    for seed in range(100):
        history = simulated_history(3000, seed)
        model = HARLog()
        model.fit(history.iloc[:1500])
        for horizon in HORIZONS:
            pairs = pairs_of(model, history["variance"], horizon).iloc[1500:]
            totals.loc[horizon] += pairs.dropna().sum()
    ratios = totals["forecast"] / totals["target"]
    print("mean forecast / mean target by horizon:", ratios.round(3).to_dict())
    assert ratios.between(0.99, 1.10).all()


def test_the_correction_is_the_best_multiplier_for_qlike(history):
    model = HARLog()
    model.fit(history)
    for horizon in HORIZONS:
        pairs = pairs_of(model, history["variance"], horizon).dropna()
        assert len(pairs) == len(history) - 21 - horizon
        assert (pairs["target"] / pairs["forecast"]).mean() == pytest.approx(1)
        best = qlike(pairs["target"], pairs["forecast"]).mean()
        for factor in (0.99, 1.01):
            assert qlike(pairs["target"], factor * pairs["forecast"]).mean() > best


def test_fit_matches_a_regression_written_day_by_day(history):
    """Each row is built with plain loops, so a shift of one day would show."""
    model = HARLog()
    model.fit(history)
    variance = history["variance"].tolist()
    last = len(variance) - 1
    for horizon in HORIZONS:
        rows, targets = [], []
        for day in range(21, last - horizon + 1):
            past = [sum(variance[day - k] for k in range(n)) / n for n in (1, 5, 22)]
            rows.append([1, *(math.log(average) for average in past)])
            ahead = [variance[day + k] for k in range(1, horizon + 1)]
            targets.append(sum(ahead) / horizon)
        solution = np.linalg.lstsq(np.array(rows), np.log(targets))[0]
        np.testing.assert_allclose(model.coefficients.loc[horizon], solution, rtol=1e-6)
        ratios = np.array(targets) / np.exp(np.array(rows) @ solution)
        assert model.corrections[horizon] == pytest.approx(ratios.mean())


def test_predict_applies_the_coefficients_to_the_last_days(history):
    """The parameters stay as they were fitted while the data moves on."""
    model = HARLog()
    model.fit(history.iloc[:400])
    assert isinstance(model, Forecaster)
    variance = history["variance"]
    today = [variance.iloc[-1], variance.iloc[-5:].mean(), variance.iloc[-22:].mean()]
    for horizon in HORIZONS:
        intercept, daily, weekly, monthly = model.coefficients.loc[horizon]
        powers = today[0] ** daily * today[1] ** weekly * today[2] ** monthly
        expected = model.corrections[horizon] * math.exp(intercept) * powers
        assert model.predict(history, horizon) == pytest.approx(expected)
        fast = pairs_of(model, variance, horizon)["forecast"]
        assert fast.iloc[-1] == pytest.approx(expected)


def test_forecasts_use_no_later_day():
    splits = WalkForward("rolling", train_days=300, refit_every=20)

    def run(history: pd.DataFrame) -> pd.DataFrame:
        return walk_forward("simulated", history, {"har-log": HARLog}, splits)

    history = simulated_history(382, seed=2)
    dates = run(history)["date"].unique()
    check_no_look_ahead(run, history, dates=dates[::4])


def test_a_day_without_a_move_counts_as_the_calmest_day_seen(history):
    """Zero has no logarithm, neither in ``fit`` nor in ``predict``."""
    still, calmest = history.copy(), history.copy()
    column = history.columns.get_loc("variance")
    smallest = history["variance"].min()
    model = HARLog()
    for day in (100, 599):
        still.iloc[day, column] = 0
        model.fit(still)
        assert np.isfinite(model.coefficients.to_numpy()).all()
        assert model.smallest == smallest
    calmest.iloc[[100, 599], column] = smallest
    for horizon in HORIZONS:
        forecast = model.predict(still, horizon)
        assert forecast > 0
        # The averages of the week and the month hold the zero, so not the same.
        assert forecast == pytest.approx(model.predict(calmest, horizon), rel=0.05)


def test_a_day_of_zero_counts_as_zero_in_the_correction(history):
    still = history.copy()
    still.iloc[100, still.columns.get_loc("variance")] = 0
    model = HARLog()
    model.fit(still)
    pairs = pairs_of(model, still["variance"], 1).dropna()
    assert pairs["target"].min() == 0
    assert (pairs["target"] / pairs["forecast"]).mean() == pytest.approx(1)


def test_an_extreme_day_moves_the_forecasts_less_than_with_least_squares():
    """One day at 100 times its variance, on average over ten series."""
    moved = {HARLog: [], HAR: []}
    for seed in range(10):
        history = simulated_history(1000, seed)
        extreme = history.copy()
        extreme.iloc[500, extreme.columns.get_loc("variance")] *= 100
        for build, moves in moved.items():
            before, after = build(), build()
            before.fit(history)
            after.fit(extreme)
            forecasts = [
                [model.predict(history, horizon) for horizon in HORIZONS]
                for model in (after, before)
            ]
            moves.append(np.abs(np.log(np.divide(*forecasts))))
    ours, least_squares = (np.mean(moves, axis=0) for moves in moved.values())
    print("move of the log forecast:", ours.round(2), "HAR:", least_squares.round(2))
    assert (ours < least_squares / 2).all()


def test_the_day_after_a_very_calm_one_is_forecast_lower_than_with_har(history):
    """The weakness of logarithms: a short session looks like a calm market."""
    short = history.copy()
    short.iloc[-1, short.columns.get_loc("variance")] *= 0.02
    lowered = {}
    for model in (HARLog(), HAR()):
        model.fit(history)
        after, before = (model.predict(table, 1) for table in (short, history))
        lowered[type(model).__name__] = after / before
    print("forecast after a day at 2% of its variance, over the usual:", lowered)
    assert lowered["HARLog"] < lowered["HAR"] / 2


@pytest.mark.parametrize("factor", [1e4, 1e-8])
def test_units_do_not_matter(history, factor):
    scaled = history.assign(variance=history["variance"] * factor)
    model, model_scaled = HARLog(), HARLog()
    model.fit(history)
    model_scaled.fit(scaled)
    for horizon in HORIZONS:
        forecast = model_scaled.predict(scaled, horizon)
        assert forecast == pytest.approx(factor * model.predict(history, horizon))


def test_constant_variance_is_its_own_forecast():
    history = history_of(np.full(100, 2e-4))
    model = HARLog()
    model.fit(history)
    for horizon in HORIZONS:
        assert model.predict(history, horizon) == pytest.approx(2e-4)


def test_refuses_what_it_cannot_forecast(history):
    model = HARLog()
    with pytest.raises(RuntimeError, match="fit"):
        model.predict(history, 1)
    model.fit(history.iloc[:48])
    for days in (47, 10):
        with pytest.raises(ValueError, match="too short"):
            HARLog().fit(history.iloc[:days])
    only_early = np.zeros(100)
    only_early[0] = 1e-4
    for variance in (np.zeros(100), only_early):
        with pytest.raises(ValueError, match="above zero"):
            HARLog().fit(history_of(variance))
    with pytest.raises(ValueError, match="horizon"):
        model.predict(history, 2)
    with pytest.raises(ValueError, match="22 days"):
        model.predict(history.iloc[-21:], 1)
