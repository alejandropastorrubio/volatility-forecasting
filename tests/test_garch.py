"""Tests of GARCH(1,1) on data simulated from known parameters."""

from functools import partial

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

from volforecast.models import garch
from volforecast.models.garch import (
    GARCH,
    GARCHParameters,
    fit_garch,
    mean_of_forecast_path,
    variance_path,
)
from volforecast.simulate import simulate_market
from volforecast.types import HORIZONS, Forecaster, check_history, make_history

# A daily volatility of 1% in the long run, and values common for daily returns.
TRUE = GARCHParameters(omega=2e-6, alpha=0.08, beta=0.90)


def simulate_garch(
    parameters: GARCHParameters,
    n_days: int,
    n_samples: int,
    seed: int,
    degrees_of_freedom: float | None = None,
) -> np.ndarray:
    """Returns with one row per day and one column per independent sample.

    The noise is normal, or Student t scaled to a variance of one. The first
    1,000 days are dropped, so the starting variance does not matter.
    """
    p = parameters
    rng = np.random.default_rng(seed)
    shape = (n_days + 1_000, n_samples)
    if degrees_of_freedom is None:
        noise = rng.normal(size=shape)
    else:
        noise = rng.standard_t(degrees_of_freedom, size=shape)
        noise /= np.sqrt(degrees_of_freedom / (degrees_of_freedom - 2))
    returns = np.empty(shape)
    variance = np.full(n_samples, p.omega / (1 - p.alpha - p.beta))
    for day in range(len(returns)):
        returns[day] = np.sqrt(variance) * noise[day]
        variance = p.omega + p.alpha * returns[day] ** 2 + p.beta * variance
    return returns[1_000:]


def history_from_returns(returns: np.ndarray, seed: int = 0) -> pd.DataFrame:
    """A history with these open-to-close returns.

    It has overnight moves and an unrelated variance column. GARCH must ignore
    both.
    """
    rng = np.random.default_rng(seed)
    overnight = rng.normal(scale=0.01, size=len(returns))
    log_close = np.cumsum(overnight + returns)
    open_, close = 100 * np.exp(log_close - returns), 100 * np.exp(log_close)
    prices = pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum(open_, close),
            "low": np.minimum(open_, close),
            "close": close,
        },
        index=pd.bdate_range("2000-01-03", periods=len(returns)),
    )
    variance = pd.Series(rng.uniform(1e-5, 1e-3, len(returns)), index=prices.index)
    return make_history(prices, variance)


@pytest.fixture(scope="module")
def history() -> pd.DataFrame:
    return history_from_returns(simulate_garch(TRUE, 1_500, 1, seed=1)[:, 0])


@pytest.mark.parametrize("degrees_of_freedom", [None, 8])
def test_recovers_known_parameters(degrees_of_freedom):
    """The mean of 20 fits on 20,000 days is within 15% of omega, 0.006 of alpha
    and 0.007 of beta.

    The tolerance comes from 150 other samples (seed 3) with Student t noise, the
    harder case. There, one estimate has a standard deviation of 11% for omega,
    0.0046 for alpha and 0.0060 for beta, and the mean error is 1.4%, 0.0005 and
    0.0000. Four standard errors of a mean of 20, plus the mean error, make 12%,
    0.0047 and 0.0054.

    With Student t noise the Gaussian likelihood is the wrong one, and quasi
    maximum likelihood should still find the parameters.
    """
    samples = simulate_garch(TRUE, 20_000, 20, 2, degrees_of_freedom)
    fits = [fit_garch(returns) for returns in samples.T]
    assert all(converged for _, converged in fits)
    estimates = np.array([(p.omega / TRUE.omega, p.alpha, p.beta) for p, _ in fits])
    error = np.abs(estimates.mean(axis=0) - [1, TRUE.alpha, TRUE.beta])
    assert (error < [0.15, 0.006, 0.007]).all()
    # The tolerance only makes sense if single fits spread as described. Twenty
    # samples give the spread to about 16%, so 1.6 leaves room for chance.
    assert (estimates.std(axis=0) < 1.6 * np.array([0.11, 0.0046, 0.0060])).all()


@pytest.mark.parametrize(
    "true",
    [
        TRUE,
        GARCHParameters(omega=5e-5, alpha=0.5, beta=0.0),
        GARCHParameters(omega=2e-5, alpha=0.9, beta=0.0),
        GARCHParameters(omega=5e-5, alpha=0.05, beta=0.5),
        GARCHParameters(omega=2e-7, alpha=0.1, beta=0.899),
        GARCHParameters(omega=1e-4, alpha=0.0, beta=0.0),
    ],
)
def test_no_other_parameters_fit_better(true):
    """The fit beats the truth and a grid, so it did not stop at a lower peak."""
    others = [(true.omega, true.alpha, true.beta)] + [
        (omega, persistence * share, persistence * (1 - share))
        for omega in true.omega * np.array([0.5, 1, 2])
        for persistence in (0.1, 0.5, 0.8, 0.95, 0.99)
        for share in (0.05, 0.1, 0.3, 0.6, 0.9)
    ]
    for returns in simulate_garch(true, 1_000, 20, seed=4).T:
        p, converged = fit_garch(returns)
        assert converged
        fitted, *rest = log_likelihoods(returns, [(p.omega, p.alpha, p.beta), *others])
        # Where the variance is constant the likelihood is almost flat, and a
        # difference of half a unit means nothing.
        assert fitted > max(rest) - 0.5


def log_likelihoods(
    returns: np.ndarray, candidates: list[tuple[float, float, float]]
) -> np.ndarray:
    """One value per candidate, by a plain loop that shares no code with the model."""
    omega, alpha, beta = np.array(candidates).T
    variance = np.full(len(candidates), np.mean(returns**2))
    total = np.zeros(len(candidates))
    for r in returns:
        total -= (np.log(2 * np.pi * variance) + r**2 / variance) / 2
        variance = omega + alpha * r**2 + beta * variance
    return total


def test_variance_path_matches_a_hand_worked_example():
    parameters = GARCHParameters(omega=1.0, alpha=0.2, beta=0.5)
    path = variance_path(np.array([4.0, 1.0]), parameters)
    # Day 1: (4 + 1) / 2 = 2.5
    # Day 2: 1 + 0.2 * 4 + 0.5 * 2.5 = 3.05
    # Day 3: 1 + 0.2 * 1 + 0.5 * 3.05 = 2.725
    np.testing.assert_allclose(path, [2.5, 3.05, 2.725])


def test_forecast_mean_matches_a_hand_worked_example():
    parameters = GARCHParameters(omega=1.0, alpha=0.2, beta=0.5)
    # Persistence 0.7. Day 1: 2.725. Day 2: 1 + 0.7 * 2.725 = 2.9075.
    # Day 3: 1 + 0.7 * 2.9075 = 3.03525.
    assert mean_of_forecast_path(2.725, parameters, 1) == pytest.approx(2.725)
    expected = (2.725 + 2.9075 + 3.03525) / 3
    assert mean_of_forecast_path(2.725, parameters, 3) == pytest.approx(expected)


@pytest.mark.parametrize("horizon", HORIZONS)
def test_forecast_mean_matches_simulated_futures(horizon):
    """The mean squared return of 100,000 futures, within four standard errors."""
    rng = np.random.default_rng(5)
    variance = np.full(100_000, 4e-4)
    forecast = mean_of_forecast_path(4e-4, TRUE, horizon)
    total = np.zeros_like(variance)
    for _ in range(horizon):
        squared = variance * rng.normal(size=len(variance)) ** 2
        total += squared
        variance = TRUE.omega + TRUE.alpha * squared + TRUE.beta * variance
    means = total / horizon
    error = 4 * means.std() / np.sqrt(len(means))
    assert forecast == pytest.approx(means.mean(), abs=error)


def test_follows_the_forecaster_interface():
    market = simulate_market(500, seed=6)
    history = make_history(market.prices, market.true_variance)
    before = history.copy()
    model = GARCH()
    assert isinstance(model, Forecaster)
    assert model.fit(history) is None
    for horizon in HORIZONS:
        forecast = model.predict(history, horizon)
        assert type(forecast) is float
        assert forecast > 0
    pd.testing.assert_frame_equal(history, before)


def test_forecasts_follow_the_true_variance():
    """Out of sample on simulated prices, GARCH beats the mean of its training days.

    The mean of truth / forecast checks the scale. It lay between 0.81 and 1.17
    in 40 other markets (seeds 100 to 139).
    """
    market = simulate_market(3_000, seed=7)
    history = make_history(market.prices, market.true_variance)
    model = GARCH()
    model.fit(history.iloc[:2_000])
    days = range(2_000, 3_000, 5)
    forecasts = np.array([model.predict(history.iloc[:day], 1) for day in days])
    truth = market.true_variance.iloc[list(days)].to_numpy()

    def qlike(forecast):
        return (truth / forecast - np.log(truth / forecast) - 1).mean()

    assert qlike(forecasts) < qlike(market.true_variance.iloc[:2_000].mean())
    assert (truth / forecasts).mean() == pytest.approx(1, abs=0.3)


def test_uses_open_to_close_returns_only(history):
    returns = np.log(history["close"] / history["open"]).to_numpy()
    expected, _ = fit_garch(returns)
    model = GARCH()
    model.fit(history)
    assert model.parameters == expected

    next_variance = variance_path(returns**2, expected)[-1]
    assert model.predict(history, 1) == pytest.approx(next_variance)


def test_forecasts_do_not_change_when_later_rows_change(history):
    """Refit and forecast at day t, on two tables that differ only after t."""
    changed = history.copy()
    changed.iloc[1_000:] = history_from_returns(np.full(500, 0.05), seed=8)
    check_history(changed)
    for t in (999, 700):
        for horizon in HORIZONS:
            forecasts = []
            for table in (history, changed):
                model = GARCH()
                model.fit(table.iloc[: t + 1])
                # A look at the full table must leave nothing behind.
                model.predict(table, horizon)
                forecasts.append(model.predict(table.iloc[: t + 1], horizon))
            assert forecasts[0] == forecasts[1]


def test_forecast_uses_the_last_day(history):
    model = GARCH()
    model.fit(history)
    calm, wild = (history.copy() for _ in range(2))
    last = history.index[-1]
    calm.loc[last, ["open", "high", "low", "close"]] = 100.0
    wild.loc[last, ["open", "high", "low", "close"]] = [100.0, 110.0, 100.0, 110.0]
    difference = model.predict(wild, 1) - model.predict(calm, 1)
    expected = model.parameters.alpha * np.log(1.1) ** 2
    assert difference == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("factor", [1e-6, 1e3])
def test_changing_the_units_changes_only_omega(factor):
    returns = simulate_garch(TRUE, 1_000, 1, seed=9)[:, 0]
    small, _ = fit_garch(returns)
    large, converged = fit_garch(returns * factor)
    assert converged
    assert large.omega == pytest.approx(small.omega * factor**2, rel=1e-3, abs=0)
    assert large.alpha == pytest.approx(small.alpha, abs=1e-4)
    assert large.beta == pytest.approx(small.beta, abs=1e-4)


@pytest.mark.parametrize("noise", [0.0, 1e-9, 1e-3])
def test_almost_constant_returns_give_a_constant_forecast(noise):
    rng = np.random.default_rng(10)
    returns = 0.01 * (1 + noise * rng.normal(size=500))
    model = GARCH()
    model.fit(history_from_returns(returns))
    assert model.converged
    for horizon in HORIZONS:
        forecast = model.predict(history_from_returns(returns), horizon)
        assert forecast == pytest.approx(0.01**2, rel=0.01)


def test_forecast_stays_positive_after_years_without_a_move(history):
    model = GARCH()
    model.fit(history)
    flat = history_from_returns(np.zeros(2_000))
    assert model.predict(flat, 1) > 0
    # One move and then none pushes omega to its floor.
    returns = np.concatenate([[0.01], np.zeros(999)])
    model.fit(history_from_returns(returns))
    forecast = model.predict(history_from_returns(returns), 1)
    assert forecast == pytest.approx(1e-8 * np.mean(returns**2), rel=0.01, abs=0)


def test_persistence_stays_below_one_when_the_variance_grows():
    growth = np.exp(np.linspace(0, 5, 1_000))
    returns = simulate_garch(TRUE, 1_000, 1, seed=11)[:, 0] * growth
    p, _ = fit_garch(returns)
    assert 0.99 < p.alpha + p.beta < 1


def test_a_history_it_cannot_use_is_refused(history):
    model = GARCH()
    model.fit(history.iloc[: garch.MIN_DAYS])
    with pytest.raises(ValueError, match="250 days"):
        model.fit(history.iloc[: garch.MIN_DAYS - 1])
    with pytest.raises(ValueError, match="250 days"):
        model.predict(history.iloc[: garch.MIN_DAYS - 1], 1)
    with pytest.raises(ValueError, match="all zero"):
        model.fit(history_from_returns(np.zeros(500)))


def test_an_early_stop_is_reported_and_leaves_usable_parameters(history, monkeypatch):
    stops_early = partial(minimize, options={"maxiter": 1})
    monkeypatch.setattr(garch, "minimize", stops_early)
    model = GARCH()
    with pytest.warns(RuntimeWarning, match=r"did not converge .* 2005-09-30"):
        model.fit(history)
    assert not model.converged
    p = model.parameters
    assert p.omega > 0 and p.alpha >= 0 and p.beta >= 0 and p.alpha + p.beta < 1
    assert model.predict(history, 22) > 0


def test_predict_needs_a_fit_and_a_horizon(history):
    model = GARCH()
    with pytest.raises(RuntimeError, match="fit"):
        model.predict(history, 1)
    model.fit(history)
    with pytest.raises(ValueError, match="horizon"):
        model.predict(history, 0)
