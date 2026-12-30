import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch", reason="needs uv run --group neural")

from volforecast.models.neural import (  # noqa: E402
    FEATURES,
    InputScale,
    LinearNetwork,
    LSTMNetwork,
    NeuralForecaster,
    TrainingSettings,
    daily_features,
    hold_out,
    qlike,
    window_targets,
)
from volforecast.models.transformer import TransformerNetwork  # noqa: E402
from volforecast.simulate import simulate_market  # noqa: E402
from volforecast.splits import WalkForward  # noqa: E402
from volforecast.targets import forward_mean_variance  # noqa: E402
from volforecast.types import HORIZONS, Forecaster, make_history  # noqa: E402
from volforecast.walkforward import check_no_look_ahead, walk_forward  # noqa: E402

QUICK = TrainingSettings(max_epochs=3)
WINDOW = 22

each_network = pytest.mark.parametrize(
    "network", [LinearNetwork, LSTMNetwork, TransformerNetwork]
)


def quick(network, seed=0) -> NeuralForecaster:
    return NeuralForecaster(network, seed=seed, window=WINDOW, settings=QUICK)


def forecasts(model, history) -> list[float]:
    return [model.predict(history, horizon) for horizon in HORIZONS]


@pytest.fixture(scope="module")
def market():
    return simulate_market(1500, seed=1)


@pytest.fixture(scope="module")
def history(market) -> pd.DataFrame:
    realised = (market.intraday_returns**2).sum(axis=1)
    return make_history(market.prices, realised)


def after(history, position) -> pd.DataFrame:
    """The same table with other prices and variance from a position onwards."""
    other = simulate_market(len(history), seed=99)
    changed = history.copy()
    changed.iloc[position:, :4] = other.prices.iloc[position:].to_numpy()
    changed.iloc[position:, 4] = 7 * other.true_variance.iloc[position:].to_numpy()
    return changed


# Interface


@each_network
def test_forecasts_are_positive_and_differ_by_horizon(network, history):
    model = quick(network)
    assert isinstance(model, Forecaster)
    model.fit(history)
    values = forecasts(model, history)
    assert all(type(value) is float and value > 0 for value in values)
    assert len(set(values)) == len(HORIZONS)


@each_network
@pytest.mark.parametrize("factor", [0.0, 1e-6, 1e4])
def test_forecasts_stay_positive_and_finite_far_from_the_training_days(
    network, history, factor
):
    model = quick(network)
    model.fit(history)
    extreme = history.assign(variance=history["variance"] * factor)
    assert all(0 < value < np.inf for value in forecasts(model, extreme))


def test_a_day_without_variance_can_be_in_the_training_days(history):
    zeros = history.copy()
    zeros.iloc[[100, 700, -1], 4] = 0.0
    model = quick(LinearNetwork)
    model.fit(zeros)
    assert all(0 < value < np.inf for value in forecasts(model, zeros))


def test_wrong_use_is_refused(history):
    model = quick(LinearNetwork)
    with pytest.raises(RuntimeError, match="fit"):
        model.predict(history, 1)
    with pytest.raises(ValueError, match="too few"):
        model.fit(history.iloc[: WINDOW + 40])
    with pytest.raises(ValueError, match="zero on every"):
        model.fit(history.assign(variance=0.0))
    model.fit(history)
    with pytest.raises(ValueError, match="horizon"):
        model.predict(history, 2)
    with pytest.raises(ValueError, match="at least"):
        model.predict(history.iloc[: WINDOW - 1], 1)


# The same result twice


@each_network
def test_same_seed_gives_the_same_forecasts(network, history):
    first, second, other = (quick(network, seed) for seed in (0, 0, 1))
    for model in (first, second, other):
        model.fit(history)
    assert forecasts(first, history) == forecasts(second, history)
    assert forecasts(first, history) != forecasts(other, history)
    first.fit(history)
    assert forecasts(first, history) == forecasts(second, history)


def test_the_callers_random_state_and_threads_do_not_matter_or_change(history):
    threads = torch.get_num_threads()
    results = []
    try:
        for caller_seed, caller_threads in ((5, 1), (6, 2)):
            torch.manual_seed(caller_seed)
            torch.set_num_threads(caller_threads)
            state = torch.get_rng_state()
            model = quick(LSTMNetwork)
            model.fit(history)
            results.append(forecasts(model, history))
            assert torch.equal(torch.get_rng_state(), state)
            assert torch.get_num_threads() == caller_threads
    finally:
        torch.set_num_threads(threads)
    assert results[0] == results[1]


# No look-ahead


@each_network
def test_walk_forward_does_not_look_ahead(network, history):
    """Checked on every forecast day that has a later one."""
    splits = WalkForward("rolling", train_days=200, refit_every=6)

    def run(table: pd.DataFrame) -> pd.DataFrame:
        return walk_forward("simulated", table, {"it": lambda: quick(network)}, splits)

    table = history.iloc[:232]
    made_on = run(table)["date"].unique()
    assert len(made_on) == 11
    check_no_look_ahead(run, table, dates=made_on[:-1])


@each_network
def test_one_pass_gives_the_same_forecasts_as_one_pass_per_horizon(network, history):
    class OnePerHorizon:
        """The same model without ``predict_all``, so that it is not used."""

        def __init__(self):
            self.model = quick(network)
            self.fit, self.predict = self.model.fit, self.model.predict

    models = {
        "together": lambda: quick(network),
        "one by one": OnePerHorizon,
    }
    splits = WalkForward("expanding", train_days=200, refit_every=10)
    table = walk_forward("a", history.iloc[:240], models, splits)
    together, one_by_one = (
        table.loc[table["model"] == name, "forecast"].to_numpy() for name in models
    )
    assert len(together) == 19 * len(HORIZONS)
    # To the last digit: assert_array_equal has no tolerance.
    np.testing.assert_array_equal(together, one_by_one)


def test_features_match_values_worked_out_by_hand():
    dates = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"])
    prices = pd.DataFrame(
        {
            "open": [100.0, 100.0, 100.0],
            "high": 100 * np.exp([0.02, 0.0, 0.0]),
            "low": 100 * np.exp([0.0, -0.03, 0.0]),
            "close": 100 * np.exp([0.02, -0.03, 0.0]),
        },
        index=dates,
    )
    variance = pd.Series([0.01**2, 0.02**2, 0.0], index=dates)
    values = daily_features(
        make_history(prices, variance), ("scaled_return", "log_variance"), floor=1e-6
    )
    # 0.02 / 0.01, -0.03 / 0.02, and no move on a day without variance.
    np.testing.assert_allclose(values[:, 0], [2.0, -1.5, 0.0])
    np.testing.assert_allclose(values[:, 1], np.log([1e-4, 4e-4, 1e-6]))


def test_a_feature_uses_its_own_day_alone(history):
    day = 700
    changed = history.copy()
    changed.iloc[day] = after(history, 0).iloc[day]
    before, now = (daily_features(t, FEATURES, 1e-12) for t in (history, changed))
    moved = (before != now).any(axis=1)
    assert moved[day]
    assert moved.sum() == 1


def test_a_window_ends_on_the_day_before_its_target_starts(history):
    model = quick(LinearNetwork)
    fitted = model._start(history)
    windows = fitted.windows(history)
    targets = window_targets(history, WINDOW)
    scaled = fitted.scale.apply(history)
    assert len(windows) == len(targets) == len(history) - WINDOW + 1
    for sample in (0, 500, len(windows) - 1):
        last_day = sample + WINDOW - 1
        expected = scaled[last_day - WINDOW + 1 : last_day + 1]
        np.testing.assert_allclose(windows[sample], expected, rtol=1e-5)
        for column, horizon in enumerate(HORIZONS):
            days = history["variance"].iloc[last_day + 1 : last_day + 1 + horizon]
            expected = days.mean() if len(days) == horizon else np.nan
            np.testing.assert_allclose(targets[sample, column], expected, rtol=1e-5)


def test_training_and_validation_targets_share_no_day(history):
    n_training = 1200
    training, validation = hold_out(history, 0.2, WINDOW)
    assert len(training) == n_training

    # Targets of the training part do not see the held-out days ...
    changed = after(history, n_training)
    other, _ = hold_out(changed, 0.2, WINDOW)
    assert torch.equal(
        window_targets(other, WINDOW).nan_to_num(),
        window_targets(training, WINDOW).nan_to_num(),
    )
    # ... and those of the validation part see nothing else.
    changed = history.copy()
    changed.iloc[:n_training] = after(history, 0).iloc[:n_training]
    _, other = hold_out(changed, 0.2, WINDOW)
    assert torch.equal(
        window_targets(other, WINDOW).nan_to_num(),
        window_targets(validation, WINDOW).nan_to_num(),
    )
    assert window_targets(validation, WINDOW).isfinite().any(dim=0).all()


def test_epochs_are_counted_on_the_held_out_split(history, monkeypatch):
    seen = []
    train = NeuralForecaster._train

    def spy(self, fitted, table, epochs):
        seen.append((table.index[-1], epochs, fitted.scale))
        return train(self, fitted, table, epochs)

    monkeypatch.setattr(NeuralForecaster, "_train", spy)
    model = quick(LinearNetwork)
    model.fit(history)
    first, second = seen
    training, _ = hold_out(history, QUICK.validation_share, WINDOW)
    assert first[:2] == (training.index[-1], QUICK.max_epochs)
    assert second[:2] == (history.index[-1], model.epochs)
    # The scale of the first training comes from its own days alone.
    np.testing.assert_array_equal(
        first[2].mean, InputScale.measure(training, FEATURES).mean
    )


def test_inputs_are_scaled_with_the_training_days(history):
    training = history.iloc[:800]
    scale = InputScale.measure(training, FEATURES)
    np.testing.assert_allclose(scale.apply(training).mean(axis=0), 0, atol=1e-9)
    np.testing.assert_allclose(scale.apply(training).std(axis=0), 1)
    louder = history.assign(variance=history["variance"] * np.e**2)
    shift = scale.apply(louder)[:, 0] - scale.apply(history)[:, 0]
    np.testing.assert_allclose(shift, 2 / scale.spread[0])


# Loss and training


def test_qlike_skips_missing_targets_and_accepts_zero():
    log_forecast = torch.log(torch.tensor([[1.0, 2.0], [4.0, 5.0], [8.0, 9.0]]))
    target = torch.tensor([[2.0, 0.0], [2.0, torch.nan], [torch.nan, torch.nan]])
    first = np.mean([np.log(1) + 2 / 1, np.log(4) + 2 / 4])
    second = np.log(2) + 0 / 2
    assert qlike(log_forecast, target).item() == pytest.approx((first + second) / 2)


def test_missing_targets_leave_the_gradient_finite():
    log_forecast = torch.zeros(2, 2, requires_grad=True)
    qlike(log_forecast, torch.tensor([[2.0, torch.nan], [2.0, torch.nan]])).backward()
    assert log_forecast.grad.isfinite().all()


def test_qlike_is_lowest_at_the_mean_not_at_the_mean_of_the_log():
    target = torch.tensor(np.random.default_rng(0).lognormal(size=(5000, 1)))
    grid = torch.linspace(-1, 1.5, 251, dtype=torch.float64)
    losses = [qlike(torch.full_like(target, x), target).item() for x in grid]
    best = grid[int(np.argmin(losses))].item()
    assert best == pytest.approx(np.log(target.mean().item()), abs=0.011)
    assert best > target.log().mean().item() + 0.4


@pytest.fixture(scope="module")
def known_process():
    """Log variance follows an AR(1), so the conditional mean is known exactly."""
    persistence, shock_sd, level = 0.9, 0.4, np.log(1e-4)
    rng = np.random.default_rng(3)
    n_days = 6000
    x = np.zeros(n_days)
    for day in range(1, n_days):
        x[day] = persistence * x[day - 1] + rng.normal(scale=shock_sd)
    dates = pd.bdate_range("2000-01-03", periods=n_days)
    flat = pd.DataFrame(100.0, index=dates, columns=["open", "high", "low", "close"])
    history = make_history(flat, pd.Series(np.exp(level + x), index=dates))

    def conditional_mean(horizon):
        steps = np.arange(1, horizon + 1)
        spread = shock_sd**2 * (1 - persistence ** (2 * steps)) / (1 - persistence**2)
        mean = level + np.outer(x, persistence**steps) + spread / 2
        return np.exp(mean).mean(axis=1)

    return history, conditional_mean


@each_network
def test_forecasts_match_the_known_conditional_mean(network, known_process):
    """The exponential of a perfect forecast of the log would be 8% too low at
    one day: exp(-0.4**2 / 2) = 0.92. So this also shows there is no such bias.
    The upper bound is looser: one of five seeds of the transformer was 7% high."""
    history, conditional_mean = known_process
    n_training = 5000
    model = NeuralForecaster(network, window=5)
    model.fit(history.iloc[:n_training])
    fitted = model._fitted
    with torch.no_grad():
        log_forecast = fitted.log_forecast(fitted.windows(history))
    days = slice(n_training, None)
    for column, horizon in enumerate(HORIZONS):
        ratio = np.exp(log_forecast[:, column].numpy()[days.start - 4 :])
        ratio = ratio / conditional_mean(horizon)[days]
        assert 0.95 < ratio.mean() < 1.1
        assert ratio.std() < 0.2


@each_network
def test_models_beat_the_training_mean_on_simulated_prices(network, market, history):
    n_training = 1000
    model = NeuralForecaster(network, window=WINDOW)
    model.fit(history.iloc[:n_training])
    level = history["variance"].iloc[:n_training].mean()
    for horizon in HORIZONS:
        truth = forward_mean_variance(market.true_variance, horizon).dropna()
        days = range(n_training - 1, len(truth), 5)
        truth = truth.iloc[list(days)].to_numpy()
        forecast = np.array(
            [model.predict(history.iloc[: day + 1], horizon) for day in days]
        )
        loss = np.mean(np.log(forecast) + truth / forecast)
        assert loss < np.mean(np.log(level) + truth / level) - 0.05
