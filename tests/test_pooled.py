import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch", reason="needs uv run --group neural")

from volforecast.models.neural import (  # noqa: E402
    WINDOW,
    LinearNetwork,
    LSTMNetwork,
    NeuralForecaster,
    TrainingSettings,
)
from volforecast.models.pooled import (  # noqa: E402
    PooledForecaster,
    _Samples,
    hold_out_dates,
)
from volforecast.models.transformer import TransformerNetwork  # noqa: E402
from volforecast.simulate import simulate_market  # noqa: E402
from volforecast.splits import WalkForward  # noqa: E402
from volforecast.types import HORIZONS, GroupForecaster, make_history  # noqa: E402
from volforecast.walkforward import (  # noqa: E402
    check_no_look_ahead,
    walk_forward_group,
)

QUICK = TrainingSettings(max_epochs=2, patience=2)
every_network = pytest.mark.parametrize(
    "network", [LinearNetwork, LSTMNetwork, TransformerNetwork]
)


def simulated(days, seed, factor=1.0):
    market = simulate_market(days, seed)
    realised = (market.intraday_returns**2).sum(axis=1)
    return make_history(market.prices, factor * realised)


@pytest.fixture(scope="module")
def histories():
    """Assets of different levels, and one without some of the days."""
    holes = simulated(300, 2, factor=100)
    return {
        "a": simulated(300, 0),
        "b": simulated(300, 1, factor=0.01),
        "c": holes[np.arange(300) % 13 != 5],
    }


@every_network
def test_it_forecasts_every_asset_on_its_own_scale(network, histories):
    model = PooledForecaster(network, settings=QUICK)
    assert isinstance(model, GroupForecaster)
    model.fit(histories)
    for asset, history in histories.items():
        level = history["variance"].mean()
        forecasts = [model.predict(asset, history, horizon) for horizon in HORIZONS]
        assert len(set(forecasts)) == len(HORIZONS)
        assert all(level / 20 < forecast < 20 * level for forecast in forecasts)


@every_network
def test_one_pass_gives_the_same_forecasts_as_one_pass_per_horizon(network, histories):
    model = PooledForecaster(network, settings=QUICK)
    model.fit(histories)
    for asset, history in histories.items():
        one_by_one = [model.predict(asset, history, horizon) for horizon in HORIZONS]
        # Lists of floats are equal only to the last digit.
        assert model.predict_all(asset, history, HORIZONS) == one_by_one
        assert model.predict_all(asset, history, (22, 1)) == one_by_one[::-2]


def test_same_seed_gives_the_same_forecasts_and_another_seed_does_not(histories):
    def forecast(seed):
        model = PooledForecaster(TransformerNetwork, seed, settings=QUICK)
        model.fit(histories)
        return model.predict("a", histories["a"], 5)

    assert forecast(0) == forecast(0)
    assert forecast(0) != forecast(1)


def test_a_group_of_one_asset_is_the_model_of_that_asset(histories):
    settings = TrainingSettings(max_epochs=3, patience=3)
    alone = NeuralForecaster(LSTMNetwork, seed=4, settings=settings)
    group = PooledForecaster(LSTMNetwork, seed=4, settings=settings)
    alone.fit(histories["a"])
    group.fit({"a": histories["a"]})
    assert group.epochs == alone.epochs
    for horizon in HORIZONS:
        expected = alone.predict(histories["a"], horizon)
        assert group.predict("a", histories["a"], horizon) == pytest.approx(
            expected, rel=1e-6
        )


@every_network
def test_no_forecast_looks_ahead(network, histories):
    def run(table):
        days = np.arange(len(table))
        holes = table.assign(variance=3 * table["variance"])[days % 9 != 4]
        return walk_forward_group(
            {"all": table, "holes": holes},
            {"network": lambda: PooledForecaster(network, settings=QUICK)},
            WalkForward("expanding", train_days=200, refit_every=20),
        )

    table = histories["a"].iloc[:270]
    # The first fit, a day before a refit, a refit and the last day but some.
    made_on = table.index[199:248]
    check_no_look_ahead(run, table, dates=made_on[[0, 19, 20, 30]])


def test_every_asset_is_held_out_from_the_same_date(histories):
    training, validation = hold_out_dates(histories, 0.2, WINDOW)
    last = max(history.index[-1] for history in training.values())
    for asset, history in histories.items():
        pd.testing.assert_frame_equal(training[asset], history[:last])
        # Before the held-out days, only what fills the first window.
        first_forecast = validation[asset].index[WINDOW - 1]
        assert first_forecast == training[asset].index[-1]
        assert validation[asset].index[-1] == history.index[-1]
    assert (histories["a"].index > last).mean() == pytest.approx(0.2, abs=0.01)


def test_a_sample_joins_the_window_the_level_and_the_target_of_one_asset(histories):
    model = PooledForecaster(LinearNetwork)
    fitted = model._start(histories)
    samples = _Samples.of(fitted, histories)
    # The first window of b comes after every window of a but the last one.
    position = 0
    for asset, history in histories.items():
        n = len(history) - WINDOW
        own = fitted[asset]
        assert torch.equal(samples.windows[position], own.windows(history)[0])
        assert torch.equal(samples.windows[position + n - 1], own.windows(history)[-2])
        assert samples.log_levels[position].item() == pytest.approx(own.scale.log_level)
        tomorrow = history["variance"].iloc[WINDOW]
        assert samples.targets[position, 0].item() == pytest.approx(tomorrow)
        last = history["variance"].iloc[-1]
        assert samples.targets[position + n - 1, 0].item() == pytest.approx(last)
        position += n
    assert position == len(samples.targets) == len(samples.windows)


def test_scales_come_from_the_training_days_of_each_asset(histories):
    model = PooledForecaster(LinearNetwork, settings=QUICK)
    model.fit(histories)
    for asset, history in histories.items():
        scale = model._fitted[asset].scale
        assert scale.log_level == pytest.approx(np.log(history["variance"].mean()))
    networks = {id(fitted.network) for fitted in model._fitted.values()}
    assert len(networks) == 1


def test_epochs_are_counted_with_scales_that_have_not_seen_the_held_out_days(
    histories, monkeypatch
):
    measured = []
    start = PooledForecaster._start

    def record(self, given):
        measured.append({asset: history.index[-1] for asset, history in given.items()})
        return start(self, given)

    monkeypatch.setattr(PooledForecaster, "_start", record)
    PooledForecaster(LinearNetwork, settings=QUICK).fit(histories)
    training, _ = hold_out_dates(histories, QUICK.validation_share, WINDOW)
    expected = [{a: h.index[-1] for a, h in t.items()} for t in (training, histories)]
    assert measured == expected


def test_wrong_use_is_refused(histories):
    model = PooledForecaster(LinearNetwork, settings=QUICK)
    with pytest.raises(RuntimeError):
        model.predict("a", histories["a"], 1)
    with pytest.raises(ValueError, match="b has too few days"):
        model.fit({"a": histories["a"], "b": histories["b"].iloc[-80:]})
    model.fit(histories)
    with pytest.raises(ValueError, match="without other"):
        model.predict("other", histories["a"], 1)
    with pytest.raises(ValueError, match="horizon"):
        model.predict("a", histories["a"], 2)
