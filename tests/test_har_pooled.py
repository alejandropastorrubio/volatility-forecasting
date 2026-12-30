import numpy as np
import pandas as pd
import pytest

from volforecast.models.har import har_features
from volforecast.models.har_pooled import PooledHARLog
from volforecast.simulate import simulate_market
from volforecast.targets import forward_mean_variance
from volforecast.types import HORIZONS, make_history


def history_of(variance):
    """Prices do not matter to this model, so they stay flat."""
    index = pd.bdate_range("2000-01-03", periods=len(variance))
    prices = pd.DataFrame(1.0, index, ["open", "high", "low", "close"])
    return make_history(prices, pd.Series(np.asarray(variance), index=index))


@pytest.fixture(scope="module")
def histories():
    found = {}
    for seed in range(4):
        market = simulate_market(1500, seed)
        realised = (market.intraday_returns**2).sum(axis=1)
        found[f"asset {seed}"] = make_history(market.prices, realised)
    return found


def test_it_recovers_the_coefficients_that_made_the_data():
    # log v[t+1] = c + 0.4 log v[t] + 0.3 log week[t] + 0.2 log month[t] + noise,
    # the same for three assets whose levels are far apart.
    histories = {}
    for number, level in enumerate((1e-6, 1e-4, 1e-2)):
        noise = np.random.default_rng(number).normal(scale=0.3, size=20000)
        v = list(np.ones(22))
        for shock in noise:
            week, month = np.mean(v[-5:]), np.mean(v[-22:])
            v.append(v[-1] ** 0.4 * week**0.3 * month**0.2 * np.exp(shock))
        histories[str(number)] = history_of(level * np.array(v))
    model = PooledHARLog()
    model.fit(histories)
    slopes = model.coefficients.loc[1, ["daily", "weekly", "monthly"]]
    np.testing.assert_allclose(slopes, [0.4, 0.3, 0.2], atol=0.03)
    # The mean of exp(noise) is the correction the forecast needs.
    assert model.corrections[1] == pytest.approx(np.exp(0.3**2 / 2), rel=0.01)


def test_units_do_not_matter(histories):
    model, scaled = PooledHARLog(), PooledHARLog()
    model.fit(histories)
    changed = histories["asset 1"].assign(variance=histories["asset 1"].variance * 1e4)
    scaled.fit(histories | {"asset 1": changed})
    for horizon in HORIZONS:
        for asset, factor in (("asset 0", 1), ("asset 1", 1e4)):
            history = changed if factor > 1 else histories[asset]
            expected = factor * model.predict(asset, histories[asset], horizon)
            assert scaled.predict(asset, history, horizon) == pytest.approx(expected)


def test_the_level_is_exact_on_the_days_it_was_fitted_on(histories):
    model = PooledHARLog()
    model.fit(histories)
    for horizon in HORIZONS:
        intercept, *slopes = model.coefficients.loc[horizon]
        ratios = []
        for asset, history in histories.items():
            level = model.levels[asset]
            logs = np.log(har_features(history["variance"] / level))
            forecasts = (
                level * model.corrections[horizon] * np.exp(intercept + logs @ slopes)
            )
            for day in (21, 700, 1499):
                forecast = model.predict(asset, history.iloc[: day + 1], horizon)
                assert forecast == pytest.approx(forecasts.iloc[day])
            ratios.append(
                forward_mean_variance(history["variance"], horizon) / forecasts
            )
        assert pd.concat(ratios).mean() == pytest.approx(1)


def test_a_day_of_zero_is_accepted(histories):
    changed = histories["asset 2"].copy()
    changed.iloc[[40, -1], changed.columns.get_loc("variance")] = 0
    model = PooledHARLog()
    model.fit(histories | {"asset 2": changed})
    assert model.predict("asset 2", changed, 1) > 0


def test_a_day_below_the_smallest_of_its_asset_counts_as_that_one(histories):
    model = PooledHARLog()
    model.fit(histories)
    for asset, history in histories.items():
        smallest = history["variance"].min()
        # Every day the same, so the three averages are at the floor or below it.
        at, below = (history.assign(variance=v) for v in (smallest, smallest / 100))
        for horizon in HORIZONS:
            expected = model.predict(asset, at, horizon)
            assert model.predict(asset, below, horizon) == pytest.approx(expected)


def test_wrong_use_is_refused(histories):
    model = PooledHARLog()
    history = histories["asset 0"]
    with pytest.raises(RuntimeError):
        model.predict("asset 0", history, 1)
    with pytest.raises(ValueError, match="too short"):
        model.fit({"asset 0": history.iloc[:24]})
    with pytest.raises(ValueError, match="zero on every day"):
        model.fit({"flat": history.assign(variance=0.0)})
    model.fit(histories)
    with pytest.raises(ValueError, match="without other"):
        model.predict("other", history, 1)
    with pytest.raises(ValueError, match="horizon"):
        model.predict("asset 0", history, 2)
    with pytest.raises(ValueError, match="22 days"):
        model.predict("asset 0", history.iloc[:21], 1)
