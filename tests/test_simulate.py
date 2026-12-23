"""Tolerances are four standard errors of each statistic, computed in the test.

The seeds are fixed, so a test that passes keeps passing.
"""

import numpy as np
import pandas as pd
import pytest

from volforecast.simulate import (
    VarianceSettings,
    simulate_market,
    simulate_prices,
    simulate_variance,
)
from volforecast.types import check_prices, check_variance

N_DAYS = 20_000


@pytest.fixture(scope="module")
def market():
    return simulate_market(N_DAYS, seed=1)


def squared_returns_over_truth(market) -> pd.Series:
    """Squared daily returns over the true variance: mean 1 and variance 2."""
    close = np.log(market.prices["close"])
    return (close.diff() ** 2 / market.true_variance).dropna()


def test_sample_variance_matches_a_constant_true_variance():
    true_variance = 0.20**2 / 252
    dates = pd.bdate_range("1950-01-02", periods=N_DAYS)
    variance = pd.Series(true_variance, index=dates)
    prices, _ = simulate_prices(variance, seed=2)
    sample = np.log(prices["close"]).diff().var()
    # The relative standard error is sqrt(2 / 20,000) = 1%, so 4% in all.
    assert sample == pytest.approx(true_variance, rel=4 * np.sqrt(2 / N_DAYS))


@pytest.mark.parametrize("turbulent", [False, True])
def test_returns_match_the_true_variance_in_each_period(market, turbulent):
    ratio = squared_returns_over_truth(market)
    ratio = ratio[market.turbulent.loc[ratio.index] == turbulent]
    assert len(ratio) > 1_000
    assert ratio.mean() == pytest.approx(1, abs=4 * np.sqrt(2 / len(ratio)))


def test_intraday_returns_match_the_true_variance(market):
    returns = market.intraday_returns
    ratio = (returns**2).sum(axis=1) / market.true_variance
    assert ratio.mean() == pytest.approx(1, abs=4 * np.sqrt(2 / returns.size))


def test_intraday_returns_add_up_to_the_day(market):
    daily = np.log(market.prices["close"] / market.prices["open"])
    np.testing.assert_allclose(market.intraday_returns.sum(axis=1), daily, atol=1e-12)


def test_range_matches_a_continuous_path(market):
    """E[log(high/low)^2] = 4 log(2) variance (Parkinson 1980)."""
    log_range = np.log(market.prices["high"] / market.prices["low"])
    ratio = log_range**2 / (4 * np.log(2)) / market.true_variance
    assert ratio.mean() == pytest.approx(1, abs=4 * ratio.std() / np.sqrt(N_DAYS))


def test_output_follows_the_shared_interfaces(market):
    check_prices(market.prices)
    check_variance(market.true_variance)
    for table in (market.intraday_returns, market.true_variance, market.turbulent):
        assert table.index.equals(market.prices.index)
    opens, closes = market.prices["open"], market.prices["close"]
    np.testing.assert_allclose(opens.iloc[1:], closes.iloc[:-1])


def test_there_are_calm_and_turbulent_periods(market):
    settings = VarianceSettings()
    # In the long run (1 - 0.99) / (1 - 0.99 + 1 - 0.97) = 25% of days.
    assert 0.15 < market.turbulent.mean() < 0.35
    changes = market.turbulent.astype(int).diff().abs().sum()
    assert N_DAYS / changes > 20, "periods should last weeks, not days"
    medians = market.true_variance.groupby(market.turbulent).median()
    ratio = settings.turbulent_level / settings.calm_level
    assert medians[True] / medians[False] == pytest.approx(ratio, rel=0.2)


def test_the_seed_fixes_the_result():
    first, again, other = (simulate_market(50, seed) for seed in (3, 3, 4))
    pd.testing.assert_frame_equal(first.prices, again.prices)
    pd.testing.assert_series_equal(first.true_variance, again.true_variance)
    assert not np.allclose(first.prices, other.prices)


def test_settings_change_the_variance():
    steady = VarianceSettings(stay_calm=1.0, stay_turbulent=0.0, shock_sd=0.0)
    variance, turbulent = simulate_variance(100, seed=5, settings=steady)
    assert not turbulent.any()
    np.testing.assert_allclose(variance, steady.calm_level)


def test_zero_variance_leaves_the_price_still():
    dates = pd.bdate_range("2024-01-01", periods=3)
    prices, _ = simulate_prices(pd.Series(0.0, index=dates), seed=6)
    np.testing.assert_allclose(prices, 100.0)
