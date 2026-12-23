import numpy as np
import pandas as pd
import pytest

from volforecast.ranges import garman_klass, parkinson, rogers_satchell
from volforecast.simulate import simulate_market
from volforecast.types import check_variance

ESTIMATORS = [parkinson, garman_klass, rogers_satchell]


def one_day(open_: float, high: float, low: float, close: float) -> pd.DataFrame:
    """One day of prices, given as log distances from 100."""
    logs = {"open": open_, "high": high, "low": low, "close": close}
    prices = {name: [100 * np.exp(value)] for name, value in logs.items()}
    return pd.DataFrame(prices, index=pd.to_datetime(["2024-01-01"]))


@pytest.fixture(scope="module")
def market():
    return simulate_market(20_000, seed=11)


@pytest.mark.parametrize(
    ("estimator", "expected"),
    [
        # Open 0, high +2%, low -1%, close +1%, in logs.
        # Range 0.03: 0.0009 / 2.772589.
        (parkinson, 3.24606e-4),
        # 0.0009 / 2 - 0.386294 * 0.0001.
        (garman_klass, 4.11371e-4),
        # 0.01 * 0.02 + 0.02 * 0.01.
        (rogers_satchell, 4.0e-4),
    ],
)
def test_hand_worked_example(estimator, expected):
    estimate = estimator(one_day(0.0, 0.02, -0.01, 0.01))
    assert estimate.iloc[0] == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize("estimator", ESTIMATORS)
@pytest.mark.parametrize("turbulent", [False, True])
def test_close_to_the_true_variance_in_each_period(market, estimator, turbulent):
    """The mean ratio to the truth is 1 within four standard errors (under 4%)."""
    ratio = estimator(market.prices) / market.true_variance
    ratio = ratio[market.turbulent == turbulent]
    tolerance = 4 * ratio.std() / np.sqrt(len(ratio))
    assert tolerance < 0.04
    assert ratio.mean() == pytest.approx(1, abs=tolerance)


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_less_noisy_than_squared_returns(market, estimator):
    """The ratio of the noise variances is 4.9 for Parkinson, more for the others.

    Squared returns have relative variance 2. For Parkinson, E[range^4] is
    9 zeta(3) variance^2, which gives 0.407, and 2 / 0.407 = 4.9.
    """
    returns = np.log(market.prices["close"] / market.prices["open"])
    noise_of_returns = (returns**2 / market.true_variance).var()
    noise = (estimator(market.prices) / market.true_variance).var()
    assert 4.5 < noise_of_returns / noise < 8.5


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_too_low_when_prices_are_seen_every_five_minutes(market, estimator):
    """With 78 prices a day the estimates are about 15 to 20% too low."""
    path = market.intraday_returns.cumsum(axis=1)
    seen = pd.DataFrame(
        {
            "open": 1.0,
            "high": np.exp(path.max(axis=1).clip(lower=0)),
            "low": np.exp(path.min(axis=1).clip(upper=0)),
            "close": np.exp(path.iloc[:, -1]),
        }
    )
    ratio = (estimator(seen) / market.true_variance).mean()
    assert 0.75 < ratio < 0.90


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_output_is_a_valid_variance_series(market, estimator):
    estimate = check_variance(estimator(market.prices))
    assert estimate.index.equals(market.prices.index)


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_the_price_level_does_not_matter(market, estimator):
    prices = market.prices.iloc[:100]
    np.testing.assert_allclose(estimator(prices * 7), estimator(prices), rtol=1e-6)


def test_days_that_give_zero():
    still = one_day(0.0, 0.0, 0.0, 0.0)
    assert all(estimator(still).iloc[0] == 0 for estimator in ESTIMATORS)
    straight_up = one_day(-0.01, 0.02, -0.01, 0.02)
    assert rogers_satchell(straight_up).iloc[0] == 0
    assert parkinson(straight_up).iloc[0] > 0
    assert garman_klass(straight_up).iloc[0] > 0


def test_bad_prices_are_refused():
    with pytest.raises(ValueError, match="high"):
        parkinson(one_day(0.0, -0.01, -0.02, 0.0))
