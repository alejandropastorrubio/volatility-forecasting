import numpy as np
import pandas as pd
import pytest

from volforecast.realised import realised_variance
from volforecast.simulate import STEPS_PER_DAY, simulate_market
from volforecast.types import check_variance, make_history

N_DAYS = 3_000


def bars_from_logs(log_open: np.ndarray, log_close: np.ndarray, dates) -> pd.DataFrame:
    """One-minute bars from 09:30, given log prices of shape (days, bars)."""
    minutes = pd.to_timedelta(9 * 60 + 30 + np.arange(log_open.shape[1]), unit="min")
    index = pd.DatetimeIndex([date + minute for date in dates for minute in minutes])
    prices = {"open": np.exp(log_open.ravel()), "close": np.exp(log_close.ravel())}
    return pd.DataFrame(prices, index=index)


@pytest.fixture(scope="module")
def market():
    return simulate_market(N_DAYS, seed=21)


@pytest.fixture(scope="module")
def log_prices(market) -> tuple[np.ndarray, np.ndarray]:
    returns = market.intraday_returns.to_numpy()
    day_open = np.log(market.prices["open"].to_numpy())[:, None]
    log_close = day_open + returns.cumsum(axis=1)
    return log_close - returns, log_close


@pytest.fixture(scope="module")
def bars(market, log_prices) -> pd.DataFrame:
    return bars_from_logs(*log_prices, market.prices.index)


def test_hand_worked_example():
    # Log closes 1%, 3%, 2%, 2%, 5% from an open of 0, two bars at a time:
    # returns of 3%, -1% and, from the one bar left over, 3%.
    log_close = np.array([[0.01, 0.03, 0.02, 0.02, 0.05]])
    log_open = np.array([[0.0, 0.01, 0.03, 0.02, 0.02]])
    bars = bars_from_logs(log_open, log_close, pd.to_datetime(["2024-01-01"]))
    assert realised_variance(bars, every=2).iloc[0] == pytest.approx(0.0019)
    assert realised_variance(bars, every=5).iloc[0] == pytest.approx(0.0025)


def test_one_bar_per_return_equals_the_sum_of_squares(market, bars):
    expected = (market.intraday_returns**2).sum(axis=1)
    np.testing.assert_allclose(realised_variance(bars, every=1), expected, rtol=1e-6)


@pytest.mark.parametrize("every", [1, 5])
@pytest.mark.parametrize("turbulent", [False, True])
def test_close_to_the_true_variance_in_each_period(market, bars, every, turbulent):
    """The mean ratio to the truth is 1 within four standard errors (under 6%)."""
    ratio = realised_variance(bars, every) / market.true_variance
    ratio = ratio[market.turbulent == turbulent]
    tolerance = 4 * ratio.std() / np.sqrt(len(ratio))
    assert tolerance < 0.06
    assert ratio.mean() == pytest.approx(1, abs=tolerance)


def test_more_returns_give_less_noise(market, bars):
    """With n equal returns a day, the ratio to the truth has variance 2 / n."""
    ratio = realised_variance(bars, every=1) / market.true_variance
    assert ratio.var() == pytest.approx(2 / STEPS_PER_DAY, rel=0.15)
    assert (realised_variance(bars, every=6) / market.true_variance).var() == (
        pytest.approx(2 / 13, rel=0.15)
    )


def test_price_noise_raises_the_estimate_less_with_longer_returns(market, log_prices):
    """Independent noise adds about 2 n (noise variance) with n returns a day."""
    noise_sd = 5e-4
    noise = np.random.default_rng(22).normal(scale=noise_sd, size=log_prices[1].shape)
    noisy = bars_from_logs(log_prices[0], log_prices[1] + noise, market.prices.index)
    clean = bars_from_logs(*log_prices, market.prices.index)
    for every in (1, 6):
        rise = realised_variance(noisy, every) - realised_variance(clean, every)
        n_returns = STEPS_PER_DAY / every
        # The open has no noise, so the first return carries only one term.
        assert rise.mean() == pytest.approx((2 * n_returns - 1) * noise_sd**2, rel=0.1)


def test_each_day_uses_its_own_bars_only(bars):
    before = realised_variance(bars)
    changed = bars.copy()
    day = before.index[10]
    changed.loc[changed.index.normalize() == day, "close"] *= 1.5
    after = realised_variance(changed)
    assert list(before.index[before != after]) == [day]


def test_days_may_differ_in_length(bars):
    whole = realised_variance(bars)
    short_day = whole.index[1]
    time = bars.index - bars.index.normalize()
    late = (bars.index.normalize() == short_day) & (time > pd.Timedelta(hours=10))
    cut = realised_variance(bars[~late])
    assert cut.index.equals(whole.index)
    assert list(whole.index[whole != cut]) == [short_day]
    assert cut[short_day] < whole[short_day]


def test_a_day_shorter_than_one_return_starts_at_its_own_open():
    """Two days of two bars, sampled every five: one return a day."""
    log_open = np.array([[0.0, 0.01], [0.50, 0.52]])
    log_close = np.array([[0.01, 0.03], [0.52, 0.51]])
    bars = bars_from_logs(
        log_open, log_close, pd.to_datetime(["2024-01-01", "2024-01-02"])
    )
    np.testing.assert_allclose(realised_variance(bars, every=5), [0.03**2, 0.01**2])


def test_output_fits_the_history_table(market, bars):
    variance = check_variance(realised_variance(bars))
    history = make_history(market.prices, variance)
    assert len(history) == N_DAYS


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda b: b.iloc[:0], "no bars"),
        (lambda b: b.tz_localize("UTC"), "timezone"),
        (lambda b: b.iloc[::-1], "ascending"),
        (lambda b: b.iloc[[0, 0, 1]], "repeats"),
        (lambda b: b.assign(close=0.0), "positive"),
        (lambda b: b.assign(open=np.nan), "finite"),
    ],
)
def test_bad_bars_are_refused(bars, change, message):
    with pytest.raises(ValueError, match=message):
        realised_variance(change(bars.iloc[:100]))


def test_every_must_be_positive(bars):
    with pytest.raises(ValueError, match="every"):
        realised_variance(bars, every=0)
