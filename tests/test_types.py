import numpy as np
import pandas as pd
import pytest

from volforecast.types import (
    FORECAST_COLUMNS,
    HISTORY_COLUMNS,
    Forecaster,
    check_forecasts,
    check_history,
    check_prices,
    check_variance,
    make_history,
)


@pytest.fixture
def prices() -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=3, freq="B")
    return pd.DataFrame(
        {
            "open": [100.0, 101.0, 99.0],
            "high": [102.0, 101.0, 100.0],
            "low": [99.0, 98.0, 99.0],
            "close": [101.0, 99.0, 100.0],
        },
        index=dates,
    )


@pytest.fixture
def variance(prices) -> pd.Series:
    return pd.Series([1e-4, 4e-4, 0.0], index=prices.index)


@pytest.fixture
def forecasts() -> pd.DataFrame:
    dates = pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02"])
    return pd.DataFrame(
        {
            "asset": ["A", "A", "A"],
            "date": dates,
            "horizon": [1, 5, 1],
            "model": ["ewma", "ewma", "ewma"],
            "forecast": [1e-4, 2e-4, 1e-4],
            "realised": [2e-4, 2e-4, 0.0],
        }
    )


def test_valid_prices_pass(prices):
    assert check_prices(prices) is prices


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda p: p.drop(columns="open"), "columns"),
        (lambda p: p[["close", "open", "high", "low"]], "columns"),
        (lambda p: p.reset_index(drop=True), "DatetimeIndex"),
        (lambda p: p.tz_localize("UTC"), "timezone"),
        (lambda p: p.iloc[::-1], "ascending"),
        (lambda p: p.iloc[[0, 1, 1]], "repeated"),
        (lambda p: p.set_axis([*p.index[:2], pd.NaT]), "missing dates"),
        (lambda p: p.set_axis(p.index + pd.Timedelta(hours=12)), "midnight"),
        (lambda p: p.assign(close=[101.0, np.nan, 100.0]), "missing"),
        (lambda p: p.assign(low=[99.0, 0.0, 99.0]), "positive"),
        (lambda p: p.assign(high=[100.5, 101.0, 100.0]), "high"),
        (lambda p: p.assign(low=[99.0, 98.0, 99.5]), "low"),
    ],
)
def test_bad_prices_are_rejected(prices, change, message):
    with pytest.raises(ValueError, match=message):
        check_prices(change(prices))


@pytest.mark.parametrize("bad", [-1e-6, np.nan, np.inf])
def test_bad_variance_is_rejected(variance, bad):
    variance.iloc[1] = bad
    with pytest.raises(ValueError, match="variance"):
        check_variance(variance)


@pytest.mark.parametrize("unit", ["s", "us", "ns"])
@pytest.mark.parametrize("first", ["1969-12-30", "2024-01-01"])
def test_a_date_must_be_at_midnight_in_any_unit(prices, unit, first):
    dates = pd.date_range(first, periods=3).as_unit(unit)
    check_prices(prices.set_axis(dates))
    for off in (pd.Timedelta(1, unit), pd.Timedelta(-1, unit)):
        moved = dates[:1].append(dates[1:2] + off).append(dates[2:])
        with pytest.raises(ValueError, match="midnight"):
            check_prices(prices.set_axis(moved))


def test_history_is_prices_plus_variance(prices, variance):
    history = make_history(prices, variance)
    assert tuple(history.columns) == HISTORY_COLUMNS
    assert check_history(history) is history
    pd.testing.assert_series_equal(history["variance"], variance, check_names=False)
    assert "variance" not in prices, "the input must not change"


def test_history_refuses_dates_that_do_not_match(prices, variance):
    shifted = variance.shift(1, freq="B")
    with pytest.raises(ValueError, match="same dates"):
        make_history(prices, shifted)
    with pytest.raises(ValueError, match="same dates"):
        make_history(prices, variance.iloc[:-1])


def test_valid_forecasts_pass(forecasts):
    assert tuple(forecasts.columns) == FORECAST_COLUMNS
    assert check_forecasts(forecasts) is forecasts


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda f: f.drop(columns="realised"), "columns"),
        (lambda f: f.assign(horizon=1, date=f["date"].iloc[0]), "more than one"),
        (lambda f: f.assign(date=f["date"].dt.strftime("%Y-%m-%d")), "date"),
        (lambda f: f.assign(date=f["date"].dt.tz_localize("UTC")), "date"),
        (lambda f: f.assign(date=f["date"] + pd.Timedelta(hours=12)), "midnight"),
        (lambda f: f.assign(model=["ewma", None, "ewma"]), "cannot be missing"),
        (lambda f: f.assign(horizon=[0, 5, 1]), "horizon"),
        (lambda f: f.assign(horizon=[1.5, 5.0, 1.0]), "horizon"),
        (lambda f: f.assign(forecast=[0.0, 1e-4, 1e-4]), "positive"),
        (lambda f: f.assign(forecast=[np.nan, 1e-4, 1e-4]), "missing"),
        (lambda f: f.assign(realised=[-1e-4, 1e-4, 1e-4]), "negative"),
    ],
)
def test_bad_forecasts_are_rejected(forecasts, change, message):
    with pytest.raises(ValueError, match=message):
        check_forecasts(change(forecasts))


def test_models_must_share_the_realised_value(forecasts):
    other = forecasts.assign(model="har")
    both = pd.concat([forecasts, other], ignore_index=True)
    assert check_forecasts(both) is both
    both.loc[3, "realised"] *= 1.01
    with pytest.raises(ValueError, match="different realised"):
        check_forecasts(both)


def test_forecaster_protocol_needs_both_methods():
    class LastVariance:
        def fit(self, history: pd.DataFrame) -> None:
            pass

        def predict(self, history: pd.DataFrame, horizon: int) -> float:
            return float(history["variance"].iloc[-1])

    class FitOnly:
        def fit(self, history: pd.DataFrame) -> None:
            pass

    assert isinstance(LastVariance(), Forecaster)
    assert not isinstance(FitOnly(), Forecaster)
