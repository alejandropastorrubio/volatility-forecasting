import numpy as np
import pandas as pd
import pytest

from volforecast.losses import qlike, squared_error

LOSSES = [qlike, squared_error]


def test_hand_worked_values():
    np.testing.assert_allclose(squared_error([3.0, 0.0], [1.0, 2.0]), [4.0, 4.0])
    # log(1) + 3 / 1 and log(2) + 0 / 2
    np.testing.assert_allclose(qlike([3.0, 0.0], [1.0, 2.0]), [3.0, np.log(2)])


def test_qlike_differences_match_the_form_that_is_zero_for_a_perfect_forecast():
    rng = np.random.default_rng(1)
    realised, a, b = rng.lognormal(-9, 1, (3, 100))

    def other_form(realised, forecast):
        ratio = realised / forecast
        return ratio - np.log(ratio) - 1

    np.testing.assert_allclose(
        qlike(realised, a) - qlike(realised, b),
        other_form(realised, a) - other_form(realised, b),
        atol=1e-12,
    )


def test_qlike_punishes_forecasts_that_are_too_low_more():
    perfect, too_low, too_high = qlike([1.0] * 3, [1.0, 0.5, 2.0])
    assert perfect < too_high < too_low


@pytest.mark.parametrize("loss", LOSSES)
def test_the_best_constant_forecast_is_the_mean_with_zero_days_included(loss):
    realised = np.array([0.0, 0.0, 1.0, 2.0, 7.0])
    candidates = np.arange(0.5, 6, 0.25)
    average = [
        loss(realised, np.full_like(realised, forecast)).mean()
        for forecast in candidates
    ]
    assert candidates[np.argmin(average)] == realised.mean()


@pytest.mark.parametrize("loss", LOSSES)
@pytest.mark.parametrize(
    ("realised", "forecast", "message"),
    [
        ([1.0, 1.0], [1.0, 0.0], "positive"),
        ([1.0, 1.0], [1.0, -1.0], "positive"),
        ([1.0, -1.0], [1.0, 1.0], "negative"),
        ([1.0, np.nan], [1.0, 1.0], "missing"),
        ([1.0, 1.0], [1.0, np.inf], "infinite"),
        ([1.0, 1.0], [1.0], "shape"),
        (1.0, [1.0, 1.0], "shape"),
    ],
)
def test_bad_input_is_refused(loss, realised, forecast, message):
    with pytest.raises(ValueError, match=message):
        loss(realised, forecast)


@pytest.mark.parametrize("loss", LOSSES)
def test_series_on_different_dates_are_refused(loss):
    dates = pd.date_range("2024-01-01", periods=3)
    realised = pd.Series([1.0, 2.0, 3.0], index=dates)
    shifted = pd.Series([1.0, 2.0, 3.0], index=dates + pd.Timedelta(days=1))
    with pytest.raises(ValueError, match="index"):
        loss(realised, shifted)
    assert loss(realised, realised).shape == (3,)
