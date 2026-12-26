import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from volforecast.dm import (
    MAX_TERMS,
    cosine_terms,
    diebold_mariano,
    mean_and_standard_error,
)
from volforecast.dm_simulation import (
    forecast_differences,
    overlapping_differences,
    rejection_rate,
    textbook_rejection_rate,
)
from volforecast.losses import qlike, squared_error
from volforecast.types import HORIZONS

SAMPLES = 2000
# With 2000 samples a correct test gives 5% +- 1% in 95 of 100 runs. The upper
# limit leaves room for the small excess that remains at 22 days.
LOWEST, HIGHEST = 0.03, 0.075


@pytest.fixture
def rng():
    return np.random.default_rng(8)


@pytest.mark.parametrize("horizon", HORIZONS)
@pytest.mark.parametrize("n", [500, 1000])
def test_size_when_only_the_overlap_causes_autocorrelation(n, horizon, rng):
    differences = overlapping_differences(n, horizon, SAMPLES, rng)
    assert LOWEST < rejection_rate(differences, horizon) < HIGHEST


@pytest.mark.parametrize("horizon", HORIZONS)
@pytest.mark.parametrize("n", [500, 1000])
def test_size_with_two_equally_good_forecasts(n, horizon, rng):
    differences = forecast_differences(n, horizon, SAMPLES, rng)
    assert LOWEST < rejection_rate(differences, horizon) < HIGHEST


@pytest.mark.parametrize("horizon", HORIZONS)
@pytest.mark.parametrize("persistence", [0.97, 0.99])
def test_size_when_errors_last_for_months(persistence, horizon, rng):
    """As many days as the main results. The autocorrelation of the differences
    is too low to give the problem away."""
    differences = forecast_differences(2600, horizon, 1000, rng, persistence)
    assert LOWEST < rejection_rate(differences, horizon) < HIGHEST
    if horizon == 1:
        lagged = [np.corrcoef(x[1:], x[:-1])[0, 1] for x in differences.T]
        assert np.median(lagged) < 0.2


def test_textbook_version_rejects_too_often_when_errors_persist(rng):
    differences = forecast_differences(1000, 1, SAMPLES, rng)
    assert textbook_rejection_rate(differences, 1) > 0.10


def test_textbook_version_is_the_t_test_at_one_day(rng):
    differences = rng.standard_normal((30, SAMPLES))
    expected = (stats.ttest_1samp(differences, 0).pvalue < 0.05).mean()
    assert textbook_rejection_rate(differences, 1) == expected


@pytest.mark.parametrize(("horizon", "power"), [(1, 0.9), (5, 0.85), (22, 0.55)])
def test_a_clearly_better_model_is_found(horizon, power, rng):
    """The cap on the cosine waves costs a few points: 94% became 89% at 5 days."""
    differences = forecast_differences(1000, horizon, SAMPLES, rng, errors=(0.3, 0.5))
    mean, _ = mean_and_standard_error(differences, horizon)
    assert rejection_rate(differences, horizon) > power
    assert (mean < 0).mean() > 0.95


def test_public_function_agrees_with_the_simulation(rng):
    differences = forecast_differences(300, 5, 50, rng, errors=(0.3, 0.6))
    p_values = [
        diebold_mariano(column, np.zeros(300), horizon=5).p_value
        for column in differences.T
    ]
    rate = rejection_rate(differences, 5)
    assert 0 < rate < 1
    assert np.mean(np.array(p_values) < 0.05) == rate


def test_matches_the_formula_written_out():
    loss_a = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0, 5.0, 3.0, 5.0, 8.0]
    loss_b = [2.0, 7.0, 1.0, 8.0, 2.0, 8.0, 1.0, 8.0, 2.0, 8.0, 4.0, 5.0]
    n = 12
    difference = [a - b for a, b in zip(loss_a, loss_b, strict=True)]
    squares = []
    for wave in (1, 2):
        total = sum(
            x * math.cos(math.pi * wave * (t + 0.5) / n)
            for t, x in enumerate(difference)
        )
        squares.append(2 / n * total**2)
    mean = sum(difference) / n
    standard_error = math.sqrt(sum(squares) / 2 / n)

    result = diebold_mariano(loss_a, loss_b, horizon=1)
    assert result.degrees_of_freedom == 2
    assert result.mean_difference == pytest.approx(mean)
    assert result.standard_error == pytest.approx(standard_error)
    assert result.statistic == pytest.approx(mean / standard_error)
    expected_p = 2 * stats.t.cdf(-abs(mean / standard_error), 2)
    assert result.p_value == pytest.approx(expected_p)


def test_swapping_models_changes_only_the_sign_and_units_do_not_matter(rng):
    loss_a, loss_b = rng.gamma(2, 1, (2, 200))
    forward = diebold_mariano(loss_a, loss_b, 5)
    swapped = diebold_mariano(loss_b, loss_a, 5)
    tiny = diebold_mariano(loss_a * 1e-18, loss_b * 1e-18, 5)
    assert swapped.statistic == -forward.statistic
    assert swapped.p_value == forward.p_value
    assert tiny.statistic == pytest.approx(forward.statistic)


def test_identical_models_are_not_different(rng):
    loss = rng.gamma(2, 1, 200)
    for one, other in ((loss, loss), (loss, loss * (1 + 1e-15)), (0 * loss, 0 * loss)):
        result = diebold_mariano(one, other, 1)
        assert (result.statistic, result.p_value) == (0.0, 1.0)


@pytest.mark.parametrize(("loss", "ratio"), [(qlike, 9.0), (squared_error, 1.0)])
def test_rounding_on_a_day_with_a_loss_near_zero_is_not_a_difference(loss, ratio):
    # On day 7 both losses are zero but for rounding: log(exp(-9)) + 9 and (x - x)^2.
    forecast = np.full(200, np.exp(-9.0))
    realised = np.full(200, 2 * np.exp(-9.0))
    realised[7] = ratio * forecast[7]
    first, second = loss(realised, forecast), loss(realised, forecast * (1 + 1e-15))
    assert first[7] != second[7]
    assert diebold_mariano(first, second, 1).p_value == 1
    # The same when most days are outside the period, so their losses are zero.
    inside = np.arange(200) < 60
    assert diebold_mariano(first * inside, second * inside, 1).p_value == 1


@pytest.mark.parametrize("loss", [qlike, squared_error])
@pytest.mark.parametrize("share", [1.0, 0.2])
def test_forecasts_equal_up_to_rounding_are_not_different(loss, share, rng):
    # Losses set to zero stand for days outside the period under test.
    inside = rng.random(1000) < share
    realised, forecast = np.exp(rng.normal(-9, 2, (2, 1000)))
    same = forecast * (1 + 1e-12 * rng.standard_normal(1000))
    first, second = (loss(realised, f) * inside for f in (forecast, same))
    assert (first != second).any()
    assert diebold_mariano(first, second, 1).p_value == 1


def test_one_huge_shared_loss_does_not_hide_the_other_days(rng):
    loss_a, loss_b = rng.gamma(2, 1, (2, 200))
    loss_a[50] = loss_b[50] = 1e15
    same_day_ignored = loss_a.copy(), loss_b.copy()
    for loss in same_day_ignored:
        loss[50] = 0
    assert diebold_mariano(loss_a, loss_b, 1) == diebold_mariano(*same_day_ignored, 1)


@pytest.mark.parametrize("gap", [0.1, 1e-6])
def test_a_constant_difference_is_refused(gap, rng):
    loss = rng.gamma(2, 1, 200)
    with pytest.raises(ValueError, match="constant"):
        diebold_mariano(loss + gap, loss, 1)


def test_a_series_out_of_date_order_is_refused(rng):
    dates = pd.date_range("2024-01-01", periods=200)
    loss_a, loss_b = (pd.Series(x, index=dates) for x in rng.gamma(2, 1, (2, 200)))
    diebold_mariano(loss_a, loss_b, 1)
    shuffled = rng.permutation(200)
    repeated = np.repeat(np.arange(100), 2)
    for rows in (shuffled, repeated):
        with pytest.raises(ValueError, match="date order"):
            diebold_mariano(loss_a.iloc[rows], loss_b.iloc[rows], 1)


def test_number_of_cosine_terms():
    assert cosine_terms(125, 1) == 10  # 0.4 * 125^(2/3)
    assert cosine_terms(125, 10) == 6  # 125 / 20
    assert cosine_terms(88, 22) == 2  # 88 / 44
    assert cosine_terms(1000, 1) == cosine_terms(5000, 22) == MAX_TERMS
    with pytest.raises(ValueError, match="too few"):
        cosine_terms(87, 22)
    with pytest.raises(ValueError, match="horizon"):
        cosine_terms(1000, 0)


def test_bad_losses_are_refused():
    loss = np.arange(50.0)
    dates = pd.date_range("2024-01-01", periods=50)
    with pytest.raises(ValueError, match="length"):
        diebold_mariano(loss, loss[1:], 1)
    with pytest.raises(ValueError, match="one-dimensional"):
        diebold_mariano(np.ones((50, 2)), np.ones((50, 2)), 1)
    with pytest.raises(ValueError, match="missing"):
        diebold_mariano(loss, np.where(loss == 3, np.nan, loss), 1)
    with pytest.raises(ValueError, match="too few"):
        diebold_mariano([], [], 1)
    with pytest.raises(ValueError, match="index"):
        diebold_mariano(
            pd.Series(loss, index=dates),
            pd.Series(loss, index=dates + pd.Timedelta(days=1)),
            1,
        )
