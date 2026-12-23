import numpy as np
import pandas as pd
import pytest

from volforecast.targets import forward_mean_variance


@pytest.fixture
def variance() -> pd.Series:
    dates = pd.date_range("2024-01-01", periods=6, freq="B")
    return pd.Series([1.0, 2.0, 4.0, 8.0, 16.0, 32.0], index=dates)


def test_target_is_the_mean_of_the_next_days(variance):
    target = forward_mean_variance(variance, horizon=2)
    # Day 0 looks at days 1 and 2, day 1 at days 2 and 3, and so on.
    expected = [3.0, 6.0, 12.0, 24.0, np.nan, np.nan]
    np.testing.assert_allclose(target, expected)
    assert target.index.equals(variance.index)


@pytest.mark.parametrize("horizon", [1, 2, 5])
def test_target_excludes_today_and_stops_at_the_horizon(variance, horizon):
    day = 0
    before = forward_mean_variance(variance, horizon).iloc[day]
    for position in range(len(variance)):
        changed = variance.copy()
        changed.iloc[position] += 100
        after = forward_mean_variance(changed, horizon).iloc[day]
        inside_window = day < position <= day + horizon
        assert (after != before) == inside_window


def test_horizon_longer_than_the_data_gives_no_target(variance):
    assert forward_mean_variance(variance, horizon=6).isna().all()


def test_horizon_must_be_positive(variance):
    with pytest.raises(ValueError, match="horizon"):
        forward_mean_variance(variance, horizon=0)
