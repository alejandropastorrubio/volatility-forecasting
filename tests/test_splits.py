import pytest

from volforecast.splits import (
    EXPANDING,
    EXPANDING_2000,
    ROLLING,
    ROLLING_2000,
    WalkForward,
)
from volforecast.types import HORIZONS


def test_folds_match_a_hand_worked_example():
    """Ten days, 0 to 9. Day 3 is the first with four days of history.

    A two-day target made on day 7 ends on day 9, the last day there is.
    """
    splits = WalkForward("rolling", train_days=4, refit_every=2)
    folds = splits.folds(10, longest_horizon=2)
    assert folds == [range(3, 5), range(5, 7), range(7, 8)]


def test_rolling_keeps_the_length_and_expanding_keeps_the_start():
    rolling = WalkForward("rolling", train_days=4, refit_every=2)
    expanding = WalkForward("expanding", train_days=4, refit_every=2)
    assert [rolling.first_day(day) for day in (3, 4, 7)] == [0, 1, 4]
    assert [expanding.first_day(day) for day in (3, 4, 7)] == [0, 0, 0]


@pytest.mark.parametrize("refit_every", [1, 7, 66, 10_000])
def test_every_day_is_forecast_once_in_order(refit_every):
    folds = WalkForward("expanding", 100, refit_every).folds(500)
    days = [day for fold in folds for day in fold]
    assert days == list(range(99, 500 - max(HORIZONS)))
    assert all(len(fold) == refit_every for fold in folds[:-1])


def test_the_agreed_splits_forecast_on_the_same_days():
    assert EXPANDING.folds(3000) == ROLLING.folds(3000)


def test_the_check_with_2000_days_covers_the_last_days_of_the_main_splits():
    assert EXPANDING_2000.folds(3643) == ROLLING_2000.folds(3643)
    main = [day for fold in ROLLING.folds(3643) for day in fold]
    check = [day for fold in ROLLING_2000.folds(3643) for day in fold]
    assert (main[0], check[0]) == (999, 1999)
    assert check == main[1000:]
    assert ROLLING_2000.first_day(1999) == EXPANDING_2000.first_day(1999) == 0
    assert ROLLING_2000.first_day(3000) == 1001


def test_the_shortest_possible_history_gives_one_forecast():
    splits = WalkForward("rolling", train_days=4, refit_every=2)
    assert splits.folds(6, longest_horizon=2) == [range(3, 4)]
    with pytest.raises(ValueError, match="at least 6"):
        splits.folds(5, longest_horizon=2)


@pytest.mark.parametrize(
    "arguments", [("sliding", 4, 2), ("rolling", 0, 2), ("rolling", 4, 0)]
)
def test_invalid_splits_are_refused(arguments):
    with pytest.raises(ValueError):
        WalkForward(*arguments)
