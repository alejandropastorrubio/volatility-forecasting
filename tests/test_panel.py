import numpy as np
import pandas as pd
import pytest

from volforecast.dm import diebold_mariano
from volforecast.panel import (
    RIVALS,
    against_rivals,
    decide,
    false_discovery,
    headline,
    mean_over_group,
    mean_over_groups,
)
from volforecast.panel_simulation import EQUAL, GROUPS, answers, simulate_losses
from volforecast.verdict import CHALLENGER, holm

DATES = pd.bdate_range("2020-01-01", periods=6)


def losses_of(first, second, dates=DATES):
    return pd.DataFrame({"a": first, "b": second}, index=dates[: len(first)])


def made_up(differences, p_values):
    """A table of tests with made-up numbers, one per rival."""
    return pd.DataFrame(
        {"difference": differences, "p_value": p_values}, index=list(RIVALS)
    )


def test_a_group_is_averaged_on_the_dates_of_every_asset():
    one = losses_of([1.0, 2, 3, 4, 5, 6], [0.0, 0, 0, 0, 0, 0])
    two = losses_of([3.0, 4, 5, 6, 7, 8], [2.0, 2, 2, 2, 2, 2]).drop(DATES[2])
    mean = mean_over_group({"one": one, "two": two})
    assert list(mean.index) == list(DATES.delete(2))
    assert list(mean["a"]) == [2, 3, 5, 6, 7]
    assert (mean["b"] == 1).all()


def test_each_group_counts_the_same_however_many_assets_it_has():
    ones, fours = losses_of([1.0] * 6, [0.0] * 6), losses_of([4.0] * 6, [0.0] * 6)
    many = mean_over_group({str(n): ones for n in range(40)})
    few = mean_over_group({"x": fours, "y": fours})
    assert (mean_over_groups({"many": many, "few": few})["a"] == 2.5).all()


def test_the_order_of_the_models_does_not_matter():
    one = losses_of([1.0] * 6, [9.0] * 6)
    mean = mean_over_group({"one": one, "two": one[["b", "a"]]})
    assert (mean["a"] == 1).all()


def test_tables_that_do_not_fit_are_refused():
    one = losses_of([1.0] * 6, [0.0] * 6)
    with pytest.raises(ValueError, match="same models"):
        mean_over_group({"one": one, "two": one.rename(columns={"b": "c"})})
    with pytest.raises(ValueError, match="no date"):
        mean_over_group({"one": one[:2], "two": one[3:]})
    with pytest.raises(ValueError, match="missing or infinite"):
        mean_over_group({"one": one, "two": one.assign(a=np.nan)})


def test_against_rivals_is_the_test_of_the_mean_series():
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2000-01-03", periods=800)
    models = (CHALLENGER, *RIVALS)
    losses = pd.DataFrame(rng.normal(size=(800, 8)), dates, models)
    found = against_rivals(losses, horizon=5)
    assert list(found.index) == list(RIVALS)
    expected = diebold_mariano(losses[CHALLENGER], losses["garch"], 5)
    assert found.loc["garch", "difference"] == expected.mean_difference
    assert found.loc["garch", "p_value"] == expected.p_value
    # The interval leaves out zero exactly when the test rejects.
    outside = (found["ci_low"] > 0) | (found["ci_high"] < 0)
    assert (outside == (found["p_value"] < 0.05)).all()


def test_a_win_needs_every_rival():
    better = [-0.1] * 7
    cases = {
        "all beaten": made_up(better, [0.001] * 7),
        "one is close": made_up(better, [0.001] * 6 + [0.2]),
        "one is ahead": made_up([*better[:6], 0.001], [0.001] * 6 + [0.9]),
    }
    found = decide(cases)
    assert list(found["answer"]) == ["wins", "cannot tell", "cannot tell"]
    # Half of the two-sided p-value, or one minus it on the wrong side of zero.
    np.testing.assert_allclose(found["win_p_value"], [0.0005, 0.1, 0.55])
    assert found.loc["all beaten", "win_p_value_corrected"] == pytest.approx(0.0015)
    assert found.loc["one is ahead", "best_rival"] == RIVALS[6]


def test_a_loss_is_corrected_for_the_rivals_and_the_cases():
    worse = [-0.1] * 6 + [0.1]
    # 0.004 / 2 x 7 rivals x 3 cases = 0.042, and 0.006 gives 0.063.
    clear, unclear = (
        made_up(worse, [0.5] * 6 + [p_value]) for p_value in (0.004, 0.006)
    )
    level = made_up([-0.1] * 7, [0.5] * 7)
    found = decide({1: clear, 5: level, 22: level})
    assert list(found["answer"]) == ["loses", "cannot tell", "cannot tell"]
    assert found.loc[1, "lose_p_value"] == pytest.approx(0.014)
    assert found.loc[1, "lose_p_value_corrected"] == pytest.approx(0.042)
    assert decide({1: unclear, 5: level, 22: level})["answer"].eq("cannot tell").all()


def test_beating_most_rivals_neither_hides_a_loss_nor_makes_one_easier():
    beaten = made_up([-0.5] * 6 + [0.1], [1e-9] * 6 + [1e-6])
    level = made_up([-0.5] * 6 + [0.1], [0.9] * 6 + [1e-6])
    found = decide({1: beaten, 5: level})
    assert (found["answer"] == "loses").all()
    np.testing.assert_allclose(found["lose_p_value"], 7 * 1e-6 / 2)


@pytest.mark.parametrize("column", ["difference", "p_value"])
def test_a_missing_number_is_refused(column):
    table = made_up([-0.1] * 7, [0.001] * 7)
    table.loc["garch", column] = np.nan
    with pytest.raises(ValueError, match="missing in 5"):
        decide({1: made_up([-0.1] * 7, [0.001] * 7), 5: table})


def test_a_rival_that_is_clearly_worse_is_not_a_loss():
    found = decide({1: made_up([-0.5] * 6 + [0.001], [1e-9] * 6 + [0.9])})
    assert found.loc[1, "answer"] == "cannot tell"


@pytest.mark.parametrize(
    ("deciding", "group", "expected"),
    [
        ("w??", "???", "The transformer is better than the classic models."),
        ("w??", "?l?", "is better than the classic models, but it loses in gold."),
        ("w?l", "l??", "is better at some horizons and worse at others."),
        ("??l", "w??", "is worse than the best classic model, but it wins in gold."),
        ("??l", "l??", "The transformer is worse than the best classic model."),
        ("???", "???", "cannot be told apart from the best classic model."),
        ("???", "w?l", "but it wins in gold and it loses in gold."),
    ],
)
def test_the_headline_follows_the_deciding_row_and_names_exceptions(
    deciding, group, expected
):
    words = {"w": "wins", "l": "loses", "?": "cannot tell"}
    given = headline([words[d] for d in deciding], {"gold": [words[g] for g in group]})
    assert given.endswith(expected)


def test_false_discovery_matches_values_worked_out_by_hand():
    # Sorted: 0.01 x 4 / 1, 0.02 x 4 / 2, 0.03 x 4 / 3, 0.5 x 4 / 4.
    found = false_discovery([0.5, 0.01, 0.03, 0.02])
    np.testing.assert_allclose(found, [0.5, 0.04, 0.04, 0.04])
    # Holm is stricter, which is why it decides and this only counts.
    assert (holm([0.5, 0.01, 0.03, 0.02]) >= found).all()


def test_one_common_error_is_not_counted_fifty_times():
    """A model that is wrong on one day is wrong on it for every asset."""
    rng = np.random.default_rng(3)
    losses = simulate_losses(EQUAL, 0.97, rng)
    for assets in losses[1].values():
        shared = next(iter(assets.values()))
        for asset in assets:
            assets[asset] = shared
    one, few = (
        mean_over_group(dict(list(losses[1]["stocks"].items())[:size]))
        for size in (1, 40)
    )
    pd.testing.assert_frame_equal(against_rivals(one, 1), against_rivals(few, 1))


def test_the_simulation_has_equal_models_and_finds_a_bad_one():
    rng = np.random.default_rng(0)
    losses = simulate_losses(EQUAL, 0.5, rng)
    assert {name: len(assets) for name, assets in losses[5].items()} == GROUPS
    of_models = pd.concat(losses[5]["stocks"].values()).mean()
    assert np.ptp(of_models.to_numpy()) < 0.02
    bad = simulate_losses(EQUAL | {CHALLENGER: 0.9}, 0.5, rng)
    assert (answers(bad)["answer"] == "loses").all()
    good = simulate_losses(dict.fromkeys(EQUAL, 0.9) | {CHALLENGER: 0.1}, 0.5, rng)
    assert (answers(good)["answer"] == "wins").all()
