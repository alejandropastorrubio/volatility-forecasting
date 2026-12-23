import numpy as np
import pandas as pd
import pytest

from volforecast.mcs import (
    MIN_BLOCKS,
    _block_bootstrap_means,
    default_block_length,
    model_confidence_set,
)
from volforecast.mcs_simulation import simulate_losses, survival


@pytest.fixture
def losses() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    return simulate_losses((0.0, 0.05, 0.1, 0.4), n_dates=300, horizon=5, rng=rng)


# How often the set keeps what it should. Rates come from 500 repeats, so their
# standard error is about 0.013 at a true rate of 0.90.


def test_all_the_best_models_survive_about_as_often_as_stated():
    kept, others_kept = survival((0.0, 0.0, 0.0, 0.5, 0.5), n_dates=500, horizon=1)
    assert 0.85 <= kept <= 0.94
    assert others_kept <= 0.01


def test_survival_follows_the_level():
    kept, _ = survival((0.0, 0.0, 0.0), n_dates=500, horizon=1, alpha=0.5)
    assert 0.42 <= kept <= 0.57


def test_a_clear_best_model_survives_and_the_others_do_not():
    kept, others_kept = survival((0.0, 0.5, 0.5, 1.0), n_dates=500, horizon=1)
    assert kept >= 0.99
    assert others_kept <= 0.01


def test_overlapping_losses_need_blocks():
    settings = {"n_dates": 300, "horizon": 5, "n_repeats": 300, "n_boot": 200}
    in_blocks, _ = survival((0.0, 0.0, 0.0), **settings)
    day_by_day, _ = survival((0.0, 0.0, 0.0), block_length=1, **settings)
    assert in_blocks >= 0.78
    assert day_by_day <= 0.55


# The calculation itself.


def test_block_means_match_resamples_built_row_by_row():
    values = np.random.default_rng(1).normal(size=(23, 3))
    block_length, n_boot = 5, 40
    fast = _block_bootstrap_means(
        values, block_length, n_boot, np.random.default_rng(2)
    )
    starts = np.random.default_rng(2).integers(23, size=(n_boot, 5))
    for row, block_starts in zip(fast, starts, strict=True):
        days = [(s + k) % 23 for s in block_starts for k in range(block_length)][:23]
        np.testing.assert_allclose(row, values[days].mean(axis=0), atol=1e-14)


def test_two_models_reduce_to_a_test_of_their_mean_difference():
    rng = np.random.default_rng(3)
    losses = simulate_losses((0.0, 0.15), n_dates=200, horizon=1, rng=rng)
    p_values = model_confidence_set(losses, 1, block_length=4, n_boot=2000, seed=5)

    difference = (losses["m1"] - losses["m0"]).to_numpy()
    starts = np.random.default_rng(5).integers(200, size=(2000, 50))
    days = (starts[:, :, None] + np.arange(4)) % 200
    resampled = difference[days].mean(axis=(1, 2)) - difference.mean()
    expected = (np.abs(resampled) >= abs(difference.mean())).mean()
    assert 0 < expected < 1
    assert p_values["m1"] == pytest.approx(expected, abs=1e-12)
    assert p_values["m0"] == 1.0


def test_p_values_never_fall_in_the_order_of_removal(losses):
    p_values = model_confidence_set(losses, 5)
    assert list(p_values.index) == list(losses.columns)
    assert p_values.max() == 1.0
    # The four models are about equally noisy, so the worst mean leaves first.
    worst_first = losses.mean().sort_values(ascending=False).index
    assert p_values[worst_first].is_monotonic_increasing


def test_a_difference_shared_by_all_models_or_a_change_of_unit_does_nothing(losses):
    p_values = model_confidence_set(losses, 5)
    common = np.random.default_rng(8).normal(size=(len(losses), 1))
    np.testing.assert_allclose(model_confidence_set(losses + common, 5), p_values)
    np.testing.assert_allclose(model_confidence_set(losses * 1e-8, 5), p_values)


def test_the_order_of_the_columns_does_not_matter(losses):
    p_values = model_confidence_set(losses, 5)
    reordered = model_confidence_set(losses[["m2", "m0", "m3", "m1"]], 5)
    pd.testing.assert_series_equal(reordered[p_values.index], p_values)


def test_the_seed_fixes_the_result(losses):
    first = model_confidence_set(losses, 5, n_boot=500, seed=1)
    pd.testing.assert_series_equal(
        first, model_confidence_set(losses, 5, n_boot=500, seed=1)
    )
    assert not first.equals(model_confidence_set(losses, 5, n_boot=500, seed=2))


def test_identical_models_stay_or_leave_together(losses):
    ranked = losses.mean().sort_values().index
    best, worst = losses[ranked[0]], losses[ranked[-1]]
    p_values = model_confidence_set(losses.assign(best=best, worst=worst), 5)
    assert p_values[ranked[0]] == p_values["best"] == 1.0
    assert p_values[ranked[-1]] == p_values["worst"] < 0.1
    same = pd.DataFrame({name: losses["m0"] for name in "abc"})
    assert (model_confidence_set(same, 5) == 1.0).all()


def test_a_constant_gap_is_a_certain_difference(losses):
    pair = pd.DataFrame({"a": losses["m0"], "b": losses["m0"] + 0.001})
    assert model_confidence_set(pair, 5).to_dict() == {"a": 1.0, "b": 0.0}


def test_one_model_is_its_own_set(losses):
    assert model_confidence_set(losses[["m0"]], 5).to_dict() == {"m0": 1.0}


# What it refuses.


@pytest.mark.parametrize(
    ("n_dates", "horizon", "expected"),
    [(2500, 1, 50), (2500, 5, 50), (2500, 22, 66), (300, 1, 18), (300, 22, 66)],
)
def test_default_block_length(n_dates, horizon, expected):
    assert default_block_length(n_dates, horizon) == expected


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda x: x.assign(m1=np.nan), "missing"),
        (lambda x: x.assign(m1=np.inf), "infinite"),
        (lambda x: x.set_axis(["a", "a", "b", "c"], axis=1), "same name"),
        (lambda x: x.iloc[::-1], "ascending"),
        (lambda x: x.reset_index(drop=True), "DatetimeIndex"),
        (lambda x: x[[]], "no models"),
        (lambda x: x.iloc[: MIN_BLOCKS * 18 - 1], "too few"),
    ],
)
def test_bad_losses_are_refused(losses, change, message):
    with pytest.raises(ValueError, match=message):
        model_confidence_set(change(losses), 5, block_length=18)


@pytest.mark.parametrize("name", ["horizon", "block_length", "n_boot"])
def test_settings_must_be_positive(losses, name):
    settings = {"horizon": 5, "block_length": 10, "n_boot": 100, name: 0}
    with pytest.raises(ValueError, match=name):
        model_confidence_set(losses, **settings)
