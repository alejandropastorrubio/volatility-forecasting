import numpy as np
import pandas as pd
import pytest
from scipy import stats

pytest.importorskip("torch", reason="needs uv run --group neural")

from volforecast import many_hindsight  # noqa: E402
from volforecast.many_assets import (  # noqa: E402
    EVERYTHING,
    MODELS,
    challenge,
    scopes_of,
    simulated_groups,
)
from volforecast.many_hindsight import (  # noqa: E402
    RIVAL,
    by_year,
    gaps,
    in_crash,
    levels,
    losses_on,
    other_limits,
    outside_the_past,
    share_of_assets,
    smallest_clear_gap,
    to_markdown,
)
from volforecast.panel import RIVALS  # noqa: E402
from volforecast.targets import forward_mean_variance  # noqa: E402
from volforecast.types import HORIZONS  # noqa: E402
from volforecast.verdict import CHALLENGER  # noqa: E402


@pytest.fixture(scope="module")
def groups():
    return simulated_groups(n_days=900)


@pytest.fixture(scope="module")
def crash(groups):
    """Forty days of the simulated calendar stand in for the crash."""
    dates = next(iter(groups["stocks"].values())).index[400:440]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(many_hindsight, "CRASH", (dates[0], dates[-1]))
        yield dates


@pytest.fixture(scope="module")
def tables(groups, crash):
    """Every model is right up to noise. In the crash the transformer says half."""
    rng = np.random.default_rng(0)
    found = {}
    for histories in groups.values():
        for asset, history in histories.items():
            found[asset] = {}
            for horizon in HORIZONS:
                target = forward_mean_variance(history["variance"], horizon)
                target = target.iloc[260:-22]
                noise = rng.normal(scale=0.05, size=(len(target), len(MODELS)))
                table = target.to_numpy()[:, None] * np.exp(noise)
                table = pd.DataFrame(table, target.index, MODELS)
                table.loc[crash, CHALLENGER] *= 0.5
                table["realised"] = target
                table.columns = pd.MultiIndex.from_product(
                    [table.columns, [0]], names=["model", "seed"]
                )
                found[asset][horizon] = table
    return found


def test_the_parts_add_up_and_the_crash_holds_the_gap(groups, tables, crash):
    for _, row in gaps(groups, tables).iterrows():
        assert row["days_crash"] == len(crash)
        assert row["days_crash"] + row["days_outside"] == row["days_all"]
        total = sum(row[part] * row[f"days_{part}"] for part in ("crash", "outside"))
        assert total == pytest.approx(row["all"] * row["days_all"])
        # Half of the right forecast costs log(1/2) + 2 - 1 in QLIKE.
        assert row["crash"] == pytest.approx(1 - np.log(2), abs=0.03)
        assert row["share"] == pytest.approx(1, abs=0.05)
        assert row["ci_low"] < 0 < row["ci_high"]
        assert row["answer"] == "cannot tell"


def test_levels_say_how_far_off_the_forecasts_were(groups, tables):
    found = levels(groups, tables)
    np.testing.assert_allclose(found.loc[CHALLENGER], 0.5, atol=0.02)
    np.testing.assert_allclose(found.loc[RIVAL], 1, atol=0.02)


def test_the_years_add_up_to_the_whole(groups, tables):
    years, whole = by_year(groups, tables), gaps(groups, tables)
    for horizon in HORIZONS:
        mean = np.average(years[horizon], weights=years["days"])
        assert mean == pytest.approx(whole.loc[horizon, "all"])


def test_other_limits_leave_out_the_days_they_name(groups, tables, crash, monkeypatch):
    same, part = (crash[0], crash[-1]), (crash[0], crash[9])
    monkeypatch.setattr(many_hindsight, "OTHER_CRASHES", (same, part))
    found = other_limits(groups, tables).sort_index()
    expected = gaps(groups, tables)["lose_p_value_corrected"]
    np.testing.assert_allclose(found.loc[same, "lose_p_value_corrected"], expected)
    # With thirty days of the crash left in, no rival is beaten.
    monkeypatch.setattr(many_hindsight, "CRASH", part)
    fewer = gaps(groups, tables)
    assert (fewer["outside"] > 0.01).all()
    np.testing.assert_allclose(
        found.loc[part, "lose_p_value_corrected"], fewer["lose_p_value_corrected"]
    )


def test_the_shares_of_the_assets_add_up(groups, tables):
    found = share_of_assets(groups, tables)
    asset = next(iter(groups["futures"]))
    fewer = {
        name: {a: history for a, history in histories.items() if a != asset}
        for name, histories in groups.items()
    }
    rest = {a: table for a, table in tables.items() if a != asset}
    for horizon in HORIZONS:
        assert found["share", horizon].sum() == pytest.approx(1)
        # The gap without one asset, worked out from the tables without it.
        expected = gaps(fewer, rest).loc[horizon, "all"]
        assert found.loc[asset, ("without", horizon)] == pytest.approx(expected)


def test_the_smallest_clear_gap_is_where_the_answer_turns(groups, tables):
    limits = smallest_clear_gap(groups, tables)
    for horizon in HORIZONS:
        daily = scopes_of(groups, losses_on(tables, horizon, None))[EVERYTHING]
        row = challenge(daily, horizon, RIVALS).loc[RIVAL]
        error = (row["ci_high"] - row["difference"]) / stats.t.isf(0.025, 12)
        # One-sided tests, corrected for 7 rivals and 3 horizons or only for these.
        for side, cases in (("loss", 21), ("win", 3)):
            for factor, clear in ((1.01, True), (0.99, False)):
                statistic = factor * limits.loc[horizon, side] / error
                assert (cases * stats.t.sf(statistic, 12) < 0.05) == clear


def test_the_crash_is_compared_with_the_days_before_it(groups, crash):
    def times(factor):
        return {
            name: {
                asset: history.assign(
                    variance=1e-4 * np.where(in_crash(history.index), factor, 1.0)
                )
                for asset, history in histories.items()
            }
            for name, histories in groups.items()
        }

    found = outside_the_past(times(3.0))
    np.testing.assert_allclose(found["median"], 3)
    assert (found["above"] == found["of"]).all()
    assert (outside_the_past(times(0.5))["above"] == 0).all()


def test_the_days_of_the_crash_include_both_ends(crash):
    dates = pd.date_range(crash[0] - pd.Timedelta(days=2), crash[-1] + pd.Timedelta(2))
    marked = in_crash(dates)
    assert marked[marked].index[0] == crash[0]
    assert marked[marked].index[-1] == crash[-1]


def test_the_page_says_that_it_decides_nothing(groups, tables):
    text = to_markdown(groups, tables, "simulated", "expanding")
    assert "asked after seeing" in text and "decides nothing" in text
    assert "Simulated prices" in text and "nan" not in text
    for model in MODELS:
        assert f"| `{model}` |" in text
