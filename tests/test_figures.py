from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex

from volforecast.evaluate import simulated_histories
from volforecast.figures import (
    ANSWERS,
    FORECAST,
    FORMULA,
    MARGIN,
    NETWORK,
    NEUTRAL,
    RUNS,
    WIDTH,
    draw_answer,
    draw_each_asset,
    draw_forecast,
    draw_many_assets,
    draw_race,
    draw_rivals,
    forecast_band,
    main,
)
from volforecast.models.har import HAR
from volforecast.splits import EXPANDING, ROLLING
from volforecast.types import HORIZONS
from volforecast.verdict import CLASSIC, judge

PUBLISHED = Path(__file__).parents[1] / "results" / "bitcoin"

RIVALS = ("ewma", "har", "har-qlike", "garch", "garch-scaled", "linear", "lstm")


@pytest.fixture
def pairs() -> pd.DataFrame:
    """Rival number k is worse than the transformer by k + horizon / 100.

    The pairs are in alphabetical order, as the evaluation writes them, so
    "transformer" comes second except in decoy rows about other models.
    """
    rows = []
    for horizon in HORIZONS:
        for number, rival in enumerate(RIVALS):
            difference = number + horizon / 100
            for period, sign in (("all", 1), ("calm", -1)):
                rows.append(
                    {
                        "data": "simulated",
                        "window": "expanding",
                        "asset": "A",
                        "horizon": horizon,
                        "period": period,
                        "loss": "qlike",
                        "model_a": rival,
                        "model_b": "transformer",
                        "difference": sign * difference,
                        "ci_low": sign * difference - 0.5,
                        "ci_high": sign * difference + 0.25,
                    }
                )
        rows.append(rows[-2] | {"model_b": "zero", "difference": -9.0})
    return pd.DataFrame(rows)


def drawn(figure) -> dict[int, dict[str, tuple[float, float, float]]]:
    """Low end, centre and high end of every line, by horizon and model."""
    axes = figure.axes
    names = [label.get_text() for label in axes[0].get_yticklabels()]
    found = {}
    for axis, horizon in zip(axes, HORIZONS, strict=True):
        found[horizon] = {}
        for container in axis.containers:
            points, _, (intervals,) = container.lines
            for x, y, ends in zip(
                *points.get_data(), intervals.get_segments(), strict=True
            ):
                found[horizon][names[int(y)]] = (ends[0][0], x, ends[1][0])
    return found


def test_every_model_is_drawn_at_its_own_number(pairs):
    found = drawn(draw_rivals(pairs, "A"))
    for horizon in HORIZONS:
        assert set(found[horizon]) == set(RIVALS)
        for number, rival in enumerate(RIVALS):
            centre = number + horizon / 100
            expected = (centre - 0.5, centre, centre + 0.25)
            assert found[horizon][rival] == pytest.approx(expected)


def test_the_order_of_a_pair_changes_nothing(pairs):
    swapped = pairs.assign(
        model_a=pairs["model_b"],
        model_b=pairs["model_a"],
        difference=-pairs["difference"],
        ci_low=-pairs["ci_high"],
        ci_high=-pairs["ci_low"],
    )
    before, after = (drawn(draw_rivals(table, "A")) for table in (pairs, swapped))
    for horizon in HORIZONS:
        for rival in RIVALS:
            assert after[horizon][rival] == pytest.approx(before[horizon][rival])


def test_the_title_says_which_data_it_shows(pairs):
    title = draw_rivals(pairs, "A").get_suptitle()
    assert "A, simulated data" in title


def test_a_model_without_results_is_refused(pairs):
    with pytest.raises(KeyError):
        draw_rivals(pairs[pairs["model_a"] != "garch"], "A")


def run(p_value: float, difference: float, data: str = "simulated") -> pd.DataFrame:
    """A run where every formula differs from the transformer by the same amount."""
    rows = [
        {
            "data": data,
            "window": "expanding",
            "asset": "A",
            "first_day": "2003-01-01",
            "last_day": "2009-12-31",
            "horizon": horizon,
            "period": "all",
            "loss": "qlike",
            "model_a": rival,
            "model_b": "transformer",
            "difference": difference,
            "dm_p_value": p_value,
        }
        for horizon in HORIZONS
        for rival in CLASSIC
    ]
    return pd.DataFrame(rows)


def texts(figure) -> list[str]:
    return [t.get_text() for t in [*figure.texts, *figure.axes[0].texts]]


def cells(figure) -> dict[str, str]:
    """The words of each cell, by run and horizon."""
    return {t.get_gid(): t.get_text() for t in figure.axes[0].texts if t.get_gid()}


def test_the_answer_shows_the_verdict_on_the_published_tables():
    runs = {name: pd.read_csv(PUBLISHED / name / "pairs.csv") for name in RUNS}
    figure = draw_answer(runs)
    expected = {
        f"{name} {row.horizon}": ANSWERS[row.answer][0]
        for name, pairs in runs.items()
        for row in judge(pairs).itertuples()
    }
    assert len(expected) == 12
    assert cells(figure) == expected


def test_the_answer_counts_its_cells_and_names_its_data():
    win, loss, tie = run(0.001, 1.0), run(0.001, -1.0), run(0.9, 1.0)
    figure = draw_answer(dict(zip(RUNS, (win, loss, tie, win), strict=True)))
    title, subtitle, *_ = found = texts(figure)
    assert title == "The AI model wins 6 of 12 comparisons"
    assert "Simulated data, 2003 to 2009" in subtitle
    for words in ("AI model wins: 6", "Too close to call: 3", "Formula wins: 3"):
        assert words in found
    shown = cells(figure)
    for name, words in zip(
        RUNS,
        ("AI model wins", "Formula wins", "Too close to call", "AI model wins"),
        strict=True,
    ):
        assert {shown[f"{name} {horizon}"] for horizon in HORIZONS} == {words}


def test_the_answer_refuses_a_mix_of_data_or_of_assets():
    real, simulated = run(0.9, 1.0, "bitcoin"), run(0.9, 1.0)
    with pytest.raises(ValueError):
        draw_answer(dict.fromkeys(RUNS, real) | {"rolling": simulated})
    two_assets = pd.concat([real, real.assign(asset="B")])
    with pytest.raises(ValueError):
        draw_answer(dict.fromkeys(RUNS, two_assets))


def test_the_many_assets_show_their_table_and_the_first_row_decides():
    given = {
        "all groups": ["cannot tell", "wins", "loses"],
        "stocks": ["wins"] * 3,
        "futures": ["cannot tell"] * 3,
        "forex": ["loses", "cannot tell", "cannot tell"],
        "without AAPL": ["wins"] * 3,
    }
    rows = [
        {"data": "simulated", "scope": scope, "horizon": horizon, "answer": answer}
        for scope, answers in given.items()
        for horizon, answer in zip(HORIZONS, answers, strict=True)
    ]
    figure = draw_many_assets(pd.DataFrame(rows))
    expected = {
        f"{scope} {horizon}": ANSWERS[answer][0]
        for scope, answers in list(given.items())[:4]
        for horizon, answer in zip(HORIZONS, answers, strict=True)
    }
    assert cells(figure) == expected
    words = texts(figure)
    assert "The AI model wins at 1 of 3 horizons" in words
    assert any("Simulated data" in text for text in words)


def test_each_asset_is_a_dot_at_its_own_gap():
    gaps = {1: [0.01, 0.011, -0.02], 5: [0.03, 0.04, 0.05], 22: [-0.01, 0.0201, 0.02]}
    assets = pd.DataFrame(
        [
            {"rival": rival, "horizon": horizon, "difference": sign * gap}
            for horizon, of_assets in gaps.items()
            for gap in of_assets
            for rival, sign in (("har-log", 1), ("har", -5))
        ]
    )
    one = {"data": "simulated", "loss": "qlike", "period": "all", "rival": "har-log"}
    tests = pd.DataFrame(
        [
            one | {"scope": scope, "horizon": horizon, "difference": centre}
            for horizon in HORIZONS
            for scope, centre in (("all groups", horizon / 100), ("stocks", 9))
        ]
    )
    tests = tests.assign(ci_low=tests.difference - 0.1, ci_high=tests.difference + 0.2)
    figure = draw_each_asset(assets, tests, "har-log", "HAR on logarithms")
    axes = figure.axes[0]
    for row, horizon in enumerate(HORIZONS):
        dots = axes.collections[row]
        x, y = dots.get_offsets().T
        assert list(x) == sorted(gaps[horizon])
        colors = [to_hex(color) for color in dots.get_facecolors()]
        assert colors == [NETWORK if gap < 0 else FORMULA for gap in x]
        # No dot hides another, and none leaves the picture.
        assert len(set(zip(x, y, strict=True))) == len(x)
        assert (y > axes.get_ylim()[1]).all() and (y <= row).all()
        interval, mark = axes.lines[2 * row : 2 * row + 2]
        centre = horizon / 100
        assert list(interval.get_xdata()) == [centre - 0.1, centre + 0.2]
        assert list(mark.get_xdata()) == [centre]
    words = texts(figure)
    assert "The AI model had larger errors on 2 of 3 assets" in words
    assert any("Simulated data" in text for text in words)


def test_the_published_dots_stay_inside_the_picture():
    folder = PUBLISHED.parent / "volare" / "expanding"
    assets, tests = (
        pd.read_csv(folder / f"{name}.csv") for name in ("assets", "tests")
    )
    axes = draw_each_asset(assets, tests, "har-log", "HAR on logarithms").axes[0]
    for dots in axes.collections[: len(HORIZONS)]:
        x, y = dots.get_offsets().T
        assert len(x) == 50
        assert (y > axes.get_ylim()[1] + 0.05).all() and (x < axes.get_xlim()[1]).all()


def test_the_band_matches_a_worked_example():
    # A daily variance of 0.0001 is a deviation of 1% a day, so 2% after one day,
    # and 4% after four, because the deviation grows with the square root of time.
    low, high = forecast_band(100, pd.Series({1: 1e-4, 5: 1e-4, 22: 1e-4}))
    assert len(low) == len(high) == 23
    assert (low[0], high[0]) == (100, 100)
    assert np.log(high[[1, 4]] / 100) == pytest.approx([0.02, 0.04])
    assert np.log(low[[1, 4]] / 100) == pytest.approx([-0.02, -0.04])


def test_the_band_uses_each_horizon():
    _, high = forecast_band(1, pd.Series({1: 1e-4, 5: 3e-4, 22: 2e-4}))
    moves = np.log(high[[1, 5, 22]]) / 2
    assert moves**2 == pytest.approx([1e-4, 5 * 3e-4, 22 * 2e-4])


def test_the_price_ends_inside_the_band_about_95_times_in_100():
    inside = []
    for history in simulated_histories(15, 1400, 0).values():
        model = HAR()
        model.fit(history.iloc[:1000])
        for day in range(1000, 1378, 27):
            today = history.iloc[: day + 1]
            forecasts = pd.Series({h: model.predict(today, h) for h in HORIZONS})
            low, high = forecast_band(today["close"].iloc[-1], forecasts)
            inside.append(low[-1] < history["close"].iloc[day + 22] < high[-1])
    assert np.mean(inside) == pytest.approx(0.95, abs=0.04)


def test_the_forecast_says_that_its_price_is_simulated():
    figure = draw_forecast()
    assert "Simulated price" in texts(figure)[1]
    (axes,) = figure.axes
    calm, turbulent = (
        np.ptp(c.get_paths()[0].vertices[:, 1]) for c in axes.collections
    )
    assert turbulent > 2 * calm


def blocks(figure, color: str) -> list[tuple[float, float]]:
    """Left and right end of the blocks of one color, without the key."""
    found = []
    for patch in figure.axes[0].patches:
        box = patch.get_path().get_extents()
        if to_hex(patch.get_facecolor()) == color and box.y0 > 0.5:
            found.append((box.x0, box.x1))
    return found


@pytest.mark.parametrize("split", [EXPANDING, ROLLING])
def test_the_race_shows_the_splits_to_scale(split):
    figure = draw_race(split)
    learn, forecast = blocks(figure, NEUTRAL), blocks(figure, FORECAST)
    assert len(learn) == len(forecast) == 4
    left = 0.95
    day = (WIDTH - left) / (split.train_days + 4 * split.refit_every)
    for number in range(4):
        fitted = split.train_days + number * split.refit_every
        first = 0 if split is EXPANDING else fitted - split.train_days
        ends = (fitted, fitted + split.refit_every)
        assert learn[number] == pytest.approx(
            (left + first * day, left + fitted * day), abs=0.05
        )
        assert forecast[number] == pytest.approx(
            [left + e * day for e in ends], abs=0.05
        )
        assert learn[number][1] < forecast[number][0]
        assert f"learns from {fitted - first:,} days" in texts(figure)


def test_no_text_leaves_the_picture_or_its_cell():
    published = {name: pd.read_csv(PUBLISHED / name / "pairs.csv") for name in RUNS}
    for figure in (draw_answer(published), draw_forecast(), draw_race()):
        figure.draw_without_rendering()
        edge = MARGIN * figure.dpi / 2
        width, height = figure.canvas.get_width_height()
        for text in [*figure.texts, *figure.axes[0].texts]:
            box = text.get_window_extent()
            assert box.x0 > edge and box.x1 < width - edge, text
            assert box.y0 > 0 and box.y1 < height, text
            if text.get_gid():
                assert box.width < 1.5 * figure.dpi, text


def test_command_writes_every_picture(tmp_path):
    main(["--results", str(PUBLISHED), "--out", str(tmp_path / "new")])
    written = {path.name for path in (tmp_path / "new").iterdir()}
    committed = {path.name for path in (PUBLISHED.parents[1] / "docs/images").iterdir()}
    assert len(written) == 6 and written <= committed
    assert all(path.stat().st_size > 10_000 for path in (tmp_path / "new").iterdir())
