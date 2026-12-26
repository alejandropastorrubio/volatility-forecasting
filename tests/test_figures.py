import pandas as pd
import pytest

from volforecast.figures import draw_rivals, main
from volforecast.types import HORIZONS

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


def test_command_writes_a_file(pairs, tmp_path):
    pairs.to_csv(tmp_path / "pairs.csv", index=False)
    main([str(tmp_path / "pairs.csv"), "--out", str(tmp_path / "new" / "a.png")])
    assert (tmp_path / "new" / "a.png").stat().st_size > 10_000
