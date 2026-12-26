import numpy as np
import pandas as pd
import pytest

from volforecast.types import HORIZONS
from volforecast.verdict import (
    ABLATIONS,
    CLASSIC,
    against,
    holm,
    judge,
    judge_inputs,
    main,
)


def pairs_of(
    tests: dict[int, dict[str, tuple[float, float]]], model: str = "transformer"
) -> pd.DataFrame:
    """Pairs as the evaluation writes them, names in alphabetical order.

    ``tests`` gives, for each horizon and rival, the QLIKE of ``model`` minus
    that of the rival and the p-value. Horizons that are not given get a tie. The
    rows for other periods and for MSE say the opposite, so using them by mistake
    changes the answer.
    """
    tie = dict.fromkeys(next(iter(tests.values())), (-0.1, 1.0))
    tests = dict.fromkeys(HORIZONS, tie) | tests
    rows = []
    for horizon, rivals in tests.items():
        for rival, (difference, p_value) in rivals.items():
            first, second = sorted((model, rival))
            sign = 1 if first == model else -1
            for period, loss in (("all", "qlike"), ("calm", "qlike"), ("all", "mse")):
                right = (period, loss) == ("all", "qlike")
                rows.append(
                    {
                        "data": "simulated",
                        "window": "expanding",
                        "asset": "A",
                        "horizon": horizon,
                        "period": period,
                        "loss": loss,
                        "model_a": first,
                        "model_b": second,
                        "difference": sign * difference * (1 if right else -1),
                        "dm_p_value": p_value,
                    }
                )
    return pd.DataFrame(rows)


def same_for_all(difference: float, p_value: float) -> dict[str, tuple[float, float]]:
    return dict.fromkeys(CLASSIC, (difference, p_value))


def test_holm_matches_an_example_worked_by_hand():
    # Sorted: 0.01 x 4, 0.02 x 3, 0.03 x 2 (raised to 0.06) and 0.9 x 1.
    assert holm([0.03, 0.01, 0.9, 0.02]) == pytest.approx([0.06, 0.04, 0.9, 0.06])
    assert holm([0.4, 0.5]) == pytest.approx([0.8, 0.8])
    assert holm([0.7, 0.6]) == pytest.approx([1, 1])
    assert holm([0.03]) == pytest.approx([0.03])


def test_it_wins_only_against_all_five():
    win = judge(pairs_of({1: same_for_all(-0.1, 0.04)})).iloc[0]
    assert (win["answer"], win["win_p_value"]) == ("wins", 0.04)

    one_unclear = same_for_all(-0.1, 0.001) | {"garch": (-0.1, 0.06)}
    row = judge(pairs_of({1: one_unclear})).iloc[0]
    assert (row["answer"], row["win_p_value"]) == ("cannot tell", 0.06)


def test_losing_clearly_to_all_is_not_evidence_of_a_win():
    row = judge(pairs_of({1: same_for_all(0.1, 0.001)})).iloc[0]
    assert (row["answer"], row["win_p_value"]) == ("loses", 1)
    assert row["loses_to"] == ", ".join(sorted(CLASSIC))


@pytest.mark.parametrize(
    ("p_value", "answer"), [(0.009, "loses"), (0.011, "cannot tell")]
)
def test_it_loses_to_one_model_only_after_the_correction_for_five(p_value, answer):
    tests = same_for_all(-0.1, 0.9) | {"har": (0.1, p_value)}
    row = judge(pairs_of({1: tests})).iloc[0]
    assert row["answer"] == answer
    assert row["loses_to"] == ("har" if answer == "loses" else "")
    assert row["win_p_value"] == 1


def test_a_clear_win_over_one_model_is_not_a_loss():
    tests = same_for_all(0.1, 0.9) | {"har": (-0.1, 0.0001)}
    assert judge(pairs_of({1: tests})).iloc[0]["answer"] == "cannot tell"


def test_the_evidence_is_corrected_for_three_horizons():
    tests = {
        1: same_for_all(-0.1, 0.02),
        5: same_for_all(-0.1, 0.30),
        22: same_for_all(-0.1, 0.01),
    }
    table = judge(pairs_of(tests)).set_index("horizon")
    assert table["answer"].to_dict() == {1: "wins", 5: "cannot tell", 22: "wins"}
    expected = {1: 0.04, 5: 0.30, 22: 0.03}
    assert table["win_p_value_holm"].to_dict() == pytest.approx(expected)


def test_the_order_of_a_pair_does_not_matter():
    pairs = pairs_of({1: same_for_all(-0.1, 0.2)})
    swapped = pairs.rename(columns={"model_a": "model_b", "model_b": "model_a"})
    swapped["difference"] *= -1
    pd.testing.assert_frame_equal(judge(pairs), judge(swapped))
    table = against(pairs, "transformer", ["har"])
    assert table["difference"].to_list() == [-0.1] * 3
    assert against(pairs, "har", ["transformer"])["difference"].to_list() == [0.1] * 3


def test_a_missing_rival_or_value_is_refused():
    with pytest.raises(ValueError, match="against each"):
        judge(pairs_of({1: dict.fromkeys(CLASSIC[1:], (-0.1, 0.01))}))
    # One rival missing at one horizon only.
    pairs = pairs_of({1: same_for_all(-0.1, 0.01), 5: same_for_all(-0.1, 0.01)})
    is_gone = (pairs["horizon"] == 5) & (pairs["model_a"] == "har")
    with pytest.raises(ValueError, match="against each"):
        judge(pairs[~is_gone])
    with pytest.raises(ValueError, match="once"):
        judge(pd.concat([pairs, pairs]))
    with pytest.raises(ValueError, match="missing"):
        judge(pairs.assign(dm_p_value=np.nan))
    with pytest.raises(ValueError, match="horizons"):
        judge(pairs[pairs["horizon"] != 22])
    with pytest.raises(ValueError, match="one run"):
        judge(pd.concat([pairs, pairs.assign(window="rolling")]))


def test_an_input_helps_only_after_the_correction_for_all_the_tests():
    tests = {
        1: {
            "transformer-no-return": (-0.1, 0.012),
            "transformer-no-variance": (-0.1, 0.001),
        },
        5: {
            "transformer-no-return": (-0.1, 0.013),
            "transformer-no-variance": (0.1, 0.001),
        },
        22: {
            "transformer-no-return": (-0.1, 0.5),
            "transformer-no-variance": (-0.1, 0.5),
        },
    }
    table = judge_inputs(pairs_of(tests))
    helps = table.set_index(["horizon", "rival"])["input_helps"].to_dict()
    # Six tests: 0.001 x 6 and x 5, then 0.012 x 4 = 0.048 and 0.013 x 3, which
    # is raised to 0.048 as well.
    assert helps == {
        (1, "transformer-no-return"): True,
        (1, "transformer-no-variance"): True,
        (5, "transformer-no-return"): True,
        (5, "transformer-no-variance"): False,
        (22, "transformer-no-return"): False,
        (22, "transformer-no-variance"): False,
    }


def test_command_prints_the_answer(tmp_path, capsys):
    pairs_of({1: same_for_all(-0.1, 0.04)}).to_csv(tmp_path / "pairs.csv", index=False)
    main([str(tmp_path / "pairs.csv")])
    printed = capsys.readouterr().out
    assert printed.startswith("simulated data, expanding window")
    assert "wins" in printed

    inputs = pairs_of({1: dict.fromkeys(ABLATIONS, (-0.1, 0.001))})
    inputs.to_csv(tmp_path / "pairs.csv", index=False)
    main([str(tmp_path / "pairs.csv"), "--ablations"])
    assert "input_helps" in capsys.readouterr().out
