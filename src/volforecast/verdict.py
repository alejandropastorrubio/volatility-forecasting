"""Apply the rule of ``docs/protocol.md`` to the tests of every pair of models.

    uv run python -m volforecast.verdict results/bitcoin/expanding/pairs.csv

prints, for each horizon, whether the transformer wins, loses or cannot be told
apart from the classic models. With ``--ablations`` it says instead which inputs
help the transformer, from a run with its two ablations. The rules were fixed
before any result on real prices. They live in code so that nobody has to apply
them by hand.
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from volforecast.types import HORIZONS

CHALLENGER = "transformer"
CLASSIC = ("ewma", "har", "har-qlike", "garch", "garch-scaled")
ABLATIONS = ("transformer-no-return", "transformer-no-variance")
LEVEL = 0.05


def holm(p_values: Sequence[float]) -> np.ndarray:
    """Holm's correction for several tests, in the order given.

    The smallest p-value is multiplied by the number of tests, the next one by
    one less, and so on. A corrected value is never below that of a smaller
    p-value, nor above one.
    """
    p_values = np.asarray(p_values, dtype=float)
    order = p_values.argsort()
    factors = np.arange(len(p_values), 0, -1)
    corrected = np.maximum.accumulate(p_values[order] * factors).clip(max=1)
    result = np.empty(len(p_values))
    result[order] = corrected
    return result


def against(pairs: pd.DataFrame, model: str, rivals: Sequence[str]) -> pd.DataFrame:
    """QLIKE of ``model`` minus that of each rival, over all days.

    ``pairs`` holds each pair once, in either order. The result has one row per
    asset, horizon and rival, with the difference and its p-value. Below zero,
    ``model`` is better.
    """
    chosen = pairs[(pairs["loss"] == "qlike") & (pairs["period"] == "all")]
    if chosen[["data", "window"]].drop_duplicates().shape[0] != 1:
        raise ValueError("expected the pairs of one run")
    for asset, horizons in chosen.groupby("asset")["horizon"]:
        # Holm's correction counts the horizons, so a missing one would weaken it.
        if set(horizons) != set(HORIZONS):
            raise ValueError(f"expected the horizons {HORIZONS} for {asset}")
    as_a = chosen[(chosen["model_a"] == model) & chosen["model_b"].isin(rivals)]
    as_b = chosen[(chosen["model_b"] == model) & chosen["model_a"].isin(rivals)]
    rows = pd.concat(
        [
            as_a.assign(rival=as_a["model_b"]),
            as_b.assign(rival=as_b["model_a"], difference=-as_b["difference"]),
        ]
    )
    table = rows.set_index(["asset", "horizon", "rival"])
    table = table[["difference", "dm_p_value"]].sort_index()
    cases = chosen[["asset", "horizon"]].drop_duplicates()
    if not table.index.is_unique or len(table) != len(cases) * len(rivals):
        raise ValueError(f"expected {model} against each of {', '.join(rivals)}, once")
    if table.isna().any(axis=None):
        raise ValueError("a difference or a p-value is missing")
    return table


def judge(pairs: pd.DataFrame) -> pd.DataFrame:
    """One row per asset and horizon, with the answer and the evidence for a win.

    - ``wins``: a lower mean QLIKE than all five classic models, and every test
      rejects at the 5% level.
    - ``loses``: some classic model has a lower mean QLIKE and its test rejects
      at the 5% level after Holm's correction for five tests.
    - ``cannot tell``: anything else.

    ``win_p_value`` is the largest of the five p-values, or one if any classic
    model has a lower mean QLIKE. ``win_p_value_holm`` corrects it for the
    number of horizons.
    """
    rows = []
    tests = against(pairs, CHALLENGER, CLASSIC)
    for (asset, horizon), rivals in tests.groupby(["asset", "horizon"]):
        difference = rivals["difference"].to_numpy()
        p_values = rivals["dm_p_value"].to_numpy()
        win_p_value = p_values.max() if (difference < 0).all() else 1.0
        worse = (difference > 0) & (holm(p_values) < LEVEL)
        names = rivals.index.get_level_values("rival")
        rows.append(
            {
                "asset": asset,
                "horizon": horizon,
                "answer": "wins"
                if win_p_value < LEVEL
                else "loses"
                if worse.any()
                else "cannot tell",
                "win_p_value": win_p_value,
                "loses_to": ", ".join(names[worse]),
            }
        )
    table = pd.DataFrame(rows)
    corrected = table.groupby("asset")["win_p_value"].transform(holm)
    table.insert(4, "win_p_value_holm", corrected)
    return table


def judge_inputs(pairs: pd.DataFrame) -> pd.DataFrame:
    """Does the transformer lose accuracy without an input?

    Each of ``ABLATIONS`` is the transformer without one input. An input helps at
    a horizon if the full version has the lower mean QLIKE and the test rejects
    at the 5% level after Holm's correction for the six tests.
    """
    tests = against(pairs, CHALLENGER, ABLATIONS)
    corrected = tests.groupby("asset")["dm_p_value"].transform(holm)
    tests["dm_p_value_holm"] = corrected
    tests["input_helps"] = (tests["difference"] < 0) & (corrected < LEVEL)
    return tests.reset_index()


def main(arguments: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m volforecast.verdict",
        description="Say who wins at each horizon, by the rule of the protocol.",
    )
    parser.add_argument("pairs", type=Path, help="a pairs.csv from evaluate")
    parser.add_argument(
        "--ablations", action="store_true", help="say which inputs help instead"
    )
    options = parser.parse_args(arguments)
    pairs = pd.read_csv(options.pairs)
    answer = judge_inputs(pairs) if options.ablations else judge(pairs)
    # Only the main run decides, and simulated prices decide nothing.
    print(f"{pairs['data'].iloc[0]} data, {pairs['window'].iloc[0]} window")
    print(answer.to_string(index=False))


if __name__ == "__main__":
    main()
