"""Write the data of the page in ``web`` from the published tables.

    uv run python -m volforecast.export

reads ``pairs.csv`` of the four runs of the protocol and writes ``web/data.js``.
The page does no statistics of its own: it shows these numbers, and it changes
their sign when the two models are picked in the other order. The file is a script
and not JSON because a browser does not let a page opened from disk read other
files, but it does load a script.
"""

import argparse
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd

from volforecast.evaluate import PERIODS
from volforecast.figures import RUNS
from volforecast.types import HORIZONS
from volforecast.verdict import CLASSIC, judge

MODELS = {
    "ewma": ("EWMA", "EWMA", "an average of past days where recent ones count more"),
    "har": ("HAR", "HAR", "a regression on the last day, week and month"),
    "har-qlike": (
        "HAR on QLIKE",
        "HAR on QLIKE",
        "HAR fitted on the measure of error that judges the models",
    ),
    "garch": (
        "GARCH(1,1)",
        "GARCH(1,1)",
        "variance follows its last value and the last daily return",
    ),
    "garch-scaled": (
        "GARCH, scaled",
        "scaled GARCH",
        "GARCH moved to the average level of the quantity to forecast",
    ),
    "linear": ("Linear network", "the linear network", "one layer on the last 66 days"),
    "lstm": ("LSTM", "the LSTM", "a recurrent network on the last 66 days"),
    "transformer": (
        "Transformer",
        "the transformer",
        "the AI model, on the last 66 days",
    ),
}
"""Name in a list, name in a sentence, and idea of each model."""

DECIMALS = 8
"""Of every number in the file. The page shows three, and with only a few more
here, rounding twice can give another third decimal than rounding once."""

VALUES = ("difference", "ci_low", "ci_high", "dm_p_value")

HEADER = (
    "// Made by: uv run python -m volforecast.export. Do not edit by hand.\n"
    "// Each pair: QLIKE of the first model minus that of the second, both ends of\n"
    "// the 95% interval, and the p-value of the Diebold-Mariano test.\n"
)


def export(runs: Mapping[str, pd.DataFrame]) -> dict:
    """What the page needs, by run, horizon, period and pair of models.

    ``runs`` holds the ``pairs.csv`` of each run in ``RUNS``. All of them must be
    about one asset and the same kind of data.
    """
    tables = pd.concat([runs[name] for name in RUNS])
    (data,), (asset,) = tables["data"].unique(), tables["asset"].unique()
    return {
        "data": data,
        "asset": asset,
        "models": {
            model: {
                "name": name,
                "words": words,
                "idea": idea,
                "formula": model in CLASSIC,
            }
            for model, (name, words, idea) in MODELS.items()
        },
        "runs": {
            name: {"title": title, "learns": learns, **_run(runs[name])}
            for name, (title, learns) in RUNS.items()
        },
    }


def _run(pairs: pd.DataFrame) -> dict:
    chosen = pairs[pairs["loss"] == "qlike"]
    (first,), (last,) = chosen["first_day"].unique(), chosen["last_day"].unique()
    answers = judge(pairs).set_index("horizon")["answer"]
    days = chosen.groupby("period")["days"].unique()
    cells = {}
    for horizon in HORIZONS:
        for period in PERIODS:
            rows = chosen[(chosen["horizon"] == horizon) & (chosen["period"] == period)]
            if rows.duplicated(["model_a", "model_b"]).any() or rows.empty:
                raise ValueError(f"expected each pair once at {horizon}, {period}")
            cells[f"{horizon} {period}"] = {
                f"{row.model_a} {row.model_b}": [
                    round(getattr(row, value), DECIMALS) for value in VALUES
                ]
                for row in rows.itertuples()
            }
    return {
        "first_day": first,
        "last_day": last,
        "days": {period: int(days[period].item()) for period in PERIODS},
        "answers": {str(horizon): answers[horizon] for horizon in HORIZONS},
        "pairs": cells,
    }


def to_script(content: dict) -> str:
    text = json.dumps(content, indent=0, allow_nan=False)
    # One line per pair instead of one per number, so that a diff can be read.
    text = re.sub(r"\[\n|\n(?=\])|(?<=,)\n(?=[-\d])", lambda m: m[0].strip(), text)
    return f"{HEADER}const RESULTS = {text};\n"


def main(arguments: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m volforecast.export",
        description="Write the data of the page in web/ from the published tables.",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("results/bitcoin"),
        help="folder with the tables of the four runs",
    )
    parser.add_argument("--out", type=Path, default=Path("web/data.js"))
    options = parser.parse_args(arguments)
    runs = {name: pd.read_csv(options.results / name / "pairs.csv") for name in RUNS}
    options.out.parent.mkdir(parents=True, exist_ok=True)
    options.out.write_text(to_script(export(runs)), encoding="utf-8")
    print(f"wrote {options.out}")


if __name__ == "__main__":
    main()
