"""Where does the gap on 50 assets come from? Asked after seeing the result.

    uv run --group neural python -m volforecast.many_hindsight results/volare/expanding

reads the forecasts that ``volforecast.many_assets`` saved there and writes
``hindsight.md`` next to them. Nothing in it decides the answer, which follows the
protocol and uses every day.

The gap between the transformer and the best classic model is largest in the crash
of early 2020. The page says how much of it those days hold, how far off the
forecasts were on them, and what is left without them.
"""

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from volforecast.many_assets import (
    DATA_NAMES,
    DATA_NOTES,
    EVERYTHING,
    INSIDE,
    SPLITS,
    WORDS,
    Groups,
    challenge,
    losses_of,
    read_forecasts,
    scopes_of,
    volare_groups,
)
from volforecast.panel import RIVALS, decide, mean_over_group, mean_over_groups
from volforecast.types import HORIZONS
from volforecast.verdict import CHALLENGER

CRASH = (pd.Timestamp("2020-02-15"), pd.Timestamp("2020-04-30"))
"""The days of the crash. Chosen after seeing where the gap is."""

RIVAL = "har-log"
"""The classic model with the lowest error at every horizon of the main run."""

Tables = Mapping[str, Mapping[int, pd.DataFrame]]
"""What ``read_forecasts`` gives: a table per asset and horizon."""


def in_crash(dates: pd.DatetimeIndex) -> pd.Series:
    first, last = CRASH
    return pd.Series((dates >= first) & (dates <= last), index=dates)


def losses_on(tables: Tables, horizon: int, crash: bool | None) -> dict:
    """The losses of each asset in the crash, outside it, or on all days if None."""
    losses = {}
    for asset, of_asset in tables.items():
        table = of_asset[horizon]
        inside = in_crash(table.index)
        if crash is None:
            inside = inside | ~inside
        elif not crash:
            inside = ~inside
        losses[asset] = losses_of(table, "qlike", inside)
    return losses


def gaps(groups: Groups, tables: Tables) -> pd.DataFrame:
    """The gap to ``RIVAL`` on all days, in the crash and outside it, by horizon.

    ``answer`` is what the rule says with the crash left out.
    """
    rows, outside_tests = {}, {}
    for horizon in HORIZONS:
        row = {}
        for name, crash in (("all", None), ("crash", True), ("outside", False)):
            daily = scopes_of(groups, losses_on(tables, horizon, crash))[EVERYTHING]
            tests = challenge(daily, horizon, RIVALS)
            row[name] = tests.loc[RIVAL, "difference"]
            row[f"days_{name}"] = int(daily[INSIDE].to_numpy().sum())
            if name == "outside":
                outside_tests[horizon] = tests
                row["ci_low"], row["ci_high"] = tests.loc[RIVAL, ["ci_low", "ci_high"]]
                row["p_value"] = tests.loc[RIVAL, "p_value"]
        row["share"] = row["crash"] * row["days_crash"] / (row["all"] * row["days_all"])
        rows[horizon] = row
    table = pd.DataFrame.from_dict(rows, orient="index")
    return table.join(decide(outside_tests)["answer"])


def levels(groups: Groups, tables: Tables) -> pd.DataFrame:
    """Forecast over realised variance in the crash, by model and horizon.

    It is the exponential of the mean logarithm of the ratio, over the assets of
    each group and then over the groups. One means right on average, and a half
    means that the forecast was half of what came. The seeds of a network are
    averaged in logarithms too.
    """
    found = {}
    for horizon in HORIZONS:
        of_groups = {}
        for group, histories in groups.items():
            logs = {}
            for asset in histories:
                table = tables[asset][horizon]
                table = table[in_crash(table.index).to_numpy()]
                # A day of zero variance has no logarithm. The crash has none.
                ratio = table.drop(columns="realised", level="model").div(
                    table["realised", 0], axis=0
                )
                logs[asset] = np.log(ratio).T.groupby(level="model").mean().T
            of_groups[group] = mean_over_group(logs)
        found[horizon] = np.exp(mean_over_groups(of_groups).mean())
    return pd.DataFrame(found)


def outside_the_past(groups: Groups) -> pd.DataFrame:
    """Was the crash beyond anything in the days before it? One row per group.

    For each asset, the highest monthly mean of variance in the crash over the
    highest one before it. ``median`` is that of the group, and ``above`` counts
    the assets where it is over one.
    """
    rows = {}
    for group, histories in groups.items():
        ratios = []
        for history in histories.values():
            monthly = history["variance"].rolling(22).mean()
            before = monthly[monthly.index < CRASH[0]].max()
            ratios.append(monthly[in_crash(monthly.index).to_numpy()].max() / before)
        above = sum(ratio > 1 for ratio in ratios)
        rows[group] = {"median": np.median(ratios), "above": above, "of": len(ratios)}
    return pd.DataFrame.from_dict(rows, orient="index")


def by_year(groups: Groups, tables: Tables) -> pd.DataFrame:
    """The days of each year of forecasts and its mean gap to ``RIVAL``, by horizon."""
    found = {}
    for horizon in HORIZONS:
        daily = scopes_of(groups, losses_on(tables, horizon, None))[EVERYTHING]
        of_models = daily.T.groupby(level="model").mean().T
        gap = of_models[CHALLENGER] - of_models[RIVAL]
        of_years = gap.groupby(gap.index.year)
        found["days"] = of_years.size()
        found[horizon] = of_years.mean()
    return pd.DataFrame(found)


def to_markdown(groups: Groups, tables: Tables, data: str, window: str) -> str:
    gap, level, years = (
        gaps(groups, tables),
        levels(groups, tables),
        by_year(groups, tables),
    )
    first, last = (f"{day.day} {day:%B %Y}" for day in CRASH)
    titles = ["", *(f"{h} day{'s' if h > 1 else ''}" for h in HORIZONS)]
    header = [f"| {' | '.join(titles)} |", "| --- " * len(titles) + "|"]

    def line(name: str, cells: Sequence[str]) -> str:
        return f"| {name} | {' | '.join(cells)} |"

    days = gap.iloc[0]
    return "\n".join(
        [
            f"# Questions asked in hindsight, {DATA_NAMES[data]} data, {window} window",
            "",
            DATA_NOTES[data],
            "",
            "Everything here was asked after seeing [the result](results.md). It "
            "decides nothing. The days of the crash were chosen by looking at where "
            "the gap is.",
            "",
            f"Made with `uv run --group neural python -m volforecast.many_hindsight "
            f"results/{data}/{window}`, from the forecasts of the run.",
            "",
            "## How much of the gap is the crash of 2020?",
            "",
            f"QLIKE of the transformer minus that of `{RIVAL}`. The crash is from "
            f"{first} to {last}, {days['days_crash']:.0f} of the "
            f"{days['days_all']:,.0f} days.",
            "",
            *header,
            line("All days", [f"{row['all']:+.4f}" for _, row in gap.iterrows()]),
            line("In the crash", [f"{row['crash']:+.4f}" for _, row in gap.iterrows()]),
            line(
                "Share of the gap that the crash holds",
                [f"{row['share']:.0%}" for _, row in gap.iterrows()],
            ),
            line(
                "Outside the crash",
                [f"{row['outside']:+.4f}" for _, row in gap.iterrows()],
            ),
            line(
                "Its 95% interval",
                [
                    f"{row['ci_low']:+.4f} to {row['ci_high']:+.4f}"
                    for _, row in gap.iterrows()
                ],
            ),
            line(
                "What the rule would say without the crash",
                [WORDS[row["answer"]] for _, row in gap.iterrows()],
            ),
            "",
            "## How far off were the forecasts in the crash?",
            "",
            "Forecast divided by what came, averaged in logarithms over the days of "
            "the crash. One is right on average, and 0.50 is half of what came.",
            "",
            *header,
            *(
                line(f"`{model}`", [f"{value:.2f}" for value in row])
                for model, row in level.sort_values(
                    HORIZONS[0], ascending=False
                ).iterrows()
            ),
            "",
            "## Had the models seen anything like it?",
            "",
            "The highest mean variance over 22 days in the crash, divided by the "
            "highest one before it.",
            "",
            "| Group | Middle asset | Assets where it is above 1 |",
            "| --- | --- | --- |",
            *(
                f"| {group} | {row['median']:.1f} | {row['above']:.0f} of "
                f"{row['of']:.0f} |"
                for group, row in outside_the_past(groups).iterrows()
            ),
            "",
            "## The gap in each year",
            "",
            *header,
            *(
                line(
                    f"{year} ({row['days']:.0f} days)",
                    [f"{row[horizon]:+.4f}" for horizon in HORIZONS],
                )
                for year, row in years.iterrows()
            ),
            "",
        ]
    )


def main(arguments: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m volforecast.many_hindsight",
        description="Say where the gap on 50 assets comes from.",
    )
    parser.add_argument("run", type=Path, help="folder of a run of many_assets")
    parser.add_argument("--network-seeds", type=int, default=5)
    options = parser.parse_args(arguments)
    groups, window = volare_groups(), options.run.name
    tables, _ = read_forecasts(
        groups, SPLITS[window], options.network_seeds, options.run / "forecasts"
    )
    text = to_markdown(groups, tables, "volare", window)
    (options.run / "hindsight.md").write_text(text, encoding="utf-8")
    print(f"wrote {options.run}/hindsight.md")


if __name__ == "__main__":
    main()
