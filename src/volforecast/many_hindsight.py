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
from scipy import stats

from volforecast.dm import diebold_mariano
from volforecast.many_assets import (
    DATA_NAMES,
    DATA_NOTES,
    EVERYTHING,
    INSIDE,
    SPLITS,
    Groups,
    _ahead,
    _table,
    challenge,
    losses_of,
    read_forecasts,
    scopes_of,
    volare_groups,
)
from volforecast.panel import RIVALS, decide, mean_over_group, mean_over_groups
from volforecast.types import HORIZONS
from volforecast.verdict import CHALLENGER, LEVEL

CRASH = (pd.Timestamp("2020-02-15"), pd.Timestamp("2020-04-30"))
"""The days of the crash. Chosen after seeing where the gap is."""

OTHER_CRASHES = (
    ("2020-02-15", "2020-03-31"),
    ("2020-02-15", "2020-05-31"),
    ("2020-02-15", "2020-06-30"),
    ("2020-01-14", "2020-04-30"),
)
"""Other limits for the same days, to see how much the choice matters. The last one
starts 22 days of trading earlier, so that no forecast left in reaches the crash."""

RIVAL = "har-log"
"""The classic model with the lowest error at every horizon of the main run."""

Tables = Mapping[str, Mapping[int, pd.DataFrame]]
"""What ``read_forecasts`` gives: a table per asset and horizon."""


def in_crash(
    dates: pd.DatetimeIndex, crash: tuple[pd.Timestamp, pd.Timestamp] | None = None
) -> pd.Series:
    first, last = crash or CRASH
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
    return table.join(decide(outside_tests)[["answer", "lose_p_value_corrected"]])


def other_limits(groups: Groups, tables: Tables) -> pd.DataFrame:
    """What the rule says without the crash, for other first and last days of it."""
    rows = []
    for first, last in OTHER_CRASHES:
        crash = pd.Timestamp(first), pd.Timestamp(last)
        tests = {}
        for horizon in HORIZONS:
            losses = {}
            for asset, of_asset in tables.items():
                table = of_asset[horizon]
                outside = ~in_crash(table.index, crash)
                losses[asset] = losses_of(table, "qlike", outside)
            daily = scopes_of(groups, losses)[EVERYTHING]
            tests[horizon] = challenge(daily, horizon, RIVALS)
        answers = decide(tests).assign(first=crash[0], last=crash[1])
        rows.append(answers.rename_axis("horizon").reset_index())
    return pd.concat(rows).set_index(["first", "last", "horizon"])


def share_of_assets(groups: Groups, tables: Tables) -> pd.DataFrame:
    """How much of the gap to ``RIVAL`` each asset holds, by horizon.

    The gap is a mean over the groups of a mean over their assets, so an asset of a
    small group weighs more. The shares add up to one. ``without`` is the gap when
    the asset is left out of the averages, on the same days.
    """
    found = {}
    for horizon in HORIZONS:
        losses = losses_on(tables, horizon, None)
        shared = scopes_of(groups, losses)[EVERYTHING].index
        gap = {}
        for asset, table in losses.items():
            mean = table.loc[shared].mean().groupby(level="model").mean()
            gap[asset] = mean[CHALLENGER] - mean[RIVAL]
        gap = pd.Series(gap)
        total = np.mean([gap[list(assets)].mean() for assets in groups.values()])
        for assets in groups.values():
            for asset in assets:
                part = gap[asset] / len(assets) / len(groups)
                rest = [
                    gap[[name for name in others if name != asset]].mean()
                    for others in groups.values()
                ]
                row = found.setdefault(asset, {})
                row["share", horizon] = part / total
                row["without", horizon] = np.mean(rest)
    return pd.DataFrame.from_dict(found, orient="index")


def smallest_clear_gap(groups: Groups, tables: Tables) -> pd.DataFrame:
    """The gap to ``RIVAL`` that the rule would have called a loss or a win.

    It takes the noise of the run as it is. A loss is for the first rival to pass
    Holm's correction for the rivals and the horizons, and a win for a gap that
    only has to pass the one for the horizons.
    """
    found = {}
    for horizon in HORIZONS:
        daily = scopes_of(groups, losses_on(tables, horizon, None))[EVERYTHING]
        of_models = daily.T.groupby(level="model").mean().T
        test = diebold_mariano(of_models[CHALLENGER], of_models[RIVAL], horizon)
        found[horizon] = {
            name: stats.t.isf(LEVEL / cases, test.degrees_of_freedom)
            * test.standard_error
            for name, cases in (
                ("loss", len(RIVALS) * len(HORIZONS)),
                ("win", len(HORIZONS)),
            )
        }
    return pd.DataFrame(found).T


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
    limits = smallest_clear_gap(groups, tables)
    first, last = (_day(day) for day in CRASH)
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
                [_verdict(row) for _, row in gap.iterrows()],
            ),
            "",
            "The p-value is that of a loss, corrected as in the protocol. The answer "
            "depends on which days count as the crash:",
            "",
            *_table(
                ["Days left out", *(_ahead(h) for h in HORIZONS)],
                [
                    [
                        f"{_day(first)} to {_day(last)}",
                        *(_verdict(rows.loc[(first, last, h)]) for h in HORIZONS),
                    ]
                    for (first, last), rows in other_limits(groups, tables).groupby(
                        level=["first", "last"], sort=False
                    )
                ],
            ),
            "",
            "## Which assets hold the gap?",
            "",
            "The five with the largest share over all days at 1 day ahead. An asset of "
            "a group of five weighs eight times one of 40. In brackets, the gap "
            "without that asset.",
            "",
            *_table(
                ["Asset", *(_ahead(h) for h in HORIZONS)],
                [
                    [
                        asset,
                        *(
                            f"{row['share', h]:.0%} ({row['without', h]:+.4f})"
                            for h in HORIZONS
                        ),
                    ]
                    for asset, row in share_of_assets(groups, tables)
                    .sort_values(("share", HORIZONS[0]), ascending=False)
                    .head(5)
                    .iterrows()
                ],
            ),
            "",
            "## What gap could the rule have seen?",
            "",
            "With the noise of these days, the smallest gap in QLIKE between the "
            f"transformer and `{RIVAL}` that the rule calls a loss or a win at one "
            "horizon, when no other test helps. A win also needs the other rivals "
            "beaten.",
            "",
            *header,
            *(
                line(name, [f"{value:.3f}" for value in limits[key]])
                for name, key in (("A loss", "loss"), ("A win", "win"))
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


def _day(day: pd.Timestamp) -> str:
    return f"{day.day} {day:%B %Y}"


def _verdict(row: pd.Series) -> str:
    return f"{row['answer']} ({row['lose_p_value_corrected']:.3f})"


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
