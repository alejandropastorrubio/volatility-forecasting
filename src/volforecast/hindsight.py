"""Questions asked after the main results on Bitcoin were seen.

    uv run python -m volforecast.hindsight results/bitcoin/expanding/forecasts.csv

reads the forecasts of the main run, which ``volforecast.evaluate`` saves, and
writes ``hindsight.md`` next to its tables. ``docs/protocol.md`` planned none of
this, so none of it changes the answer. It says how far to trust it.
"""

import argparse
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from volforecast.dm import MAX_TERMS, diebold_mariano
from volforecast.evaluate import SPLITS, bitcoin_histories
from volforecast.losses import qlike
from volforecast.types import HORIZONS
from volforecast.verdict import CHALLENGER, CLASSIC, holm, judge

RIVAL = "har-qlike"
"""The classic model with the lowest QLIKE at one and five days. At 22 days EWMA is
level with it."""


def daily_losses(run: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """QLIKE by day and model, the mean of the seeds for a network."""
    rows = run[run["horizon"] == horizon]
    losses = qlike(rows["realised"].to_numpy(), rows["forecast"].to_numpy())
    rows = rows.assign(loss=losses)
    return rows.pivot_table(index="date", columns="model", values="loss")


def answers(run: pd.DataFrame, max_terms: float) -> pd.DataFrame:
    """The rule of the protocol, with another cap on the waves of the test.

    ``p_value`` and ``p_value_holm`` belong to the test against ``RIVAL``.
    """
    (asset,) = run["asset"].unique()
    pairs = []
    for horizon in HORIZONS:
        losses = daily_losses(run, horizon)
        for rival in CLASSIC:
            test = diebold_mariano(
                losses[CHALLENGER], losses[rival], horizon, max_terms
            )
            pairs.append(
                {
                    "data": "",
                    "window": "",
                    "asset": asset,
                    "horizon": horizon,
                    "period": "all",
                    "loss": "qlike",
                    "model_a": CHALLENGER,
                    "model_b": rival,
                    "difference": test.mean_difference,
                    "dm_p_value": test.p_value,
                }
            )
    pairs = pd.DataFrame(pairs)
    corrected = pairs.groupby("horizon")["dm_p_value"].transform(holm)
    against_rival = pairs.assign(p_value_holm=corrected)
    against_rival = against_rival[against_rival["model_b"] == RIVAL]
    table = judge(pairs).set_index("horizon")[["answer"]]
    table["p_value"] = against_rival.set_index("horizon")["dm_p_value"]
    table["p_value_holm"] = against_rival.set_index("horizon")["p_value_holm"]
    return table


def by_year(run: pd.DataFrame) -> pd.DataFrame:
    """QLIKE of the transformer minus that of ``RIVAL``, one column per horizon.

    One row per year, then one for all days and one for all days but 2020.
    """
    columns = {}
    for horizon in HORIZONS:
        losses = daily_losses(run, horizon)
        gap = losses[CHALLENGER] - losses[RIVAL]
        year = gap.index.year
        means = gap.groupby(year).mean()
        means.index = means.index.astype(str)
        means["all days"] = gap.mean()
        means["all but 2020"] = gap[year != 2020].mean()
        columns[horizon] = means
    return pd.DataFrame(columns)


def levels(run: pd.DataFrame, baseline: str = "har") -> pd.DataFrame:
    """How much of each gap to ``baseline`` is the level of the forecasts.

    ``forecast_over_realised`` is the ratio of the two means: above one, the
    model forecasts too high. ``gap`` is the difference in QLIKE as published.
    ``gap_at_best_level`` is the same after each forecast is multiplied by the
    one number that would have given it the lowest QLIKE. Nobody could have known
    that number in advance. What is left is how well a model follows the changes.
    """
    inverse = run["realised"] / run["forecast"]
    keys = [run["model"], run["seed"], run["horizon"]]
    best_level = inverse.groupby(keys).transform("mean")
    adjusted = run.assign(forecast=run["forecast"] * best_level)
    rows = []
    for horizon in HORIZONS:
        means = run[run["horizon"] == horizon].groupby("model")
        before = daily_losses(run, horizon).mean()
        after = daily_losses(adjusted, horizon).mean()
        table = pd.DataFrame(
            {
                "horizon": horizon,
                "forecast_over_realised": means["forecast"].mean()
                / means["realised"].mean(),
                "gap": before - before[baseline],
                "gap_at_best_level": after - after[baseline],
            }
        )
        rows.append(table.reset_index())
    return pd.concat(rows, ignore_index=True)


def garch_scale(run: pd.DataFrame, history: pd.DataFrame, refits: list[int]) -> dict:
    """Why scaling GARCH did not help, at one day ahead."""
    squared = np.log(history["close"] / history["open"]) ** 2
    variance = history["variance"]
    training = [
        variance.iloc[: day + 1].mean() / squared.iloc[: day + 1].mean()
        for day in refits
    ]
    rows = run[(run["model"] == "garch") & (run["horizon"] == 1)].set_index("date")
    following = squared.shift(-1).loc[rows.index]
    ratio = rows["realised"].mean() / following.mean()
    plain = qlike(rows["realised"], rows["forecast"])
    rescaled = qlike(rows["realised"], ratio * rows["forecast"])
    losses = daily_losses(run, 1)
    return {
        "first": training[0],
        "last": training[-1],
        "forecast_days": ratio,
        "over_squared_returns": rows["forecast"].mean() / following.mean(),
        "gap": (losses["garch-scaled"] - losses["garch"]).mean(),
        "gap_with_true_ratio": float((rescaled - plain).mean()),
    }


def to_markdown(run: pd.DataFrame, history: pd.DataFrame, refits: list[int]) -> str:
    capped, uncapped = answers(run, MAX_TERMS), answers(run, math.inf)
    lines = [
        "# In hindsight: how far to trust the main results",
        "",
        "These questions were asked after the main results on Bitcoin were seen. "
        "The protocol planned none of them, so none changes the answer.",
        "",
        "Made with `uv run python -m volforecast.hindsight "
        "results/bitcoin/expanding/forecasts.csv`, after the command in "
        "[results.md](results.md).",
        "",
        "## Does the answer depend on the change to the test?",
        "",
        f"The Diebold-Mariano test uses at most {MAX_TERMS} cosine waves since the "
        "day of these results. The change was chosen on simulated losses, and pushed "
        "before any two models were compared on real prices. The p-values are for "
        f"the transformer against `{RIVAL}`.",
        "",
        "| Days ahead | Test | p-value | After Holm's correction | Answer |",
        "| --- | --- | --- | --- | --- |",
    ]
    for horizon in HORIZONS:
        for name, table in (("as used", capped), ("without the cap", uncapped)):
            row = table.loc[horizon]
            lines.append(
                f"| {horizon} | {name} | {row['p_value']:.3f} | "
                f"{row['p_value_holm']:.3f} | {row['answer']} |"
            )
    lines += [
        "",
        "## Does one year decide it?",
        "",
        f"QLIKE of the transformer minus that of `{RIVAL}`, by the year in which "
        "the forecast was made. Below zero, the transformer is better.",
        "",
        "| Year | 1 day | 5 days | 22 days |",
        "| --- | --- | --- | --- |",
    ]
    for year, row in by_year(run).iterrows():
        cells = " | ".join(f"{row[horizon]:+.3f}" for horizon in HORIZONS)
        lines.append(f"| {year} | {cells} |")
    lines += [
        "",
        "## How much is only the level?",
        "",
        "The mean forecast over the mean realised variance, and the gap in QLIKE to "
        "`har` before and after each forecast is multiplied by the best single "
        "number for it. That number is only known afterwards.",
        "",
        "| Days ahead | Model | Forecast over realised | Gap | Gap at the best level |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in levels(run).itertuples():
        lines.append(
            f"| {row.horizon} | {row.model} | {row.forecast_over_realised:.2f} | "
            f"{row.gap:+.3f} | {row.gap_at_best_level:+.3f} |"
        )
    scale = garch_scale(run, history, refits)
    lines += [
        "",
        "## Why did scaling GARCH not help?",
        "",
        "The scaled version multiplies the forecast by the ratio of mean variance to "
        "mean squared return in the training days. All numbers are for one day ahead.",
        "",
        f"- That ratio is {scale['first']:.2f} at the first fit and "
        f"{scale['last']:.2f} at the last. Over the forecast days it is "
        f"{scale['forecast_days']:.2f}.",
        f"- Plain GARCH forecasts {scale['over_squared_returns']:.2f} times the mean "
        "squared return that it is meant to forecast.",
        f"- Scaling raises QLIKE by {scale['gap']:.3f}. With the ratio of the "
        "forecast days, which nobody could have known, it would still raise it by "
        f"{scale['gap_with_true_ratio']:.3f}.",
        "",
    ]
    return "\n".join(lines)


def main(arguments: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m volforecast.hindsight",
        description="Say how far to trust the main results on Bitcoin.",
    )
    parser.add_argument("forecasts", type=Path, nargs="+", help="of the main run")
    parser.add_argument(
        "--out", type=Path, default=Path("results/bitcoin/expanding/hindsight.md")
    )
    options = parser.parse_args(arguments)
    files = [pd.read_csv(path, parse_dates=["date"]) for path in options.forecasts]
    run = pd.concat(files, ignore_index=True).drop_duplicates()
    kinds = run[["data", "window"]].drop_duplicates().to_numpy().tolist()
    if kinds != [["bitcoin", "expanding"]]:
        parser.error("expected the forecasts of the main run on Bitcoin")
    (history,) = bitcoin_histories().values()
    refits = [days[0] for days in SPLITS["expanding"].folds(len(history))]
    options.out.write_text(to_markdown(run, history, refits), encoding="utf-8")
    print(f"wrote {options.out}")


if __name__ == "__main__":
    main()
