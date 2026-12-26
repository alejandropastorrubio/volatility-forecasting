"""Draw the transformer against every other model.

    uv run python -m volforecast.figures results/bitcoin/expanding/pairs.csv \\
        --out docs/transformer-against-others.png

The numbers come from ``pairs.csv``, which ``volforecast.evaluate`` writes. The
figure repeats the kind of data it holds, so simulated results cannot pass for
real ones.
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from volforecast.types import HORIZONS
from volforecast.verdict import CHALLENGER

GROUPS = {
    "Classic formula": (
        "#257de0",
        ("ewma", "har", "har-qlike", "garch", "garch-scaled"),
    ),
    "Neural network": ("#f47230", ("linear", "lstm")),
}
"""Color and models of each group, from top to bottom of the figure."""

INK, FAINT = "#191919", "#666666"


def draw_rivals(pairs: pd.DataFrame, asset: str) -> Figure:
    """QLIKE of every other model minus that of the transformer, over all days.

    One panel per horizon and one line per model, with its 95% interval. Right
    of zero, the transformer is better.
    """
    chosen = pairs[
        (pairs["asset"] == asset)
        & (pairs["loss"] == "qlike")
        & (pairs["period"] == "all")
    ]
    (data,), (window,) = chosen["data"].unique(), chosen["window"].unique()
    names = [name for _, models in GROUPS.values() for name in models]
    figure = Figure(figsize=(9, 4), layout="constrained")
    axes = figure.subplots(1, len(HORIZONS), sharex=True, sharey=True)
    for axis, horizon in zip(axes, HORIZONS, strict=True):
        rows = _rival_minus_transformer(chosen[chosen["horizon"] == horizon])
        for group, (color, models) in GROUPS.items():
            rivals = rows.loc[list(models)]
            axis.errorbar(
                rivals["difference"],
                [names.index(name) for name in models],
                xerr=[
                    rivals["difference"] - rivals["low"],
                    rivals["high"] - rivals["difference"],
                ],
                fmt="o",
                markersize=7,
                linewidth=2,
                color=color,
                label=group,
            )
        axis.axvline(0, color=FAINT, linewidth=1)
        days = "1 day" if horizon == 1 else f"{horizon} days"
        axis.set_title(f"{days} ahead", color=INK, fontsize=11)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=4))
        axis.grid(axis="x", color="#e5e5e5", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(length=0, colors=FAINT, labelsize=9)
        axis.spines[:].set_visible(False)
    axes[0].set_yticks(range(len(names)), names, color=INK, fontsize=10)
    axes[0].invert_yaxis()
    figure.suptitle(
        f"QLIKE of each model minus that of the transformer ({asset}, {data} data)",
        color=INK,
        fontsize=12,
    )
    # A label of the middle panel, because a label of the figure would touch the legend.
    axes[len(axes) // 2].set_xlabel(
        "left of zero: the other model is better  |  right: the transformer is better"
        f"\n95% intervals, {window} window",
        color=FAINT,
        fontsize=9,
    )
    figure.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=len(GROUPS),
        frameon=False,
        fontsize=9,
    )
    return figure


def _rival_minus_transformer(pairs: pd.DataFrame) -> pd.DataFrame:
    """Difference and interval by rival, whatever the order of each pair."""
    columns = ["difference", "ci_low", "ci_high"]
    names = ["difference", "low", "high"]
    as_a = pairs[pairs["model_b"] == CHALLENGER].set_index("model_a")[columns]
    as_b = pairs[pairs["model_a"] == CHALLENGER].set_index("model_b")
    # Changing the sign also swaps the two ends of the interval.
    turned = -as_b[["difference", "ci_high", "ci_low"]]
    return pd.concat([as_a.set_axis(names, axis=1), turned.set_axis(names, axis=1)])


def main(arguments: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m volforecast.figures",
        description="Draw the transformer against every other model.",
    )
    parser.add_argument("pairs", type=Path, help="a pairs.csv from evaluate")
    parser.add_argument("--out", type=Path, required=True, help="a .png or .svg file")
    options = parser.parse_args(arguments)
    pairs = pd.read_csv(options.pairs)
    (asset,) = pairs["asset"].unique()
    options.out.parent.mkdir(parents=True, exist_ok=True)
    draw_rivals(pairs, asset).savefig(options.out, dpi=200, facecolor="white")
    print(f"wrote {options.out}")


if __name__ == "__main__":
    main()
