"""Draw every picture of the README and of the write-up.

    uv run python -m volforecast.figures

writes six files to ``docs/images``:

- ``answer.png``: the answer at each horizon in each run, by the rule of the
  protocol, from the tables in ``results/bitcoin``.
- ``answer-on-50-assets.png``: the answer at each horizon on 50 assets and in each
  group, from the tables in ``results/volare/expanding``.
- ``error-on-each-asset.png``: the gap to the best formula on each of the 50
  assets, and the average with its interval, from the same tables.
- ``transformer-against-others.png``: the transformer against every other model
  in the main run on Bitcoin.
- ``what-a-forecast-is.png``: two forecasts on simulated prices.
- ``how-the-race-works.png``: the first rounds of the walk-forward splits.

The first four repeat the kind of data their tables hold, so simulated results
cannot pass for real ones. None of them shows a daily series of real prices.
"""

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import MaxNLocator

from volforecast.evaluate import simulated_histories
from volforecast.models.har import HAR
from volforecast.panel import RIVALS
from volforecast.splits import EXPANDING, WalkForward
from volforecast.types import HORIZONS
from volforecast.verdict import CHALLENGER, CLASSIC, judge

FORMULA, NETWORK, FORECAST = "#257de0", "#f47230", "#00b894"
INK, FAINT, HAIRLINE, NEUTRAL = "#191919", "#666666", "#e5e5e5", "#ebebeb"

GROUPS = {
    "Classic formula": (
        FORMULA,
        ("ewma", "har", "har-qlike", "garch", "garch-scaled"),
    ),
    "Neural network": (NETWORK, ("linear", "lstm")),
}
"""Color and models of each group, from top to bottom of the figure."""

RUNS = {
    "expanding": ("Main run", "learns from every past day"),
    "rolling": ("Check 1", "from the last 1,000 days"),
    "expanding-2000": ("Check 2", "from 2,000 days or more"),
    "rolling-2000": ("Check 3", "from the last 2,000 days"),
}
"""The runs of the protocol: folder, name and what the models learn from."""

EVERYTHING = "all groups"
SCOPES = {
    EVERYTHING: ("All 50 assets", "each group counts the same"),
    "stocks": ("40 stocks", "large US companies"),
    "futures": ("5 futures", "corn, oil, S&P 500, gold, gas"),
    "forex": ("5 exchange rates", "against the US dollar"),
}
"""The rows of the picture for many assets: scope in the table, name and detail."""

ANSWERS = {
    "wins": ("AI model wins", NETWORK, INK),
    "cannot tell": ("Too close to call", NEUTRAL, INK),
    "loses": ("Formula wins", FORMULA, "white"),
}
"""Words, color of the cell and color of its text for each answer of ``judge``."""

WIDTH, MARGIN = 7, 0.15
"""Inches. With text of 11 points or more it can still be read on a phone."""


def draw_answer(runs: Mapping[str, pd.DataFrame]) -> Figure:
    """One cell per run and horizon, with the answer of ``verdict.judge``.

    ``runs`` holds the ``pairs.csv`` of each run in ``RUNS``. The title counts the
    cells, so it follows the tables.
    """
    answers = {name: _answers(runs[name]) for name in RUNS}
    tables = pd.concat([runs[name] for name in RUNS])
    (data,) = tables["data"].unique()
    given = [answer for row in answers.values() for answer in row]
    years = f"{tables['first_day'].min()[:4]} to {tables['last_day'].max()[:4]}"
    return _draw_cells(
        f"The AI model wins {given.count('wins')} of {len(given)} comparisons",
        f"A transformer against {len(CLASSIC)} simple formulas. "
        f"{data.capitalize()} data, {years}",
        {name: (*RUNS[name], row) for name, row in answers.items()},
    )


def draw_many_assets(answers: pd.DataFrame) -> Figure:
    """One cell per group and horizon, from the ``answers.csv`` of the main run.

    The first row decides. The title says what it says, so it follows the table.
    """
    (data,) = answers["data"].unique()
    table = answers.set_index(["scope", "horizon"])["answer"]
    rows = {
        scope: (title, detail, [table.loc[(scope, h)] for h in HORIZONS])
        for scope, (title, detail) in SCOPES.items()
    }
    _, _, deciding = rows[EVERYTHING]
    title = f"The AI model wins at {deciding.count('wins')} of {len(HORIZONS)} horizons"
    source = {"simulated": "Simulated data", "volare": "VOLARE data"}[data]
    return _draw_cells(
        title,
        f"A transformer against {len(RIVALS)} simple formulas on 50 assets. {source}",
        rows,
    )


def draw_each_asset(
    assets: pd.DataFrame, tests: pd.DataFrame, rival: str, name: str
) -> Figure:
    """The gap to one formula on every asset, and the average with its interval.

    ``assets`` and ``tests`` are the ``assets.csv`` and ``tests.csv`` of a run of
    ``many_assets``, and ``name`` is how the title calls the rival. Right of zero,
    the formula has the smaller error.
    """
    (data,) = tests["data"].unique()
    source = {"simulated": "Simulated data", "volare": "VOLARE data"}[data]
    chosen = assets[assets["rival"] == rival].set_index("horizon")["difference"]
    deciding = tests[
        (tests["scope"] == EVERYTHING)
        & (tests["rival"] == rival)
        & (tests["loss"] == "qlike")
        & (tests["period"] == "all")
    ].set_index("horizon")
    first = chosen.loc[[HORIZONS[0]]]
    figure = Figure(figsize=(WIDTH + 2 * MARGIN, 5.2))
    _headline(
        figure,
        f"The AI model had larger errors on {(first > 0).sum()} of {len(first)} assets",
        f"Against the best formula, {name}, {_days(HORIZONS[0])} ahead. {source}",
    )
    axes = figure.add_axes((0.15, 0.2, 0.82, 0.62))
    for row, horizon in enumerate(HORIZONS):
        gaps = np.sort(chosen.loc[horizon].to_numpy())
        colors = np.where(gaps > 0, FORMULA, NETWORK)
        ring = {"edgecolor": "white", "linewidth": 0.8}
        axes.scatter(gaps, row + _pile(gaps), s=42, c=colors, zorder=3, **ring)
        mean = deciding.loc[horizon]
        axes.plot([mean["ci_low"], mean["ci_high"]], [row + 0.3] * 2, color=INK, lw=2)
        axes.plot(mean["difference"], row + 0.3, "D", color=INK, markersize=8)
    axes.set_ylim(len(HORIZONS) - 0.5, -0.72)
    axes.set_yticks(
        range(len(HORIZONS)), [f"{_days(h)}\nahead" for h in HORIZONS], fontsize=12
    )
    axes.axvline(0, color=FAINT, linewidth=1, zorder=1)
    axes.grid(axis="x", color=HAIRLINE, linewidth=0.8)
    axes.set_axisbelow(True)
    axes.xaxis.set_major_locator(MaxNLocator(nbins=5))
    axes.tick_params(length=0, labelsize=11, colors=FAINT)
    axes.tick_params(axis="y", labelsize=12, colors=INK)
    axes.spines[:].set_visible(False)
    axes.set_xlabel(
        "Error of the AI model minus that of the formula (QLIKE)",
        color=FAINT,
        fontsize=11,
    )
    text = {"fontsize": 11.5, "color": INK, "va": "center"}
    key = figure.add_axes((0.02, 0, 0.96, 0.075))
    key.set_xlim(0, 7)
    key.set_ylim(0, 1)
    key.axis("off")
    for x, color, words in (
        (0.1, FORMULA, "Formula better"),
        (1.8, NETWORK, "AI model better"),
    ):
        key.scatter(x, 0.5, s=42, c=color)
        key.text(x + 0.14, 0.5, words, **text)
    key.plot([3.6, 4.0], [0.5, 0.5], color=INK, lw=2)
    key.plot(3.8, 0.5, "D", color=INK, markersize=8)
    key.text(4.12, 0.5, "Average of the groups, 95% interval", **text)
    return figure


def _pile(values: np.ndarray, width: float = 0.004, step: float = 0.08) -> np.ndarray:
    """Move sorted dots that are closer than ``width`` up, so that none is hidden."""
    heights = np.zeros(len(values))
    for place, value in enumerate(values):
        near = np.abs(values[:place] - value) < width
        taken = set(np.round(heights[:place][near] / step).astype(int))
        heights[place] = -step * next(n for n in range(99) if -n not in taken)
    return heights


def _draw_cells(
    title: str, subtitle: str, rows: Mapping[str, tuple[str, str, Sequence[str]]]
) -> Figure:
    """A row of cells for each entry: its name, a detail and one answer per horizon.

    The first row is the one that decides, so its name is in bold.
    """
    given = [answer for *_, row in rows.values() for answer in row]
    figure, axes = _canvas(height=4.3)
    _headline(figure, title, subtitle)
    left, cell, gap = 2.42, 1.54, 0.04
    text = {"color": INK, "va": "center"}
    for column, horizon in enumerate(HORIZONS):
        middle = left + column * cell + (cell - gap) / 2
        words = f"{_days(horizon)} ahead"
        axes.text(middle, 3.3, words, fontsize=12, ha="center", **text)
    for number, (name, (heading, detail, answers)) in enumerate(rows.items()):
        y = 2.8 - 0.64 * number
        weight = "bold" if number == 0 else "normal"
        axes.text(0, y + 0.11, heading, fontsize=12, weight=weight, **text)
        axes.text(0, y - 0.12, detail, fontsize=11, **text | {"color": FAINT})
        for column, answer in enumerate(answers):
            words, color, ink = ANSWERS[answer]
            x = left + column * cell
            _block(axes, x, y, cell - gap, 0.6, color)
            axes.text(
                x + (cell - gap) / 2,
                y,
                words,
                fontsize=11.5,
                ha="center",
                gid=f"{name} {HORIZONS[column]}",
                **text | {"color": ink},
            )
    for x, (answer, (words, color, _)) in zip(
        (0, left, left + 2 * cell - 0.1), ANSWERS.items(), strict=True
    ):
        _block(axes, x, 0.1, 0.17, 0.17, color)
        axes.text(x + 0.25, 0.1, f"{words}: {given.count(answer)}", fontsize=12, **text)
    return figure


def _answers(pairs: pd.DataFrame) -> list[str]:
    """The answer at each horizon. A table with several assets is refused."""
    table = judge(pairs)
    (_,) = table["asset"].unique()
    return list(table.set_index("horizon")["answer"].loc[list(HORIZONS)])


def draw_forecast(seed: int = 38, shown: int = 200) -> Figure:
    """A simulated price and how far a model expects it to move, from two days.

    The model is HAR, fitted on the 1,000 days before the picture starts. The two
    days are those with the lowest and the highest forecast for the longest
    horizon, not two picked by eye. The seed was picked by eye, so that both
    bands are easy to see. No result comes from this picture.
    """
    train_days, longest = 1000, max(HORIZONS)
    (history,) = simulated_histories(1, train_days + shown, seed).values()
    model = HAR()
    model.fit(history.iloc[:train_days])
    forecasts = pd.DataFrame.from_dict(
        {
            day: {h: model.predict(history.iloc[: day + 1], h) for h in HORIZONS}
            for day in range(train_days, len(history) - longest)
        },
        orient="index",
    )
    close = history["close"].to_numpy()
    figure = Figure(figsize=(WIDTH + 2 * MARGIN, 4))
    axes = figure.add_axes((0.02, 0.08, 0.96, 0.7))
    axes.plot(range(train_days, len(close)), close[train_days:], color=INK, zorder=3)
    # The label of the calm day goes above its band, where the line leaves room.
    for day, words, place in (
        (
            forecasts[longest].idxmin(),
            "Calm weeks:\nnarrow band",
            {"xytext": (longest / 2, 8), "ha": "center", "va": "bottom"},
        ),
        (
            forecasts[longest].idxmax(),
            "Turbulent weeks:\nwide band",
            {"xytext": (-10, 0), "ha": "right", "va": "top"},
        ),
    ):
        days = np.arange(day, day + longest + 1)
        low, high = forecast_band(close[day], forecasts.loc[day])
        axes.fill_between(days, low, high, color=FORECAST, alpha=0.2, linewidth=0)
        axes.plot(days, low, days, high, color=FORECAST, linewidth=2)
        dot = {"markersize": 10, "markeredgecolor": "white", "markeredgewidth": 1.5}
        axes.plot(day, close[day], "o", color=FORECAST, zorder=4, **dot)
        axes.annotate(
            words,
            (day, high[-1]),
            textcoords="offset points",
            fontsize=12,
            color=INK,
            **place,
        )
    axes.set_xticks([])
    axes.set_yticks([])
    axes.spines[:].set_visible(False)
    axes.spines["bottom"].set(visible=True, color=HAIRLINE)
    axes.margins(x=0.01, y=0.04)
    axes.set_xlabel("time →", fontsize=12, color=FAINT, loc="right")
    _headline(
        figure,
        "How far will the price move?",
        f"Simulated price. Each band is a forecast of the next {longest} days, "
        "made at the dot",
    )
    return figure


def forecast_band(price: float, forecasts: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Two standard deviations around ``price``, from today to the longest horizon.

    ``forecasts`` holds the mean daily variance for each horizon. That mean times
    the horizon is the variance of the whole move. Between two horizons the
    variance grows in a straight line.
    """
    days = np.arange(max(forecasts.index) + 1)
    variance = np.interp(
        days, [0, *forecasts.index], [0, *(forecasts * forecasts.index)]
    )
    move = np.exp(2 * np.sqrt(variance))
    return price / move, price * move


def draw_race(split: WalkForward = EXPANDING, rounds: int = 4) -> Figure:
    """The first rounds of a walk-forward split, to scale.

    A model is fitted at the end of the gray days. Then it forecasts at the end
    of each day of the round, so the first day it is judged on is the next one.
    The colored days are those judged at one day ahead.
    """
    folds = split.folds(split.train_days - 1 + rounds * split.refit_every, 1)
    figure, axes = _canvas(height=3.75)
    _headline(
        figure,
        "Learn, forecast, move on",
        "Each model is judged only on days it has not seen",
    )
    left, gap = 0.95, 0.03
    scale = (WIDTH - left) / (folds[-1].stop + 1)
    text = {"fontsize": 12, "color": INK, "va": "center"}
    for number, fold in enumerate(folds):
        y = 2.65 - 0.46 * number
        first, fitted = split.first_day(fold.start), fold.start + 1
        x = left + fitted * scale
        axes.text(0, y, f"Round {number + 1}", **text)
        _block(
            axes, left + first * scale, y, (fitted - first) * scale - gap, 0.34, NEUTRAL
        )
        _block(axes, x, y, len(fold) * scale - gap, 0.34, FORECAST)
        words = f"learns from {fitted - first:,} days"
        axes.text((left + first * scale + x) / 2, y, words, ha="center", **text)
    axes.annotate(
        "",
        (WIDTH, 0.8),
        (left, 0.8),
        arrowprops={"arrowstyle": "->", "color": FAINT, "shrinkA": 0, "shrinkB": 0},
    )
    axes.text(left, 0.62, "time", **text | {"color": FAINT})
    _block(axes, 0, 0.1, 0.17, 0.17, NEUTRAL)
    axes.text(0.25, 0.1, "Past days", **text)
    _block(axes, 1.6, 0.1, 0.17, 0.17, FORECAST)
    axes.text(
        1.85, 0.1, f"The next {split.refit_every} days: forecast, then judged", **text
    )
    return figure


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
        axis.set_title(f"{_days(horizon)} ahead", color=INK, fontsize=11)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=4))
        axis.grid(axis="x", color=HAIRLINE, linewidth=0.8)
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


def _canvas(height: float) -> tuple[Figure, Axes]:
    """An empty figure whose coordinates are inches inside a margin."""
    figure = Figure(figsize=(WIDTH + 2 * MARGIN, height + 2 * MARGIN))
    axes = figure.add_axes((0, 0, 1, 1))
    axes.set_xlim(-MARGIN, WIDTH + MARGIN)
    axes.set_ylim(-MARGIN, height + MARGIN)
    axes.axis("off")
    return figure, axes


def _headline(figure: Figure, title: str, subtitle: str) -> None:
    width, height = figure.get_size_inches()
    left = MARGIN / width
    style = {"va": "center", "ha": "left"}
    figure.text(
        left, 1 - 0.35 / height, title, size=18, weight="bold", color=INK, **style
    )
    figure.text(left, 1 - 0.69 / height, subtitle, size=12, color=FAINT, **style)


def _block(
    axes: Axes, left: float, middle: float, width: float, height: float, color: str
) -> None:
    """A rounded rectangle of exactly this size, in inches."""
    radius = 0.04
    axes.add_patch(
        FancyBboxPatch(
            (left + radius, middle - height / 2 + radius),
            width - 2 * radius,
            height - 2 * radius,
            boxstyle=f"round,pad={radius}",
            facecolor=color,
            linewidth=0,
        )
    )


def _days(horizon: int) -> str:
    return "1 day" if horizon == 1 else f"{horizon} days"


def main(arguments: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m volforecast.figures",
        description="Draw every picture of the README and of the write-up.",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("results/bitcoin"),
        help="folder with the tables of the four runs",
    )
    parser.add_argument(
        "--many-assets",
        type=Path,
        default=Path("results/volare/expanding"),
        help="folder with the tables of the main run on many assets",
    )
    parser.add_argument("--out", type=Path, default=Path("docs/images"), help="folder")
    options = parser.parse_args(arguments)
    runs = {name: pd.read_csv(options.results / name / "pairs.csv") for name in RUNS}
    (asset,) = runs["expanding"]["asset"].unique()
    figures = {
        "answer": draw_answer(runs),
        "answer-on-50-assets": draw_many_assets(
            pd.read_csv(options.many_assets / "answers.csv")
        ),
        "error-on-each-asset": draw_each_asset(
            pd.read_csv(options.many_assets / "assets.csv"),
            pd.read_csv(options.many_assets / "tests.csv"),
            rival="har-log",
            name="HAR on logarithms",
        ),
        "transformer-against-others": draw_rivals(runs["expanding"], asset),
        "what-a-forecast-is": draw_forecast(),
        "how-the-race-works": draw_race(),
    }
    options.out.mkdir(parents=True, exist_ok=True)
    for name, figure in figures.items():
        path = options.out / f"{name}.png"
        figure.savefig(path, dpi=200, facecolor="white")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
