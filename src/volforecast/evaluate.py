"""Compare any set of models out of sample and write the results tables.

    uv run python -m volforecast.evaluate --models ewma har garch

runs the models over the walk-forward splits on simulated prices and writes
four files. With ``--data bitcoin`` it does so on the prices that
``volforecast.download`` fetches. The files are:

- ``forecasts.csv``: every forecast, with one set per seed of a network. It holds
  the realised variance of each day, so git ignores it.
- ``results.csv``: each model against the baseline, and the confidence sets.
- ``pairs.csv``: the Diebold-Mariano test of every pair of models.
- ``results.md``: the results to read.

Every row and every heading says which data they come from.

The neural models need PyTorch and take minutes, so they run only when named:

    uv run --group neural python -m volforecast.evaluate --models har lstm

The loss of a network on a day is the mean of the losses of its seeds, which is
what training it once gives on average. The mean of their forecasts would be
another model.

Training takes most of the time. To make the tables again without it, repeat the
command with ``--forecasts`` and the files saved before.

Runs that start on different days can only be compared on the days they share.
``--since`` makes the tables from the forecasts made on a day or later. They
cover all those days together, because the limit between calm and turbulent days
depends on the days of each run.
"""

import argparse
import importlib
import importlib.util
import itertools
import os
import shlex
from collections.abc import Callable, Mapping, Sequence
from datetime import date
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from volforecast.dm import diebold_mariano
from volforecast.download import SAMPLE_START, daily_prices, load_btcusd
from volforecast.losses import qlike, squared_error
from volforecast.mcs import model_confidence_set
from volforecast.models.ewma import EWMA
from volforecast.models.garch import GARCH
from volforecast.models.garch_scaled import ScaledGARCH
from volforecast.models.har import HAR
from volforecast.models.har_log import HARLog
from volforecast.models.har_qlike import HARQLIKE
from volforecast.realised import realised_variance
from volforecast.runs import Builders, check_run, forecast_days, make_run, read_run
from volforecast.simulate import simulate_market
from volforecast.splits import EXPANDING, EXPANDING_2000, ROLLING, ROLLING_2000
from volforecast.types import Forecaster, make_history

CLASSIC_MODELS: dict[str, Callable[[], Forecaster]] = {
    "ewma": EWMA,
    "har": HAR,
    "har-qlike": HARQLIKE,
    "har-log": HARLog,
    "garch": GARCH,
    "garch-scaled": ScaledGARCH,
}
NETWORKS = {
    "linear": ("neural", "LinearNetwork"),
    "lstm": ("neural", "LSTMNetwork"),
    "transformer": ("transformer", "TransformerNetwork"),
    "transformer-tuned": ("transformer", "TransformerNetwork"),
    "transformer-no-return": ("transformer", "TransformerNetwork"),
    "transformer-no-variance": ("transformer", "TransformerNetwork"),
}
"""Module and class of each network. PyTorch is imported when one is built."""

FEWER_INPUTS = {
    "transformer-no-return": ("log_variance",),
    "transformer-no-variance": ("scaled_return",),
}
"""What the ablations read of each day. Every other network reads all inputs."""

TUNED_SIZE = {"width": 16, "n_layers": 2}
"""The size that ``volforecast.sizes`` chose on the first 1,000 days of Bitcoin.
Every other transformer has the default size, which was set on simulated prices."""

AVERAGES = {"transformer+har-log": ("transformer", "har-log")}
"""A network and a formula whose forecasts are averaged. Nothing is trained."""

TRAINED = (*CLASSIC_MODELS, *NETWORKS)
MODELS = (*TRAINED, *AVERAGES)
"""Every name the command accepts. Those that train are first, the slowest last."""


def build_model(name: str, seed: int = 0) -> Forecaster:
    """Build a model by name. Only the networks use the seed."""
    if name in CLASSIC_MODELS:
        return CLASSIC_MODELS[name]()
    neural = importlib.import_module("volforecast.models.neural")
    module, class_name = NETWORKS[name]
    network = getattr(
        importlib.import_module(f"volforecast.models.{module}"), class_name
    )
    if name == "transformer-tuned":
        network = partial(network, **TUNED_SIZE)
    features = FEWER_INPUTS.get(name, neural.FEATURES)
    return neural.NeuralForecaster(network, seed, features)


def model_builders(names: Sequence[str], network_seeds: int) -> Builders:
    """One builder per model that trains, and one per seed for the networks."""
    return {
        (name, seed): partial(build_model, name, seed)
        for name in TRAINED
        if name in names
        for seed in range(network_seeds if name in NETWORKS else 1)
    }


SPLITS = {
    "expanding": EXPANDING,
    "rolling": ROLLING,
    "expanding-2000": EXPANDING_2000,
    "rolling-2000": ROLLING_2000,
}
LOSSES = {"qlike": qlike, "mse": squared_error}
PERIODS = ("all", "calm", "turbulent")

TURBULENT_WINDOW = 22
TURBULENT_SHARE = 0.25
"""A day is turbulent when its trailing month is among the quarter with the
highest variance. Chosen before any result existed."""

CONFIDENCE = 0.95
"""Level of the interval around each difference."""


def _day(day: pd.Timestamp) -> str:
    return f"{day.day} {day:%B %Y}"


DATA_NOTES = {
    "simulated": "**Simulated prices.** These numbers test the code. They say nothing "
    "about markets.",
    "bitcoin": "One-minute BTC/USD prices from the Bitstamp exchange, from "
    f"{_day(SAMPLE_START)} on. Up to 7 January 2025 they come from "
    '"Zielak (mczielinski), Bitcoin Historical Data, Kaggle", under '
    "[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), and after that "
    'from "Bitstamp BTC/USD minute data, '
    'github.com/ff137/bitstamp-btcusd-minute-data", under '
    "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This repository does "
    "not hold them. The variance of a day, from midnight to midnight UTC, comes from "
    "its 5-minute returns. This is one asset on one exchange, so it says nothing "
    "about other markets.",
}
"""What a reader must know about each kind of data, with its attribution."""

AFTER_THE_FIRST_ANSWER = ("har-log", "transformer-tuned", "transformer+har-log")
"""Models thought of after the first answer on Bitcoin, so exploratory there."""

SIMULATED_DEFAULTS = {"assets": 2, "days": 2500, "seed": 0}

RESULT_COLUMNS = (
    "data",
    "window",
    "asset",
    "first_day",
    "last_day",
    "horizon",
    "period",
    "loss",
    "model",
    "seeds",
    "warnings",
    "days",
    "mean_loss",
    "best_seed_loss",
    "worst_seed_loss",
    "difference",
    "ci_low",
    "ci_high",
    "dm_p_value",
    "mcs_max_p_value",
    "mcs_range_p_value",
)
PAIR_COLUMNS = (
    "data",
    "window",
    "asset",
    "first_day",
    "last_day",
    "horizon",
    "period",
    "loss",
    "model_a",
    "model_b",
    "days",
    "difference",
    "ci_low",
    "ci_high",
    "dm_p_value",
)


def simulated_histories(
    n_assets: int, n_days: int, seed: int
) -> dict[str, pd.DataFrame]:
    """Simulated assets with realised variance as the measure to forecast."""
    histories = {}
    for number in range(n_assets):
        market = simulate_market(n_days, seed + number)
        realised = (market.intraday_returns**2).sum(axis=1)
        histories[f"simulated-{seed + number}"] = make_history(market.prices, realised)
    return histories


def bitcoin_histories() -> dict[str, pd.DataFrame]:
    """BTC/USD with realised variance from 5-minute returns, downloaded if needed."""
    minutes = load_btcusd()[0][SAMPLE_START:]
    history = make_history(daily_prices(minutes), realised_variance(minutes, every=5))
    return {"BTC/USD": history}


def with_averages(run: pd.DataFrame, names: Sequence[str]) -> pd.DataFrame:
    """Add the averages among ``names`` to a run that holds both of their parts.

    Each seed of the network is averaged with the one forecast of the formula, so
    the average has as many seeds as the network. It trains nothing and has no
    warnings of its own.
    """
    keys = ["asset", "date", "horizon"]
    tables = [run]
    for name in names:
        if name in AVERAGES:
            network, formula = (run[run["model"] == part] for part in AVERAGES[name])
            pairs = network.merge(
                formula[[*keys, "forecast"]],
                on=keys,
                suffixes=("", "_formula"),
                validate="many_to_one",
            )
            mean = pairs[["forecast", "forecast_formula"]].mean(axis=1)
            average = pairs.assign(model=name, warnings=0, forecast=mean)
            tables.append(average[list(run.columns)])
    return check_run(pd.concat(tables, ignore_index=True))


def turbulent_days(history: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.Series:
    """Say which of ``dates`` are turbulent, judging by the month up to each one.

    The label of day t uses variance up to t, not the variance the models try to
    forecast. Splitting days by their outcome would reward a model that always
    forecasts high in the turbulent part and one that forecasts low in the calm
    part. Only the threshold comes from all of ``dates``, and no model sees it.
    """
    trailing = history["variance"].rolling(TURBULENT_WINDOW).mean().loc[dates]
    if trailing.isna().any():
        raise ValueError(f"every date needs {TURBULENT_WINDOW} days of history")
    return trailing > trailing.quantile(1 - TURBULENT_SHARE)


def compare(
    run: pd.DataFrame,
    turbulent: Mapping[str, pd.Series] | None,
    baseline: str = "har",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the results table and the table of pairs from one run.

    ``turbulent`` marks the turbulent days of each asset. Without it, the tables
    only cover all days together.

    In the results, ``difference`` is the mean loss minus that of ``baseline``:
    below zero, the model is better. ``dm_p_value`` tests that difference,
    ``ci_low`` and ``ci_high`` are its 95% interval, and the two last columns say
    at which level the model leaves each model confidence set. ``best_seed_loss``
    and ``worst_seed_loss`` are the lowest and the highest mean loss of a seed, and
    ``warnings`` adds up those of all seeds over the whole run.
    In the pairs, ``difference`` is the mean loss of model A minus that of B.

    Calm and turbulent days are not consecutive, and the tests need the days in
    order to deal with overlapping forecasts. So the tests run on the whole
    series with the loss of every other day set to zero for all models. The mean
    of that series is zero exactly when the models are equal in the period.
    """
    check_run(run)
    seeds = pd.MultiIndex.from_frame(run[["model", "seed"]].drop_duplicates())
    if baseline not in seeds.unique("model"):
        raise ValueError(f"the baseline {baseline} has no forecasts")
    all_results, all_pairs = [], []
    for keys, group in run.groupby(["data", "window", "asset", "horizon"]):
        labels = dict(zip(("data", "window", "asset", "horizon"), keys, strict=True))
        *_, asset, horizon = keys
        table = group.pivot_table(
            index="date", columns=["model", "seed"], values="forecast"
        )
        if set(table) != set(seeds) or table.isna().any(axis=None):
            raise ValueError("every model and seed must forecast on the same days")
        realised = group.groupby("date")["realised"].first()
        labels.update(first_day=table.index[0], last_day=table.index[-1])
        members = {"all": np.full(len(table), True)}
        if turbulent is not None:
            is_turbulent = turbulent[asset].loc[table.index].to_numpy(dtype=bool)
            members |= {"calm": ~is_turbulent, "turbulent": is_turbulent}
        for period, inside in members.items():
            if not inside.any():
                raise ValueError(f"{asset} has no {period} days")
        for loss_name, loss in LOSSES.items():
            seed_losses = pd.DataFrame(
                {key: loss(realised, table[key]) for key in table}, index=table.index
            ).rename_axis(columns=["model", "seed"])
            for period, inside in members.items():
                labels.update(period=period, loss=loss_name, days=int(inside.sum()))
                results, pairs = _test_period(seed_losses, inside, horizon, baseline)
                all_results.append(results.assign(**labels))
                all_pairs.append(pairs.assign(**labels))
    of_jobs = run.groupby(["asset", "model", "seed"])["warnings"].first()
    of_models = of_jobs.groupby(["asset", "model"]).sum().rename("warnings")
    results = pd.concat(all_results, ignore_index=True)
    results = results.join(of_models, on=["asset", "model"])
    pairs = pd.concat(all_pairs, ignore_index=True)
    # A model alone has no pairs and no difference, but the columns stay.
    return (
        results.reindex(columns=list(RESULT_COLUMNS)),
        pairs.reindex(columns=list(PAIR_COLUMNS)),
    )


def _test_period(
    seed_losses: pd.DataFrame, inside: np.ndarray, horizon: int, baseline: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per model, and one per pair, for the days marked in ``inside``.

    ``seed_losses`` has one column per model and seed, and one row per day.
    """
    masked = seed_losses.mul(inside, axis=0).T.groupby(level="model").mean().T
    of_seeds = seed_losses[inside].mean().groupby(level="model")
    results = pd.DataFrame(
        {
            "seeds": of_seeds.size(),
            "mean_loss": of_seeds.mean(),
            "best_seed_loss": of_seeds.min(),
            "worst_seed_loss": of_seeds.max(),
            "mcs_max_p_value": model_confidence_set(masked, horizon, statistic="max"),
            "mcs_range_p_value": model_confidence_set(
                masked, horizon, statistic="range"
            ),
        }
    )
    against_baseline = {
        model: _test_pair(masked[model], masked[baseline], inside, horizon)
        for model in masked
        if model != baseline
    }
    against_baseline[baseline] = {"difference": 0.0}
    results = results.join(pd.DataFrame.from_dict(against_baseline, orient="index"))
    pairs = [
        {"model_a": a, "model_b": b} | _test_pair(masked[a], masked[b], inside, horizon)
        for a, b in itertools.combinations(masked, 2)
    ]
    return results.reset_index(names="model"), pd.DataFrame(pairs)


def _test_pair(
    loss_a: pd.Series, loss_b: pd.Series, inside: np.ndarray, horizon: int
) -> dict[str, float]:
    """Test A against B when the losses outside the period are set to zero.

    The interval leaves out zero exactly when the p-value is below 5%. In a
    period, the standard error also counts the jumps between the difference and
    the zeros. The further the difference is from zero, the wider that makes
    the interval than it has to be.
    """
    test = diebold_mariano(loss_a, loss_b, horizon)
    # From the mean of the whole series to the mean of the days inside.
    scale = len(inside) / inside.sum()
    difference = scale * test.mean_difference
    quantile = stats.t.isf((1 - CONFIDENCE) / 2, test.degrees_of_freedom)
    margin = scale * quantile * test.standard_error
    return {
        "difference": difference,
        "ci_low": difference - margin,
        "ci_high": difference + margin,
        "dm_p_value": test.p_value,
    }


def to_markdown(results: pd.DataFrame, baseline: str, command: str) -> str:
    """Write the results as Markdown, one table per asset and loss."""
    (data,) = results["data"].unique()
    (window,) = results["window"].unique()
    of_assets = results.groupby(["model", "asset"])["warnings"].first()
    warned = of_assets.groupby("model").sum().loc[lambda count: count > 0]
    counts = [f"{count} from {model}" for model, count in warned.items()]
    first, last = results["first_day"].min(), results["last_day"].max()
    split = "turbulent" in set(results["period"])
    lines = [
        f"# Results on {data} data, {window} window",
        "",
        DATA_NOTES[data],
        "",
        *_exploratory_note(data, results["model"].unique()),
        f"Made with `{command}`.",
        "",
        f"The forecasts were made from {_day(first)} to {_day(last)}.",
        "",
        f"Each cell is the mean loss minus that of `{baseline}`, so below zero is "
        "better. For MSE it is a percentage of the baseline's loss. The p-value of "
        "a Diebold-Mariano test against the baseline is in brackets. It is not "
        "corrected for the number of tests in the tables. `pairs.csv` has the same "
        "test for every pair of models.",
        "",
        f"The {CONFIDENCE:.0%} interval is for the difference over all days. It "
        "covers the luck of the days, not the luck of the seeds.",
        "",
        "The loss of a network on a day is the mean of the losses of its seeds. "
        "The column of seeds shows the difference for the best seed and for the "
        "worst, over all days. It is empty for a model with one seed or none.",
        "",
    ]
    if split:
        lines += [
            f"Turbulent days are the {TURBULENT_SHARE:.0%} with the highest variance "
            "over the month up to the day of the forecast.",
            "",
        ]
    lines += [
        "The last column says whether the model is in the 90% model confidence set "
        "over all days, first with the statistic `max` and then with `range`. A "
        "very noisy model can keep a worse one in the first set. The second leaves "
        "out good models more often. At 22 days, or when losses are persistent, "
        "both leave out a good model more than 10% of the time: see "
        "`volforecast.mcs_simulation`.",
        "",
        f"Warnings in the whole run: {', '.join(counts) or 'none'}. A model warns "
        "when a fit stops before it has converged. Its forecasts are kept.",
        "",
    ]
    for (asset, loss), table in results.groupby(["asset", "loss"], sort=False):
        days = table.groupby("period")["days"].first()
        titles = [
            "Days ahead",
            "Model",
            f"All ({days['all']} days)",
            f"{CONFIDENCE:.0%} interval",
            "Best and worst seed",
            *(
                f"{name.capitalize()} ({days[name]} days)"
                for name in PERIODS[1:]
                if split
            ),
            "In the 90% set",
        ]
        lines += [
            f"## {asset}, {loss.upper()} ({data} data, {window} window)",
            "",
            f"| {' | '.join(titles)} |",
            "| --- " * len(titles) + "|",
        ]
        for (horizon, model), rows in table.groupby(["horizon", "model"]):
            by_period = rows.set_index("period")
            cells = _cells(by_period, loss, is_baseline=model == baseline)
            lines.append(f"| {horizon} | {model} | {' | '.join(cells)} |")
        lines.append("")
    return "\n".join(lines)


def _exploratory_note(data: str, models: Sequence[str]) -> list[str]:
    late = [f"`{name}`" for name in models if name in AFTER_THE_FIRST_ANSWER]
    if data != "bitcoin" or not late:
        return []
    return [
        f"**Exploratory: {', '.join(late)}.** Added when the first answer on these "
        "prices was already known. It does not change that answer.",
        "",
    ]


def _cells(by_period: pd.DataFrame, loss: str, is_baseline: bool) -> list[str]:
    """Every cell of a model but the first two. ``by_period`` has a row per period."""

    def show(value: float, row: pd.Series) -> str:
        if loss == "mse":
            return f"{value / (row['mean_loss'] - row['difference']):+.1%}"
        return f"{value:+.4f}"

    differences = {}
    for period, row in by_period.iterrows():
        p_value = row["dm_p_value"]
        shown = "<0.001" if p_value < 0.001 else f"{p_value:.3f}"
        differences[period] = f"{show(row['difference'], row)} ({shown})"
    everything = by_period.loc["all"]
    interval = " to ".join(
        show(everything[end], everything) for end in ("ci_low", "ci_high")
    )
    if is_baseline:
        differences = dict.fromkeys(differences, "baseline")
        interval = ""
    seeds = ""
    if everything["seeds"] > 1:
        baseline_loss = everything["mean_loss"] - everything["difference"]
        ends = everything[["best_seed_loss", "worst_seed_loss"]] - baseline_loss
        seeds = " to ".join(show(end, everything) for end in ends)
    in_sets = " / ".join(
        "yes" if everything[f"mcs_{statistic}_p_value"] >= 0.10 else "no"
        for statistic in ("max", "range")
    )
    return [differences.pop("all"), interval, seeds, *differences.values(), in_sets]


def main(arguments: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m volforecast.evaluate",
        description="Compare models out of sample and write the results tables.",
    )
    parser.add_argument(
        "--models", nargs="+", choices=MODELS, default=list(CLASSIC_MODELS)
    )
    parser.add_argument("--baseline", choices=MODELS, default="har")
    parser.add_argument(
        "--network-seeds", type=int, default=1, help="times each network is trained"
    )
    parser.add_argument("--data", choices=DATA_NOTES, default="simulated")
    parser.add_argument("--window", choices=SPLITS, default="expanding")
    parser.add_argument(
        "--since",
        type=date.fromisoformat,
        metavar="YYYY-MM-DD",
        help="judge only the forecasts made on this day or later, all days together",
    )
    only_simulated = parser.add_argument_group("simulated prices")
    for name, text in (
        ("assets", "simulated assets"),
        ("days", "days per asset"),
        ("seed", "of the first simulated asset"),
    ):
        default = SIMULATED_DEFAULTS[name]
        only_simulated.add_argument(
            f"--{name}", type=int, help=f"{text}, {default} by default"
        )
    parser.add_argument(
        "--processes",
        type=int,
        default=os.process_cpu_count() or 1,
        help="models and seeds run at the same time. It does not change the results",
    )
    parser.add_argument(
        "--forecasts",
        type=Path,
        nargs="+",
        metavar="FILE",
        help="use the forecasts in these files instead of running the models",
    )
    parser.add_argument(
        "--out", type=Path, help="folder, results/<data>/<window> by default"
    )
    options = parser.parse_args(arguments)
    for name, default in SIMULATED_DEFAULTS.items():
        if options.data == "simulated":
            if getattr(options, name) is None:
                setattr(options, name, default)
        elif getattr(options, name) is not None:
            parser.error(f"--{name} is only for simulated prices")
    if options.baseline not in options.models:
        parser.error(f"add the baseline {options.baseline} to --models")
    for name in AVERAGES.keys() & set(options.models):
        if not set(AVERAGES[name]) <= set(options.models):
            parser.error(f"add {' and '.join(AVERAGES[name])} to --models for {name}")
    for name in ("assets", "network_seeds", "processes"):
        value = getattr(options, name)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be one or more")
    has_networks = not NETWORKS.keys().isdisjoint(options.models)
    if has_networks and not options.forecasts:
        if importlib.util.find_spec("torch") is None:
            parser.error("the neural models need PyTorch: use uv run --group neural")

    if options.data == "simulated":
        histories = simulated_histories(options.assets, options.days, options.seed)
    else:
        histories = bitcoin_histories()
    splits = SPLITS[options.window]
    if options.since:
        for asset, history in histories.items():
            days = forecast_days(history, splits)
            if pd.Timestamp(options.since) not in days:
                parser.error(
                    f"--since must be a day with a forecast: {asset} has them from "
                    f"{days[0].date()} to {days[-1].date()}"
                )
    builders = model_builders(options.models, options.network_seeds)
    of_run = {"data": options.data, "window": options.window}
    if options.forecasts:
        run = read_run(options.forecasts, histories, list(builders), splits, **of_run)
    else:
        run = make_run(histories, builders, splits, options.processes, **of_run)

    # The tables since a day have a folder of their own, so that they do not
    # replace those of the whole run.
    since = f"-since-{options.since}" if options.since else ""
    out = options.out or Path("results", options.data, options.window + since)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("results.csv", "pairs.csv", "results.md"):
        # Left from an earlier run, they would not belong to these forecasts.
        (out / name).unlink(missing_ok=True)
    if not options.forecasts:
        # Saved before the tests, which refuse a sample that is too short for them.
        run.to_csv(out / "forecasts.csv", index=False)
    run = with_averages(run, options.models)

    if options.since:
        run = run[run["date"] >= pd.Timestamp(options.since)]
        turbulent = None
    else:
        turbulent = {
            asset: turbulent_days(history, forecast_days(history, splits))
            for asset, history in histories.items()
        }
    results, pairs = compare(run, turbulent, options.baseline)
    results.to_csv(out / "results.csv", index=False)
    pairs.to_csv(out / "pairs.csv", index=False)
    command = _command_to_repeat(options, has_networks)
    report = to_markdown(results, options.baseline, command)
    (out / "results.md").write_text(report, encoding="utf-8")
    print(f"{options.data} data: wrote {out}/results.md")


def _command_to_repeat(options: argparse.Namespace, has_networks: bool) -> str:
    """The command with every option that changes the numbers, defaults included.

    The files and the number of processes do not change them, and a path could
    put a local folder in a file meant to be shared.
    """
    group = ["--group", "neural"] if has_networks else []
    command = ["uv", "run", *group, "python", "-m", "volforecast.evaluate"]
    for name, value in vars(options).items():
        if name not in ("out", "forecasts", "processes") and value is not None:
            values = value if isinstance(value, list) else [value]
            command += [f"--{name.replace('_', '-')}", *map(str, values)]
    return shlex.join(command)


if __name__ == "__main__":
    main()
