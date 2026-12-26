"""Compare any set of models out of sample and write the results tables.

    uv run python -m volforecast.evaluate --models ewma har garch

runs the models over the walk-forward splits on simulated prices and writes
four files:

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
"""

import argparse
import importlib
import importlib.util
import itertools
import os
import shlex
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from volforecast.dm import diebold_mariano
from volforecast.losses import qlike, squared_error
from volforecast.mcs import model_confidence_set
from volforecast.models.ewma import EWMA
from volforecast.models.garch import GARCH
from volforecast.models.garch_scaled import ScaledGARCH
from volforecast.models.har import HAR
from volforecast.models.har_qlike import HARQLIKE
from volforecast.runs import Builders, check_run, make_run, read_run
from volforecast.simulate import simulate_market
from volforecast.splits import EXPANDING, ROLLING
from volforecast.types import Forecaster, make_history

CLASSIC_MODELS: dict[str, Callable[[], Forecaster]] = {
    "ewma": EWMA,
    "har": HAR,
    "har-qlike": HARQLIKE,
    "garch": GARCH,
    "garch-scaled": ScaledGARCH,
}
NETWORKS = {
    "linear": ("neural", "LinearNetwork"),
    "lstm": ("neural", "LSTMNetwork"),
    "transformer": ("transformer", "TransformerNetwork"),
    "transformer-no-return": ("transformer", "TransformerNetwork"),
    "transformer-no-variance": ("transformer", "TransformerNetwork"),
}
"""Module and class of each network. PyTorch is imported when one is built."""

FEWER_INPUTS = {
    "transformer-no-return": ("log_variance",),
    "transformer-no-variance": ("scaled_return",),
}
"""What the ablations read of each day. Every other network reads all inputs."""

MODELS = (*CLASSIC_MODELS, *NETWORKS)
"""Every name the command accepts, the slowest to train last."""


def build_model(name: str, seed: int = 0) -> Forecaster:
    """Build a model by name. Only the networks use the seed."""
    if name in CLASSIC_MODELS:
        return CLASSIC_MODELS[name]()
    neural = importlib.import_module("volforecast.models.neural")
    module, network = NETWORKS[name]
    found = importlib.import_module(f"volforecast.models.{module}")
    features = FEWER_INPUTS.get(name, neural.FEATURES)
    return neural.NeuralForecaster(getattr(found, network), seed, features)


def model_builders(names: Sequence[str], network_seeds: int) -> Builders:
    """One builder per model, and one per seed for the networks."""
    return {
        (name, seed): partial(build_model, name, seed)
        for name in MODELS
        if name in names
        for seed in range(network_seeds if name in NETWORKS else 1)
    }


SPLITS = {"expanding": EXPANDING, "rolling": ROLLING}
LOSSES = {"qlike": qlike, "mse": squared_error}
PERIODS = ("all", "calm", "turbulent")

TURBULENT_WINDOW = 22
TURBULENT_SHARE = 0.25
"""A day is turbulent when its trailing month is among the quarter with the
highest variance. Chosen before any result existed."""

CONFIDENCE = 0.95
"""Level of the interval around each difference."""

RESULT_COLUMNS = (
    "data",
    "window",
    "asset",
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
    run: pd.DataFrame, turbulent: Mapping[str, pd.Series], baseline: str = "har"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the results table and the table of pairs from one run.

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
        is_turbulent = turbulent[asset].loc[table.index].to_numpy(dtype=bool)
        everything = np.full(len(table), True)
        members = dict(
            zip(PERIODS, (everything, ~is_turbulent, is_turbulent), strict=True)
        )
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
    return results[list(RESULT_COLUMNS)], pairs[list(PAIR_COLUMNS)]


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
    lines = [f"# Results on {data} data, {window} window", ""]
    if data == "simulated":
        lines += [
            "**Simulated prices.** These numbers test the code. They say nothing "
            "about markets.",
            "",
        ]
    lines += [
        f"Made with `{command}`.",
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
        f"Turbulent days are the {TURBULENT_SHARE:.0%} with the highest variance "
        "over the month up to the day of the forecast.",
        "",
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
            f"Calm ({days['calm']} days)",
            f"Turbulent ({days['turbulent']} days)",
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
        differences = dict.fromkeys(PERIODS, "baseline")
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
    return [
        differences["all"],
        interval,
        seeds,
        differences["calm"],
        differences["turbulent"],
        in_sets,
    ]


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
    parser.add_argument("--data", choices=["simulated"], default="simulated")
    parser.add_argument("--window", choices=SPLITS, default="expanding")
    parser.add_argument("--assets", type=int, default=2, help="simulated assets")
    parser.add_argument("--days", type=int, default=2500, help="days per asset")
    parser.add_argument(
        "--seed", type=int, default=0, help="of the first simulated asset"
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
    parser.add_argument("--out", type=Path, default=Path("results/simulated"))
    options = parser.parse_args(arguments)
    if options.baseline not in options.models:
        parser.error(f"add the baseline {options.baseline} to --models")
    for name in ("assets", "network_seeds", "processes"):
        if getattr(options, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be one or more")
    has_networks = not NETWORKS.keys().isdisjoint(options.models)
    if has_networks and not options.forecasts:
        if importlib.util.find_spec("torch") is None:
            parser.error("the neural models need PyTorch: use uv run --group neural")

    histories = simulated_histories(options.assets, options.days, options.seed)
    builders = model_builders(options.models, options.network_seeds)
    of_run = {"data": options.data, "window": options.window}
    splits = SPLITS[options.window]
    if options.forecasts:
        run = read_run(options.forecasts, histories, list(builders), splits, **of_run)
    else:
        run = make_run(histories, builders, splits, options.processes, **of_run)

    options.out.mkdir(parents=True, exist_ok=True)
    for name in ("results.csv", "pairs.csv", "results.md"):
        # Left from an earlier run, they would not belong to these forecasts.
        (options.out / name).unlink(missing_ok=True)
    if not options.forecasts:
        # Saved before the tests, which refuse a sample that is too short for them.
        run.to_csv(options.out / "forecasts.csv", index=False)

    turbulent = {
        asset: turbulent_days(
            histories[asset], pd.DatetimeIndex(forecasts["date"].unique())
        )
        for asset, forecasts in run.groupby("asset")
    }
    results, pairs = compare(run, turbulent, options.baseline)
    results.to_csv(options.out / "results.csv", index=False)
    pairs.to_csv(options.out / "pairs.csv", index=False)
    command = _command_to_repeat(options, has_networks)
    report = to_markdown(results, options.baseline, command)
    (options.out / "results.md").write_text(report, encoding="utf-8")
    print(f"{options.data} data: wrote {options.out}/results.md")


def _command_to_repeat(options: argparse.Namespace, has_networks: bool) -> str:
    """The command with every option that changes the numbers, defaults included.

    The files and the number of processes do not change them, and a path could
    put a local folder in a file meant to be shared.
    """
    group = ["--group", "neural"] if has_networks else []
    command = ["uv", "run", *group, "python", "-m", "volforecast.evaluate"]
    for name, value in vars(options).items():
        if name not in ("out", "forecasts", "processes"):
            values = value if isinstance(value, list) else [value]
            command += [f"--{name.replace('_', '-')}", *map(str, values)]
    return shlex.join(command)


if __name__ == "__main__":
    main()
