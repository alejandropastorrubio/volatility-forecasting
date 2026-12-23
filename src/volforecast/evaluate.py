"""Compare any set of models out of sample and write the results table.

    uv run python -m volforecast.evaluate --models ewma har garch

runs the models over the walk-forward splits on simulated prices and writes
three files: the forecasts, the results as CSV and the results as Markdown.
Every row and every heading says which data they come from.

The neural models need PyTorch and take minutes, so they run only when named:

    uv run --group neural python -m volforecast.evaluate --models har lstm
"""

import argparse
import importlib
import importlib.util
import shlex
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from volforecast.dm import diebold_mariano
from volforecast.losses import qlike, squared_error
from volforecast.mcs import model_confidence_set
from volforecast.models.ewma import EWMA
from volforecast.models.garch import GARCH
from volforecast.models.har import HAR
from volforecast.simulate import simulate_market
from volforecast.splits import EXPANDING, ROLLING
from volforecast.types import Forecaster, check_forecasts, make_history
from volforecast.walkforward import walk_forward

NETWORKS = {
    "linear": ("neural", "LinearNetwork"),
    "lstm": ("neural", "LSTMNetwork"),
    "transformer": ("transformer", "TransformerNetwork"),
}
"""Module and class of each network. PyTorch is imported when one is built."""


def _neural(name: str) -> Callable[[], Forecaster]:
    def build() -> Forecaster:
        neural = importlib.import_module("volforecast.models.neural")
        module, network = NETWORKS[name]
        found = importlib.import_module(f"volforecast.models.{module}")
        return neural.NeuralForecaster(getattr(found, network), seed=0)

    return build


CLASSIC_MODELS = {"ewma": EWMA, "har": HAR, "garch": GARCH}
MODELS: dict[str, Callable[[], Forecaster]] = {
    **CLASSIC_MODELS,
    **{name: _neural(name) for name in NETWORKS},
}
SPLITS = {"expanding": EXPANDING, "rolling": ROLLING}
LOSSES = {"qlike": qlike, "mse": squared_error}
PERIODS = ("all", "calm", "turbulent")

TURBULENT_WINDOW = 22
TURBULENT_SHARE = 0.25
"""A day is turbulent when its trailing month is among the quarter with the
highest variance. Chosen before any result existed."""

RESULT_COLUMNS = (
    "data",
    "asset",
    "horizon",
    "period",
    "loss",
    "model",
    "days",
    "mean_loss",
    "difference",
    "dm_p_value",
    "mcs_p_value",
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
    forecasts: pd.DataFrame,
    turbulent: Mapping[str, pd.Series],
    data: str,
    baseline: str = "har",
) -> pd.DataFrame:
    """Build the results table from a forecast table.

    ``difference`` is the mean loss minus that of ``baseline``: below zero, the
    model is better. ``dm_p_value`` tests that difference and ``mcs_p_value``
    says at which level the model leaves the model confidence set.

    Calm and turbulent days are not consecutive, and both tests need the days in
    order to deal with overlapping forecasts. So the tests run on the whole
    series with the loss of every other day set to zero for all models. The mean
    of that series is zero exactly when the models are equal in the period.
    """
    check_forecasts(forecasts)
    models = set(forecasts["model"])
    if baseline not in models:
        raise ValueError(f"the baseline {baseline} has no forecasts")
    rows = []
    for (asset, horizon), group in forecasts.groupby(["asset", "horizon"]):
        table = group.pivot_table(index="date", columns="model", values="forecast")
        if set(table) != models or table.isna().any(axis=None):
            raise ValueError("every model must forecast on the same days")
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
            losses = pd.DataFrame(
                {model: loss(realised, table[model]) for model in table},
                index=table.index,
            )
            for period, inside in members.items():
                tests = _test_period(losses, inside, horizon, baseline)
                rows.append(
                    tests.assign(
                        data=data,
                        asset=asset,
                        horizon=horizon,
                        period=period,
                        loss=loss_name,
                    )
                )
    results = pd.concat(rows).reset_index(names="model")
    return results.loc[:, list(RESULT_COLUMNS)]


def _test_period(
    losses: pd.DataFrame, inside: np.ndarray, horizon: int, baseline: str
) -> pd.DataFrame:
    """One row per model for the days marked in ``inside``."""
    mean_loss = losses[inside].mean()
    masked = losses.mul(inside, axis=0)
    p_values = {
        model: diebold_mariano(masked[model], masked[baseline], horizon).p_value
        for model in losses
        if model != baseline
    }
    return pd.DataFrame(
        {
            "days": int(inside.sum()),
            "mean_loss": mean_loss,
            "difference": mean_loss - mean_loss[baseline],
            "dm_p_value": pd.Series(p_values, dtype=float),
            "mcs_p_value": model_confidence_set(masked, horizon),
        },
        index=losses.columns,
    )


def to_markdown(results: pd.DataFrame, baseline: str, command: str) -> str:
    """Write the results as Markdown, one table per asset and loss."""
    (data,) = results["data"].unique()
    lines = [f"# Results on {data} data", ""]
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
        "corrected for the number of tests in the tables.",
        "",
        f"Turbulent days are the {TURBULENT_SHARE:.0%} with the highest variance "
        "over the month up to the day of the forecast. The last column says whether "
        "the model is in the 90% model confidence set over all days. That set leaves "
        "out a good model more than 10% of the time at 22 days or when losses are "
        "persistent: see `volforecast.mcs_simulation`.",
        "",
    ]
    for (asset, loss), table in results.groupby(["asset", "loss"], sort=False):
        days = table.groupby("period")["days"].first()
        lines += [
            f"## {asset}, {loss.upper()} ({data} data)",
            "",
            "| Days ahead | Model "
            + "".join(f"| {period} ({days[period]} days) " for period in PERIODS)
            + "| In the 90% set |",
            "| --- " * (len(PERIODS) + 3) + "|",
        ]
        for (horizon, model), rows in table.groupby(["horizon", "model"]):
            by_period = rows.set_index("period")
            cells = [_cell(by_period.loc[period], loss) for period in PERIODS]
            if model == baseline:
                cells = ["baseline"] * len(PERIODS)
            in_set = "yes" if by_period.loc["all", "mcs_p_value"] >= 0.10 else "no"
            lines.append(f"| {horizon} | {model} | {' | '.join(cells)} | {in_set} |")
        lines.append("")
    return "\n".join(lines)


def _cell(row: pd.Series, loss: str) -> str:
    if loss == "mse":
        baseline_loss = row["mean_loss"] - row["difference"]
        value = f"{row['difference'] / baseline_loss:+.1%}"
    else:
        value = f"{row['difference']:+.4f}"
    p_value = row["dm_p_value"]
    return f"{value} ({'<0.001' if p_value < 0.001 else f'{p_value:.3f}'})"


def main(arguments: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m volforecast.evaluate",
        description="Compare models out of sample and write the results table.",
    )
    parser.add_argument(
        "--models", nargs="+", choices=MODELS, default=list(CLASSIC_MODELS)
    )
    parser.add_argument("--baseline", choices=MODELS, default="har")
    parser.add_argument("--data", choices=["simulated"], default="simulated")
    parser.add_argument("--window", choices=SPLITS, default="expanding")
    parser.add_argument("--assets", type=int, default=2, help="simulated assets")
    parser.add_argument("--days", type=int, default=2500, help="days per asset")
    parser.add_argument("--seed", type=int, default=0, help="of the first asset")
    parser.add_argument("--out", type=Path, default=Path("results/simulated"))
    options = parser.parse_args(arguments)
    if options.baseline not in options.models:
        parser.error(f"add the baseline {options.baseline} to --models")

    needs_torch = not NETWORKS.keys().isdisjoint(options.models)
    if needs_torch and importlib.util.find_spec("torch") is None:
        parser.error("the neural models need PyTorch: use uv run --group neural")
    if options.assets < 1:
        parser.error("--assets must be one or more")

    histories = simulated_histories(options.assets, options.days, options.seed)
    models = {name: MODELS[name] for name in options.models}
    splits = SPLITS[options.window]
    forecasts = pd.concat(
        [walk_forward(asset, h, models, splits) for asset, h in histories.items()],
        ignore_index=True,
    )
    # Saved before the tests, which refuse a sample that is too short for them.
    options.out.mkdir(parents=True, exist_ok=True)
    for name in ("results.csv", "results.md"):
        # Left from an earlier run, they would not belong to these forecasts.
        (options.out / name).unlink(missing_ok=True)
    forecasts.assign(data=options.data).to_csv(
        options.out / "forecasts.csv", index=False
    )

    dates = pd.DatetimeIndex(forecasts["date"].unique())
    turbulent = {asset: turbulent_days(h, dates) for asset, h in histories.items()}
    results = compare(forecasts, turbulent, options.data, options.baseline)

    # Every option that changes the numbers, defaults included. The output folder
    # does not, and it could put a local path in a file meant to be shared.
    kept = {name: v for name, v in vars(options).items() if name != "out"}
    group = ["--group", "neural"] if needs_torch else []
    command = ["uv", "run", *group, "python", "-m", "volforecast.evaluate"]
    for name, value in kept.items():
        values = value if isinstance(value, list) else [value]
        command += [f"--{name}", *map(str, values)]
    results.to_csv(options.out / "results.csv", index=False)
    report = to_markdown(results, options.baseline, shlex.join(command))
    (options.out / "results.md").write_text(report, encoding="utf-8")
    print(f"{options.data} data: wrote {options.out}/results.md")


if __name__ == "__main__":
    main()
