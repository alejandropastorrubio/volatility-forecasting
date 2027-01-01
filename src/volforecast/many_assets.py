"""Run the comparison of ``docs/protocol-many-assets.md`` and write its tables.

    uv run --group neural python -m volforecast.many_assets --data volare

forecasts 50 assets with every model of the protocol, applies its rule and writes
to ``results/volare/expanding``:

- ``forecasts/``: one file per model, seed and asset or group. They hold the
  realised variance of each day, so git ignores them.
- ``answers.csv``: the answer of the rule, for each scope and horizon.
- ``tests.csv``: the transformer against every other model, in each scope.
- ``models.csv``: the mean loss of every model and of its seeds, and the
  confidence sets.
- ``assets.csv``: the same tests, asset by asset.
- ``results.md``: the results to read.

A scope is what the losses are averaged over: every group with the same weight,
which is the one that decides, one group, or every asset with the same weight.

Without ``--data volare`` it runs on a few simulated assets. They test the code
and say nothing about markets.

Training takes most of the time. Each file of forecasts is saved as soon as it is
ready. ``--keep`` uses the ones already there and runs only what is missing. Do
not use it after changing a model: the files do not say which code made them.
Without it, the command refuses to start where there are some.
"""

import argparse
import importlib
import os
import shlex
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from itertools import islice
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from volforecast.evaluate import (
    CLASSIC_MODELS,
    LOSSES,
    NETWORKS,
    PERIODS,
    simulated_histories,
    turbulent_days,
)
from volforecast.mcs import model_confidence_set
from volforecast.models.har_pooled import PooledHARLog
from volforecast.panel import (
    RIVALS,
    against_rivals,
    decide,
    false_discovery,
    headline,
    mean_over_group,
    mean_over_groups,
)
from volforecast.runs import count_warnings, forecast_days, one_thread_per_process
from volforecast.splits import EXPANDING_YEARLY, ROLLING_YEARLY, WalkForward
from volforecast.targets import forward_mean_variance
from volforecast.types import HORIZONS, GroupForecaster
from volforecast.verdict import CHALLENGER, holm
from volforecast.volare import find_spikes, load_volare
from volforecast.walkforward import walk_forward, walk_forward_group

Groups = Mapping[str, Mapping[str, pd.DataFrame]]
"""The history of each asset, by group."""

SPLITS = {"expanding": EXPANDING_YEARLY, "rolling": ROLLING_YEARLY}
OF_ONE_ASSET = tuple(name for name in RIVALS if name != "har-log-pooled")
OTHER_NETWORKS = ("linear", "lstm")
MODELS = (*RIVALS, *OTHER_NETWORKS, CHALLENGER)
INSIDE = "days inside"
"""A column next to the models that marks the days of a period."""

EVERYTHING, EVERY_ASSET = "all groups", "all assets"
SIMULATED_GROUPS = {"stocks": 3, "futures": 2, "forex": 2}


def volare_groups() -> Groups:
    """The 50 assets, without the days whose variance has a price that was wrong."""
    histories, reports = load_volare()
    groups = {}
    for name, report in reports.items():
        groups[name] = {}
        for asset in report.assets.index:
            history = histories[asset]
            spikes = find_spikes(history)
            broken = spikes.loc[spikes["in_variance"], "date"]
            groups[name][asset] = history.drop(broken)
    return groups


def simulated_groups(n_days: int = 1700) -> Groups:
    histories = simulated_histories(sum(SIMULATED_GROUPS.values()), n_days, seed=0)
    names = iter(histories)
    return {
        group: {name: histories[name] for name in islice(names, size)}
        for group, size in SIMULATED_GROUPS.items()
    }


def group_builder(name: str, seed: int = 0) -> Callable[[], GroupForecaster]:
    """What builds a model that learns from a group. Only the networks use the seed."""
    if name == "har-log-pooled":
        return PooledHARLog
    return partial(_build_network, *NETWORKS[name], seed)


def _build_network(module: str, network: str, seed: int) -> GroupForecaster:
    """Import PyTorch only here, in the process that trains."""
    found = importlib.import_module(f"volforecast.models.{module}")
    pooled = importlib.import_module("volforecast.models.pooled")
    return pooled.PooledForecaster(getattr(found, network), seed)


def make_forecasts(
    groups: Groups,
    splits: WalkForward,
    network_seeds: int,
    folder: Path,
    processes: int,
    keep: bool = False,
) -> None:
    """Save one file per model, seed and asset or group.

    The jobs that take longest start first. A long one that started last would
    leave the other processes idle.
    """
    jobs = {}
    by_size = sorted(groups, key=lambda name: len(groups[name]), reverse=True)
    for name in reversed(MODELS):
        for group in by_size:
            if name in OF_ONE_ASSET:
                build = {name: CLASSIC_MODELS[name]}
                for asset, history in groups[group].items():
                    job = (walk_forward, asset, history, build, splits)
                    jobs[_file(folder, name, 0, asset)] = job
                continue
            for seed in range(network_seeds if name in NETWORKS else 1):
                build = {name: group_builder(name, seed)}
                job = (walk_forward_group, groups[group], build, splits)
                jobs[_file(folder, name, seed, group)] = job
    if keep:
        jobs = {path: job for path, job in jobs.items() if not path.exists()}
    elif any(folder.glob("*.csv.gz")):
        raise FileExistsError(
            f"{folder} has forecasts of an earlier run, which can take hours to "
            "repeat. Delete it to start again, or use --keep"
        )
    folder.mkdir(parents=True, exist_ok=True)
    context = get_context("spawn")
    with one_thread_per_process(), ProcessPoolExecutor(processes, context) as pool:
        futures = {
            pool.submit(count_warnings, *job): path for path, job in jobs.items()
        }
        try:
            for done, future in enumerate(as_completed(futures), start=1):
                table, messages = future.result()
                path = futures[future]
                # Under another name first, so a file with this one is complete.
                unfinished = path.with_name("unfinished.gz")
                table.assign(warnings=len(messages)).to_csv(unfinished, index=False)
                unfinished.rename(path)
                warned = f", {len(messages)} warnings" if messages else ""
                name = path.name.removesuffix(".csv.gz")
                print(f"{done} of {len(jobs)}: {name}{warned}", flush=True)
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise


def _file(folder: Path, model: str, seed: int, trained_on: str) -> Path:
    return folder / f"{model}-seed-{seed}-{trained_on}.csv.gz"


def read_forecasts(
    groups: Groups, splits: WalkForward, network_seeds: int, folder: Path
) -> tuple[dict[str, dict[int, pd.DataFrame]], pd.Series]:
    """Read the files back, checked, and count the warnings of each model.

    The result has one table per asset and horizon: a row per day, the realised
    variance and one column per model and seed.
    """
    tables: dict[str, dict[int, pd.DataFrame]] = {}
    warned = dict.fromkeys(MODELS, 0)
    for group, histories in groups.items():
        columns = {asset: {} for asset in histories}
        for name in MODELS:
            alone = name in OF_ONE_ASSET
            for seed in range(network_seeds if name in NETWORKS else 1):
                for trained_on in histories if alone else [group]:
                    path = _file(folder, name, seed, trained_on)
                    table = pd.read_csv(path, parse_dates=["date"])
                    if set(table["model"]) != {name}:
                        raise ValueError(f"{path} has forecasts of another model")
                    warned[name] += int(table["warnings"].iloc[0])
                    for asset, rows in table.groupby("asset"):
                        columns[asset][name, seed] = rows.set_index(["horizon", "date"])
        for asset, history in histories.items():
            days = forecast_days(history, splits)
            tables[asset] = {}
            for horizon in HORIZONS:
                target = forward_mean_variance(history["variance"], horizon).loc[days]
                tables[asset][horizon] = _join(asset, columns[asset], horizon, target)
    return tables, pd.Series(warned)


def _join(
    asset: str,
    columns: Mapping[tuple[str, int], pd.DataFrame],
    horizon: int,
    target: pd.Series,
) -> pd.DataFrame:
    table = {}
    for key, rows in columns.items():
        of_horizon = rows.loc[horizon]
        if not of_horizon.index.equals(target.index):
            raise ValueError(f"{key} did not forecast {asset} on every day, or others")
        if not np.allclose(of_horizon["realised"], target, rtol=1e-9, atol=0):
            raise ValueError(f"{key} was judged on other values of {asset}")
        table[key] = of_horizon["forecast"]
    table["realised", 0] = target
    return pd.DataFrame(table).rename_axis(columns=["model", "seed"])


def losses_of(table: pd.DataFrame, loss: str, inside: pd.Series) -> pd.DataFrame:
    """The loss of each model and seed on the days inside a period, else zero.

    MSE is divided by the squared mean of the realised variance, a number of the
    asset and not of any model, so that assets of different levels can be averaged.
    """
    realised = table["realised", 0]
    scale = realised.mean() ** 2 if loss == "mse" else 1.0
    losses = {
        key: LOSSES[loss](realised, table[key]) / scale * inside
        for key in table
        if key[0] != "realised"
    }
    losses[INSIDE, 0] = inside.astype(float)
    return pd.DataFrame(losses).rename_axis(columns=["model", "seed"])


def scopes_of(groups: Groups, losses: Mapping[str, pd.DataFrame]) -> dict:
    """The daily mean loss in each scope. The first one decides."""
    of_groups = {
        name: mean_over_group({asset: losses[asset] for asset in histories})
        for name, histories in groups.items()
    }
    return {
        EVERYTHING: mean_over_groups(of_groups),
        **of_groups,
        EVERY_ASSET: mean_over_group(losses),
    }


def challenge(daily: pd.DataFrame, horizon: int, rivals: Sequence[str]):
    """The tests of the transformer, per day inside the period.

    Outside it every loss is zero, as in ``evaluate``, so the test keeps the days in
    order. Dividing by the share of days inside turns the mean of the whole series
    into the mean of the period.
    """
    of_models = daily.T.groupby(level="model").mean().T
    tests = against_rivals(of_models, horizon, rivals)
    tests[["difference", "ci_low", "ci_high"]] /= of_models[INSIDE].mean()
    return tests


def analyse(
    groups: Groups,
    tables: Mapping[str, Mapping[int, pd.DataFrame]],
    warned: pd.Series,
    splits: WalkForward,
) -> dict[str, pd.DataFrame]:
    """Every table the command writes, by name."""
    histories = {a: h for assets in groups.values() for a, h in assets.items()}
    turbulent = {
        asset: turbulent_days(history, forecast_days(history, splits))
        for asset, history in histories.items()
    }
    rivals = [name for name in MODELS if name != CHALLENGER]
    all_tests, all_models, of_assets, dropped = [], [], [], {}
    for horizon in HORIZONS:
        for loss in LOSSES:
            for period in PERIODS:
                losses = {
                    asset: losses_of(
                        tables[asset][horizon], loss, _inside(turbulent[asset], period)
                    )
                    for asset in histories
                }
                labels = {"horizon": horizon, "loss": loss, "period": period}
                scopes = scopes_of(groups, losses)
                for scope, daily in scopes.items():
                    tests = challenge(daily, horizon, rivals)
                    tests = tests.assign(scope=scope, days=len(daily), **labels)
                    all_tests.append(tests.reset_index())
                    if period == "all":
                        models = _describe_models(daily, horizon)
                        all_models.append(models.assign(scope=scope, **labels))
                if loss != "qlike" or period != "all":
                    continue
                for asset, table in losses.items():
                    tests = challenge(table, horizon, rivals)
                    of_assets.append(
                        tests.assign(asset=asset, days=len(table), **labels)
                    )
                    dropped[asset, horizon] = _without(groups, losses, asset, horizon)
    tests = pd.concat(all_tests, ignore_index=True)
    assets = pd.concat(of_assets).reset_index()
    models = pd.concat(all_models, ignore_index=True)
    models = models.join(warned.rename("warnings"), on="model")
    return {
        "answers": _answers(tests, assets, dropped, list(groups)),
        "tests": _ordered(tests, ["scope", "period", "loss", "horizon", "rival"]),
        "models": _ordered(models, ["scope", "period", "loss", "horizon", "model"]),
        "assets": _ordered(assets, ["asset", "period", "loss", "horizon", "rival"]),
    }


def _inside(turbulent: pd.Series, period: str) -> pd.Series:
    if period == "all":
        return pd.Series(True, index=turbulent.index)
    return turbulent if period == "turbulent" else ~turbulent


def _without(
    groups: Groups, losses: Mapping[str, pd.DataFrame], asset: str, horizon: int
) -> pd.DataFrame:
    """The tests that decide, worked out as if one asset did not exist."""
    others = {
        name: {other: losses[other] for other in histories if other != asset}
        for name, histories in groups.items()
    }
    of_groups = {name: mean_over_group(assets) for name, assets in others.items()}
    return challenge(mean_over_groups(of_groups), horizon, RIVALS)


def _describe_models(daily: pd.DataFrame, horizon: int) -> pd.DataFrame:
    daily = daily.drop(columns=INSIDE, level="model")
    of_seeds = daily.mean().groupby(level="model")
    of_models = daily.T.groupby(level="model").mean().T
    table = pd.DataFrame(
        {
            "seeds": of_seeds.size(),
            "mean_loss": of_seeds.mean(),
            "best_seed_loss": of_seeds.min(),
            "worst_seed_loss": of_seeds.max(),
            "mcs_max_p_value": model_confidence_set(
                of_models, horizon, statistic="max"
            ),
            "mcs_range_p_value": model_confidence_set(
                of_models, horizon, statistic="range"
            ),
        }
    )
    return table.rename_axis("model").reset_index()


def _answers(
    tests: pd.DataFrame,
    assets: pd.DataFrame,
    dropped: Mapping[tuple[str, int], pd.DataFrame],
    groups: list[str],
) -> pd.DataFrame:
    """The rule of the protocol, for the scope that decides and for the others.

    The groups are corrected together, as nine cases. The counts of assets use the
    correction for false discoveries instead of Holm's.
    """
    chosen = tests[(tests["loss"] == "qlike") & (tests["period"] == "all")]
    chosen = chosen[chosen["rival"].isin(RIVALS)].set_index("rival")
    cases = {key: table for key, table in chosen.groupby(["scope", "horizon"])}
    families = [[EVERYTHING], groups, [EVERY_ASSET]]
    rows = [
        decide({key: table for key, table in cases.items() if key[0] in family})
        for family in families
    ]
    for asset in dict.fromkeys(name for name, _ in dropped):
        without = {
            (f"without {asset}", horizon): dropped[asset, horizon]
            for horizon in HORIZONS
        }
        rows.append(decide(without))
    alone = assets[assets["rival"].isin(RIVALS)].set_index("rival")
    for horizon, of_horizon in alone.groupby("horizon"):
        by_asset = {
            (asset, horizon): table for asset, table in of_horizon.groupby("asset")
        }
        rows.append(decide(by_asset, correct=false_discovery))
    answers = pd.concat(rows)
    answers.index = pd.MultiIndex.from_tuples(answers.index, names=["scope", "horizon"])
    return answers.reset_index()


def _ordered(table: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    return table[[*keys, *(name for name in table if name not in keys)]]


DATA_NOTES = {
    "simulated": "**Simulated prices.** These numbers test the code. They say nothing "
    "about markets.",
    "volare": "Daily prices and 5-minute realised variance of 40 US stocks, five "
    "futures and five exchange rates, up to 30 November 2026, from VOLARE: "
    "Cipollini, F., Cruciani, G., Gallo, G. M., Insana, A., Otranto, E., & Spagnolo, "
    "F. (2026). VOLatility Archive for Realized Estimates (VOLARE). "
    "<https://doi.org/10.48550/arXiv.2602.19732>. This repository does not hold them.",
}
"""What a reader must know about each kind of data, with its attribution."""

DATA_NAMES = {"simulated": "simulated", "volare": "VOLARE"}

WORDS = {
    "wins": "the transformer wins",
    "loses": "the transformer loses",
    "cannot tell": "the data cannot tell",
}


def to_markdown(
    found: Mapping[str, pd.DataFrame], groups: Groups, data: str, window: str, how: str
) -> str:
    """The results to read: the answer first, then what is behind it."""
    answers = found["answers"].set_index(["scope", "horizon"])
    tests, models = found["tests"], found["models"]
    everything = tests[tests["scope"] == EVERYTHING]
    main_tests = _pick(everything, "qlike", "all")
    lines = [
        f"# Results on 50 assets, {DATA_NAMES[data]} data, {window} window"
        if data == "volare"
        else f"# Results on {DATA_NAMES[data]} data, {window} window",
        "",
        DATA_NOTES[data],
        "",
        f"Made with `{how}`. The rules are in "
        "[the protocol](../../../docs/protocol-many-assets.md).",
        "",
        "## The answer",
        "",
        f"**{_headline(answers, groups)}**",
        "",
        "QLIKE is the measure of error, averaged over the assets of each group and "
        "then over the groups. `Lowest classic` is the classic model with the lowest "
        "error. The p-values are corrected as the protocol says.",
        "",
        *_table(
            ["Days ahead", "Answer", "Lowest classic", "p of a win", "p of a loss"],
            [
                [
                    horizon,
                    WORDS[row["answer"]],
                    f"`{row['best_rival']}`",
                    _p(row["win_p_value_corrected"]),
                    _p(row["lose_p_value_corrected"]),
                ]
                for horizon, row in answers.loc[EVERYTHING].iterrows()
            ],
        ),
        "",
        "## The transformer against each model",
        "",
        "QLIKE of the transformer minus that of the other model, with the p-value of "
        "the Diebold-Mariano test in brackets, not corrected. Below zero, the "
        f"transformer is better. All {main_tests['days'].iloc[0]:,} days that the "
        "three groups share.",
        "",
        *_against(main_tests),
        "",
        "## Each group",
        "",
        "The same rule in each group on its own, corrected for the nine cases. The "
        "difference is with the lowest classic model.",
        "",
        *_table(
            ["Group", *(_ahead(horizon) for horizon in HORIZONS)],
            [
                [
                    f"{scope} ({_pick_days(tests, scope):,} days)",
                    *(_answer_cell(answers, tests, scope, h) for h in HORIZONS),
                ]
                for scope in (*groups, EVERY_ASSET)
            ],
        ),
        "",
        f"`{EVERY_ASSET}` gives each asset the same weight, so it is mostly stocks.",
        "",
        "## Asset by asset",
        "",
        "The number of assets on which the transformer wins and loses by the same "
        "rule, with the Benjamini-Hochberg correction for the number of assets.",
        "",
        *_count_assets(answers, groups),
        "",
        *_count_signs(answers, found["assets"]),
        "",
        *_without_each(answers, groups),
        "",
        "## Calm and turbulent days",
        "",
        "A day of an asset is turbulent if the variance of the month up to it is "
        "among the highest 25%. Differences in QLIKE, as above.",
        "",
        *_table(
            ["Other model", *(f"{_ahead(h)}, {p}" for h in HORIZONS for p in _PARTS)],
            _by_period(everything),
        ),
        "",
        "## Where a gain would come from",
        "",
        "The transformer against the two simpler networks, which learned from the "
        "same assets. The p-values here have a Holm correction for the six tests.",
        "",
        *_against(_correct_networks(main_tests), OTHER_NETWORKS),
        "",
        "## Squared error",
        "",
        "MSE of the transformer minus that of the other model. The squared error of "
        "each asset is divided by its squared mean variance.",
        "",
        *_against(_pick(everything, "mse", "all")),
        "",
        "## Every model",
        "",
        "Mean QLIKE, the range of the network seeds, and whether the model is in the "
        "90% model confidence set, first with the statistic `max` and then with "
        "`range`.",
        "",
        *_every_model(_pick(models[models["scope"] == EVERYTHING], "qlike", "all")),
        "",
        "`tests.csv` has the 95% intervals and every scope and period. `answers.csv` "
        "has the rule applied to each scope and asset.",
        "",
    ]
    return "\n".join(lines)


_PARTS = PERIODS[1:]


def _headline(answers: pd.DataFrame, groups: Groups) -> str:
    def of(scope: str) -> list[str]:
        return [answers.loc[(scope, horizon), "answer"] for horizon in HORIZONS]

    return headline(of(EVERYTHING), {name: of(name) for name in groups})


def _pick(table: pd.DataFrame, loss: str, period: str) -> pd.DataFrame:
    return table[(table["loss"] == loss) & (table["period"] == period)]


def _pick_days(tests: pd.DataFrame, scope: str) -> int:
    return int(tests.loc[tests["scope"] == scope, "days"].iloc[0])


def _table(titles: Sequence[str], rows: Sequence[Sequence[object]]) -> list[str]:
    return [
        f"| {' | '.join(titles)} |",
        "| --- " * len(titles) + "|",
        *(f"| {' | '.join(map(str, row))} |" for row in rows),
    ]


def _p(value: float) -> str:
    return "<0.001" if value < 0.001 else f"{value:.3f}"


def _ahead(horizon: int) -> str:
    return "1 day" if horizon == 1 else f"{horizon} days"


def _difference(row: pd.Series) -> str:
    return f"{row['difference']:+.4f} ({_p(row['p_value'])})"


def _against(
    tests: pd.DataFrame, others: Sequence[str] = (*RIVALS, *OTHER_NETWORKS)
) -> list[str]:
    cells = tests.set_index(["rival", "horizon"])
    rows = [
        [f"`{name}`", *(_difference(cells.loc[(name, h)]) for h in HORIZONS)]
        for name in others
    ]
    return _table(["Other model", *map(_ahead, HORIZONS)], rows)


def _correct_networks(tests: pd.DataFrame) -> pd.DataFrame:
    networks = tests[tests["rival"].isin(OTHER_NETWORKS)]
    return networks.assign(p_value=holm(networks["p_value"]))


def _answer_cell(
    answers: pd.DataFrame, tests: pd.DataFrame, scope: str, horizon: int
) -> str:
    row = answers.loc[(scope, horizon)]
    chosen = _pick(tests[tests["scope"] == scope], "qlike", "all")
    chosen = chosen[chosen["horizon"] == horizon].set_index("rival")
    gap = chosen.loc[row["best_rival"], "difference"]
    return f"{row['answer']}, {gap:+.4f} to `{row['best_rival']}`"


def _count_assets(answers: pd.DataFrame, groups: Groups) -> list[str]:
    rows = []
    for group, histories in groups.items():
        cells = []
        for horizon in HORIZONS:
            given = answers.loc[[(asset, horizon) for asset in histories], "answer"]
            counts = [(given == answer).sum() for answer in ("wins", "loses")]
            cells.append(f"wins {counts[0]}, loses {counts[1]}")
        rows.append([f"{group} ({len(histories)})", *cells])
    return _table(["Group", *map(_ahead, HORIZONS)], rows)


def _count_signs(answers: pd.DataFrame, assets: pd.DataFrame) -> list[str]:
    """On how many assets the error is larger, whether or not it is clear."""
    gaps = assets.set_index(["horizon", "rival"])["difference"].sort_index()
    counts = []
    for horizon in HORIZONS:
        rival = answers.loc[(EVERYTHING, horizon), "best_rival"]
        of_assets = gaps.loc[(horizon, rival)]
        larger = (of_assets > 0).sum()
        counts.append(f"{larger} of {len(of_assets)} at {_ahead(horizon)} (`{rival}`)")
    return [
        "Clear or not, this is on how many assets the mean error of the transformer "
        "is larger than that of the classic model with the lowest error over all "
        f"groups, which is in brackets: {', '.join(counts)}. Each asset uses all of "
        "its own days here, not only the shared ones."
    ]


def _without_each(answers: pd.DataFrame, groups: Groups) -> list[str]:
    changed = []
    for histories in groups.values():
        for asset in histories:
            for horizon in HORIZONS:
                answer = answers.loc[(f"without {asset}", horizon), "answer"]
                if answer != answers.loc[(EVERYTHING, horizon), "answer"]:
                    changed.append(f"without {asset}, {WORDS[answer]} at {horizon} d")
    if not changed:
        return ["Leaving out any one asset does not change the answer at any horizon."]
    return [f"Leaving out one asset changes the answer: {'; '.join(changed)}."]


def _by_period(everything: pd.DataFrame) -> list[list[str]]:
    chosen = everything[everything["loss"] == "qlike"]
    cells = chosen.set_index(["rival", "horizon", "period"])
    return [
        [
            f"`{name}`",
            *(_difference(cells.loc[(name, h, p)]) for h in HORIZONS for p in _PARTS),
        ]
        for name in (*RIVALS, *OTHER_NETWORKS)
    ]


def _every_model(models: pd.DataFrame) -> list[str]:
    rows = []
    for horizon, of_horizon in models.groupby("horizon"):
        for _, row in of_horizon.sort_values("mean_loss").iterrows():
            seeds = ""
            if row["seeds"] > 1:
                seeds = f"{row['best_seed_loss']:.4f} to {row['worst_seed_loss']:.4f}"
            in_sets = " / ".join(
                "yes" if row[f"mcs_{statistic}_p_value"] >= 0.10 else "no"
                for statistic in ("max", "range")
            )
            name, warned = f"`{row['model']}`", row["warnings"] or ""
            rows.append(
                [horizon, name, f"{row['mean_loss']:.4f}", seeds, in_sets, warned]
            )
    titles = ["Days ahead", "Model", "QLIKE", "Seeds", "In the 90% set", "Warnings"]
    return _table(titles, rows)


def main(arguments: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m volforecast.many_assets",
        description="Run the comparison on many assets and write its tables.",
    )
    parser.add_argument("--data", choices=DATA_NOTES, default="simulated")
    parser.add_argument("--window", choices=SPLITS, default="expanding")
    parser.add_argument(
        "--network-seeds", type=int, default=5, help="times each network is trained"
    )
    parser.add_argument(
        "--processes",
        type=int,
        default=os.process_cpu_count() or 1,
        help="models run at the same time. It does not change the results",
    )
    parser.add_argument(
        "--keep",
        action="store_true",
        help="use the forecasts already saved, made with the same code",
    )
    parser.add_argument(
        "--out", type=Path, help="folder, results/volare/<window> by default"
    )
    options = parser.parse_args(arguments)
    if options.network_seeds < 1 or options.processes < 1:
        parser.error("--network-seeds and --processes must be one or more")

    groups = volare_groups() if options.data == "volare" else simulated_groups()
    splits = SPLITS[options.window]
    # evaluate.py writes to the plain name of the window for simulated prices.
    name = f"many-assets-{options.window}" if options.data == "simulated" else None
    out = options.out or Path("results", options.data, name or options.window)
    folder = out / "forecasts"
    seeds = options.network_seeds
    make_forecasts(groups, splits, seeds, folder, options.processes, options.keep)
    tables, warned = read_forecasts(groups, splits, seeds, folder)
    found = analyse(groups, tables, warned, splits)
    for name, table in found.items():
        labels = {"data": options.data, "window": options.window}
        table = table.assign(**labels)
        _ordered(table, list(labels)).to_csv(out / f"{name}.csv", index=False)
    how = ["uv", "run", "--group", "neural", "python", "-m", "volforecast.many_assets"]
    how += ["--data", options.data, "--window", options.window]
    how += ["--network-seeds", str(seeds)]
    report = to_markdown(found, groups, options.data, options.window, shlex.join(how))
    (out / "results.md").write_text(report, encoding="utf-8")
    print(f"{options.data} data: wrote {out}/results.md")


if __name__ == "__main__":
    main()
