"""Choose the size of a transformer on the first 1,000 days only.

    uv run --group neural python -m volforecast.sizes --data bitcoin

The first forecast of the main results is made on day 1,000, so nothing here has
seen a day that judges the models. The history is cut there before anything else.

On those days each size in ``SIZES`` forecasts as in the main results: it learns
from every day so far, starting with 600, and is fitted again every 66 days. The
size with the lowest QLIKE wins: the mean over the days, then over the seeds and
the three horizons. ``evaluate.TUNED_SIZE`` holds the winner.

The command writes ``sizes.csv``, with mean losses and no daily number.
"""

import argparse
import os
from collections.abc import Sequence
from functools import partial
from pathlib import Path

import pandas as pd

from volforecast.evaluate import bitcoin_histories, simulated_histories
from volforecast.losses import qlike
from volforecast.models.neural import FEATURES, WINDOW, NeuralForecaster
from volforecast.models.transformer import TransformerNetwork
from volforecast.runs import make_run
from volforecast.splits import EXPANDING, WalkForward
from volforecast.types import HORIZONS

SIZES = [(width, layers) for width in (8, 16, 32) for layers in (1, 2, 3)]
"""Width and number of layers. The size of the main results is 16 and 2."""

SEEDS = 5
DAYS = EXPANDING.train_days
SPLITS = WalkForward("expanding", train_days=600, refit_every=66)


def build(width: int, layers: int, seed: int) -> NeuralForecaster:
    network = partial(TransformerNetwork, width=width, n_layers=layers)
    return NeuralForecaster(network, seed)


def judge_sizes(
    histories: dict[str, pd.DataFrame],
    data: str,
    processes: int,
    sizes: Sequence[tuple[int, int]] = SIZES,
    seeds: int = SEEDS,
) -> pd.DataFrame:
    """Mean QLIKE of each size at each horizon, the best size first.

    Only the first ``DAYS`` days of each history are used.
    """
    first_days = {asset: history.iloc[:DAYS] for asset, history in histories.items()}
    builders = {
        (f"{width} {layers}", seed): partial(build, width, layers, seed)
        for width, layers in sizes
        for seed in range(seeds)
    }
    run = make_run(first_days, builders, SPLITS, processes, data, SPLITS.window)
    run["qlike"] = qlike(run["realised"], run["forecast"])
    means = run.pivot_table(index="model", columns="horizon", values="qlike")
    table = pd.DataFrame(
        [
            {
                "data": data,
                "width": width,
                "layers": layers,
                "parameters": count_parameters(width, layers),
                "seeds": seeds,
                "days": run["date"].nunique(),
                "last_day": max(table.index[-1] for table in first_days.values()),
                **{f"qlike_{h}": means.loc[f"{width} {layers}", h] for h in HORIZONS},
                "qlike": means.loc[f"{width} {layers}"].mean(),
            }
            for width, layers in sizes
        ]
    )
    return table.sort_values("qlike", ignore_index=True)


def count_parameters(width: int, layers: int) -> int:
    network = build(width, layers, seed=0).network(WINDOW, len(FEATURES), len(HORIZONS))
    return sum(values.numel() for values in network.parameters())


def main(arguments: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m volforecast.sizes",
        description="Choose the size of a transformer on the first 1,000 days.",
    )
    parser.add_argument("--data", choices=("simulated", "bitcoin"), default="simulated")
    parser.add_argument("--processes", type=int, default=os.process_cpu_count() or 1)
    parser.add_argument("--out", type=Path, help="folder for sizes.csv")
    options = parser.parse_args(arguments)
    if options.data == "bitcoin":
        histories, folder = bitcoin_histories(), "results/bitcoin/exploratory"
    else:
        histories, folder = simulated_histories(1, DAYS, seed=0), "results/simulated"
    table = judge_sizes(histories, options.data, options.processes)
    out = options.out or Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "sizes.csv", index=False)
    print(f"{options.data} data, days up to {table['last_day'].max().date()}")
    print(table.drop(columns=["data", "last_day"]).to_string(index=False))


if __name__ == "__main__":
    main()
