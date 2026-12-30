"""Print the size and training time of each neural model.

    uv run --group neural python -m volforecast.training_cost

times one fit on one asset, once per seed. With ``--assets 40`` it times one network
trained on 40 assets at once. The prices are simulated: this measures cost, not
accuracy.
"""

import argparse
import sys
import time
from collections.abc import Sequence

from volforecast.models.neural import (
    FEATURES,
    WINDOW,
    LinearNetwork,
    LSTMNetwork,
    NeuralForecaster,
)
from volforecast.models.pooled import PooledForecaster
from volforecast.models.transformer import TransformerNetwork
from volforecast.ranges import parkinson
from volforecast.simulate import simulate_market
from volforecast.types import HORIZONS, make_history

N_DAYS = 2500
N_SEEDS = 3


def main(arguments: Sequence[str] = ()) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m volforecast.training_cost",
        description="Print the size and training time of each neural model.",
    )
    parser.add_argument("--assets", type=int, help="train on this many at once")
    parser.add_argument("--days", type=int, default=N_DAYS, help="days per asset")
    parser.add_argument("--seeds", type=int, default=N_SEEDS, help="fits of each")
    options = parser.parse_args(arguments)

    histories = {}
    for seed in range(options.assets or 1):
        prices = simulate_market(options.days, seed).prices
        histories[f"simulated-{seed}"] = make_history(prices, parkinson(prices))
    on = f"{options.assets} assets at once" if options.assets else "one asset"
    print(f"One fit on {options.days} simulated days of {on}, one thread")
    for network in (LinearNetwork, LSTMNetwork, TransformerNetwork):
        parameters = network(WINDOW, len(FEATURES), len(HORIZONS)).parameters()
        size = sum(values.numel() for values in parameters)
        fits = []
        for seed in range(options.seeds):
            # Time on the processor, so that other programs do not count.
            start = time.process_time()
            if options.assets:
                model = PooledForecaster(network, seed=seed)
                model.fit(histories)
            else:
                model = NeuralForecaster(network, seed=seed)
                model.fit(*histories.values())
            seconds = time.process_time() - start
            fits.append(f"{seconds:.0f} s ({model.epochs} epochs)")
        print(f"{network.__name__}: {size} parameters, {', '.join(fits)}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
