"""Print the size and training time of each neural model.

    uv run --group neural python -m volforecast.training_cost

The prices are simulated: this measures cost, not accuracy.
"""

import time

from volforecast.models.neural import (
    FEATURES,
    WINDOW,
    LinearNetwork,
    LSTMNetwork,
    NeuralForecaster,
)
from volforecast.models.transformer import TransformerNetwork
from volforecast.ranges import parkinson
from volforecast.simulate import simulate_market
from volforecast.types import HORIZONS, make_history

N_DAYS = 2500
SEEDS = (0, 1, 2)


def main() -> None:
    prices = simulate_market(N_DAYS, seed=0).prices
    history = make_history(prices, parkinson(prices))
    print(f"One fit on {N_DAYS} simulated days, one thread, seeds {SEEDS}")
    for network in (LinearNetwork, LSTMNetwork, TransformerNetwork):
        parameters = network(WINDOW, len(FEATURES), len(HORIZONS)).parameters()
        size = sum(values.numel() for values in parameters)
        fits = []
        for seed in SEEDS:
            model = NeuralForecaster(network, seed=seed)
            start = time.perf_counter()
            model.fit(history)
            fits.append(f"{time.perf_counter() - start:.0f} s ({model.epochs} epochs)")
        print(f"{network.__name__}: {size} parameters, {', '.join(fits)}")


if __name__ == "__main__":
    main()
