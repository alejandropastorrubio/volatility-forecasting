# Volatility forecasting

Does a small transformer forecast volatility better than HAR-RV, GARCH(1,1) and EWMA? Out of sample, across horizons and assets, with proper statistical tests.

**Status:** the models, the statistical tests and the evaluation command are built and tested on simulated prices. There are no results on market prices yet, so the question is open. See [ROADMAP.md](ROADMAP.md) and [JOURNAL.md](JOURNAL.md).

## Run the tests

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then from a fresh clone:

```bash
uv run pytest
```

uv installs Python 3.13 and the locked dependencies the first time.

This skips the tests of the neural models, which need PyTorch. To run them too:

```bash
uv run --group neural pytest
```

On Linux the first run downloads about 3 GB and takes 5.5 GB on disk, because the PyTorch build on PyPI includes GPU support. The models train on a CPU.

## Compare models

```bash
uv run python -m volforecast.evaluate
```

This runs the models day by day over simulated prices, refitting them as time moves on, and writes the forecasts and a results table to `results/simulated/`. `--help` lists the options. The linear network, the LSTM and the transformer take minutes and run only when named:

```bash
uv run --group neural python -m volforecast.evaluate --models har lstm transformer
```

Results on simulated prices test the code. They say nothing about markets.
