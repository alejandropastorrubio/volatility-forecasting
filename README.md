# Volatility forecasting

Does a small transformer forecast volatility better than HAR-RV, GARCH(1,1) and EWMA? Out of sample, across horizons and assets, with proper statistical tests.

**Status:** starting. Nothing measured yet. See [ROADMAP.md](ROADMAP.md) and [JOURNAL.md](JOURNAL.md).

## Run the tests

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then from a fresh clone:

```bash
uv run pytest
```

uv installs Python 3.13 and the locked dependencies the first time.

## Compare models

```bash
uv run python -m volforecast.evaluate
```

This runs the models day by day over simulated prices, refitting them as time moves on, and writes the forecasts and a results table to `results/simulated/`. `--help` lists the options. Results on simulated prices test the code. They say nothing about markets.
