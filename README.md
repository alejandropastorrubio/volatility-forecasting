# Volatility forecasting

Does a small transformer forecast volatility better than HAR-RV, GARCH(1,1) and EWMA? Out of sample, across horizons and assets, with proper statistical tests.

**Status:** starting. Nothing measured yet. See [ROADMAP.md](ROADMAP.md) and [JOURNAL.md](JOURNAL.md).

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
