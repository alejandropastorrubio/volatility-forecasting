# Volatility forecasting

Does a small transformer forecast volatility better than HAR-RV, GARCH(1,1) and EWMA? Out of sample, across horizons and assets, with proper statistical tests.

**Status:** starting. Nothing measured yet. See [ROADMAP.md](ROADMAP.md) and [JOURNAL.md](JOURNAL.md).

## Run the tests

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then from a fresh clone:

```bash
uv run pytest
```

uv installs Python 3.13 and the locked dependencies the first time.
