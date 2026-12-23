# Volatility forecasting

Does a small transformer forecast volatility better than HAR-RV, GARCH(1,1) and EWMA? Out of sample, across horizons and assets, with proper statistical tests.

**Status:** starting. Nothing measured yet. See [ROADMAP.md](ROADMAP.md) and [JOURNAL.md](JOURNAL.md).

## Run the tests

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then from a fresh clone:

```bash
uv run pytest
```

uv installs Python 3.13 and the locked dependencies the first time.

## Data

Prices are one-minute BTC/USD bars from Bitstamp, published in [ff137/bitstamp-btcusd-minute-data](https://github.com/ff137/bitstamp-btcusd-minute-data) under CC BY-SA 4.0 up to 7 January 2025 (from "Zielak (mczielinski), Bitcoin Historical Data, Kaggle") and CC BY 4.0 after that. Bitstamp's own terms have not been checked, so this repository holds no prices. [docs/data-sources.md](docs/data-sources.md) compares the alternatives and says what is still open.

Download the prices (150 MB) into `data/raw/` and see what is missing or wrong in them:

```bash
uv run python -m volforecast.download
```
