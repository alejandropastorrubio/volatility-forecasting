# Volatility forecasting

**Can a small AI model predict how much a price will move better than the simple formulas used for decades?**

> **Status:** the models and the tests are built. There are no results on real prices yet, so the question is still open.

## The problem

Volatility is how much a price moves, up or down. Banks and funds forecast it every day to decide how much risk to take. It is easier to predict than the direction of the price, because calm days tend to follow calm days and turbulent ones follow turbulent ones.

Simple formulas already do this well. Many papers claim that neural networks do it better, but the comparison is easy to get wrong: letting a model see the future by accident, using weak rivals, or calling luck a win.

## What it does

It runs a fair race between the two sides, on days that no model has seen:

| Side | Models |
|---|---|
| Classic formulas | EWMA (recent days count more), HAR-RV (averages of the last day, week and month) and GARCH(1,1). HAR and GARCH also run in a second version each, so that the networks have no unfair advantage |
| Neural networks | a linear network, an LSTM and a small transformer |

Each model predicts the next 1, 5 and 22 days. The rules are fixed before seeing any result: every model gets the same data, none can look ahead, and statistical tests decide whether a difference is real or luck. If the transformer loses, that gets published too.

The first real data will be Bitcoin prices, minute by minute, since 2017.

## Try it

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and then:

```bash
uv run pytest                            # tests
uv run python -m volforecast.evaluate    # compares the classic models on simulated prices
uv run python -m volforecast.download    # downloads the Bitcoin prices (150 MB)
```

Results on simulated prices only show that the code works. They say nothing about real markets.

The neural networks need PyTorch, about 3 GB on Linux, and take minutes:

```bash
uv run --group neural pytest
uv run --group neural python -m volforecast.evaluate --models har lstm transformer
```

## Data

One-minute BTC/USD prices from the Bitstamp exchange, published in [ff137/bitstamp-btcusd-minute-data](https://github.com/ff137/bitstamp-btcusd-minute-data) under CC BY-SA 4.0 up to 7 January 2025 (from "Zielak (mczielinski), Bitcoin Historical Data, Kaggle") and CC BY 4.0 after that. This repository holds the download script and no prices. [Why this source, and what is still open](docs/data-sources.md).

## Learn more

- [The rules of the comparison](docs/protocol.md), written before any result on real prices
- [What comes next](ROADMAP.md) and [what was done each day](JOURNAL.md)

The code is under the [MIT licence](LICENSE). It does not cover the prices, which keep their own licence and are not in this repository.

Much of the code is written by AI agents on a schedule. One agent builds each piece and a different one checks it: [how they work](docs/workers.md).
