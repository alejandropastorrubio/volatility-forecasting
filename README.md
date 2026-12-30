# Volatility forecasting

**Can a small AI model predict how much a price will move better than the simple formulas used for decades?**

> **First answer, on Bitcoin: no sign of it.** Over 2,622 days, a small transformer was not clearly better or worse than the best simple formula, a regression with four parameters. Its average error was a little higher, and in two of three extra checks it lost at 1 and 5 days ahead. The next step is to test more assets than Bitcoin.

![Average error of each model minus that of the transformer, with 95% intervals. One simple formula, HAR on QLIKE, and the two simpler networks are better than the transformer on average.](docs/transformer-against-others.png)

*Each dot is a rival. Left of zero, it beats the transformer. If its line crosses zero, the gap could be luck. QLIKE is the measure of error. [How to read it, and the full story](docs/write-up.md).*

## The problem

Volatility is how much a price moves, up or down. Banks and funds forecast it every day to decide how much risk to take. It is easier to predict than the direction of the price, because calm days tend to follow calm days and turbulent ones follow turbulent ones.

Simple formulas already do this well. It is often claimed that neural networks do it better, but the comparison is easy to get wrong: letting a model see the future by accident, using weak rivals, or calling luck a win.

## What it does

It runs a fair race between the two sides, on days that no model has seen:

| Side | Models |
|---|---|
| Classic formulas | EWMA (recent days count more), HAR-RV (averages of the last day, week and month) and GARCH(1,1). HAR and GARCH also run in a second version each, so that the networks have no unfair advantage |
| Neural networks | a linear network, an LSTM and a small transformer |

Each model predicts the next 1, 5 and 22 days. The rules are fixed before seeing any result: every model gets the same data, none can look ahead, and statistical tests decide whether a difference is real or luck. If the transformer loses, that gets published too.

The first real data are Bitcoin prices, minute by minute, since 2017.

## Try it

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and then:

```bash
uv run pytest                            # tests
uv run python -m volforecast.evaluate    # compares the formulas on simulated prices

# the same on Bitcoin (downloads 150 MB)
uv run python -m volforecast.evaluate --data bitcoin --out results/bitcoin/formulas
```

Results on simulated prices only show that the code works. They say nothing about real markets.

The neural networks need PyTorch, about 3 GB on Linux. The [write-up](docs/write-up.md#run-it-again) has the commands that repeat the published results, in about two hours on four cores.

## Data

One-minute BTC/USD prices from the Bitstamp exchange, published in [ff137/bitstamp-btcusd-minute-data](https://github.com/ff137/bitstamp-btcusd-minute-data) under CC BY-SA 4.0 up to 7 January 2025 (from "Zielak (mczielinski), Bitcoin Historical Data, Kaggle") and CC BY 4.0 after that. This repository holds the download script and no prices.

Next come 40 US shares, five futures and five exchange rates from [VOLARE](https://volare.unime.it/) (Cipollini and others, 2026, [paper](https://doi.org/10.48550/arXiv.2602.19732)). `uv run python -m volforecast.volare` downloads and checks them, with a free account. No model has run on them yet. Its terms allow research with a citation and say nothing about sharing, so the data are not here.

[Why these sources, and what is odd in them](docs/data-sources.md).

## Learn more

- [The write-up](docs/write-up.md): question, data, method, results and limits
- [Every table](results/bitcoin)
- [The rules of the comparison](docs/protocol.md), written before any result on real prices
- [What comes next](ROADMAP.md) and [what was done each day](JOURNAL.md)

The code is under the [MIT licence](LICENSE). It does not cover the prices, which keep their own licence and are not in this repository.

Much of the code is written by AI agents on a schedule. One agent builds each piece and a different one checks it: [how they work](docs/workers.md).
