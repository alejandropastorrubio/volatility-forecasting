# Volatility forecasting

[![Tests](https://github.com/alejandropastorrubio/volatility-forecasting/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/alejandropastorrubio/volatility-forecasting/actions/workflows/test.yml)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-blue)](LICENSE)

**Can a small AI model predict how much a price will move better than the simple formulas used for decades? On Bitcoin, no sign of it so far.**

How much a price moves is called volatility. Banks and funds forecast it every day to decide how much risk to take.

![Four runs at 1, 5 and 22 days ahead. The AI model wins 0 of the 12 comparisons, 8 are too close to call, and a formula wins 4: at 1 and 5 days ahead in two of the three checks. In the main run all three are too close to call.](docs/images/answer.png)

The AI model is a transformer, the design behind chatbots, in a very small version. It wins if it clearly beats all five formulas. A formula wins if it clearly beats the transformer. Anything else is too close to call. The main run decides, and the checks repeat it with other training days. The next step is the same race on 50 more assets, and [its rules](docs/protocol-many-assets.md) are fixed already. [The full story](docs/write-up.md).

You can [try it](#try-it) on simulated prices with one command. To compare any two models, download the repository and open `web/index.html` in a browser.

## What is being predicted

Not whether the price goes up or down, only how far it is likely to move:

![A simulated price with two forecasts of the next 22 days. After calm weeks the band is narrow. After turbulent weeks it is about three times as wide.](docs/images/what-a-forecast-is.png)

That is easier to predict than the direction, because calm days tend to follow calm days and turbulent ones follow turbulent ones. The price in this drawing is simulated, not a real one.

## How the race works

![Four rounds. In each one a model learns from all past days, 1,000 in the first round, and forecasts the next 66. Then the next round starts 66 days later.](docs/images/how-the-race-works.png)

Simple formulas already forecast volatility well. It is often claimed that neural networks do it better, but three mistakes make that easy to claim by accident. The rules here, [written down](docs/protocol.md) before any result on real prices, are made to avoid them:

- **Seeing the future.** Each forecast uses only the days before it. A test changes every later price and checks that the forecast stays the same.
- **Weak rivals.** The formulas get the same data as the networks. One of them is also trained on the same measure of error, so that the networks have no unfair advantage.
- **Calling luck a win.** Statistical tests decide whether a gap is real. If the transformer loses, that gets published too.

| Side | Models |
|---|---|
| Classic formulas | EWMA (recent days count more), HAR-RV (averages of the last day, week and month) and GARCH(1,1), with a second version of the last two |
| Neural networks | a small transformer, and two simpler ones to compare it with: a linear network and an LSTM |

## Try it

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and then:

```bash
uv run pytest                            # tests
uv run python -m volforecast.evaluate    # compares the formulas on simulated prices
uv run python -m volforecast.figures     # draws the pictures of this page

# compares the formulas on Bitcoin (downloads 150 MB)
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
