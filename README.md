# Volatility forecasting

[![Tests](https://github.com/alejandropastorrubio/volatility-forecasting/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/alejandropastorrubio/volatility-forecasting/actions/workflows/test.yml)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-blue)](LICENSE)

**Can a small AI model predict how much a price will move better than the simple formulas used for decades? No sign that it beats the best of them, on Bitcoin or on 50 other assets.**

How much a price moves is called volatility. Banks and funds forecast it every day to decide how much risk to take.

![The AI model wins at 0 of 3 horizons. All 50 assets together, 40 stocks, 5 futures and 5 exchange rates, each at 1, 5 and 22 days ahead: all 12 cells are too close to call.](docs/images/answer-on-50-assets.png)

The AI model is a transformer, the design behind chatbots, in a very small version. It wins if it clearly beats all seven formulas. A formula wins if it clearly beats the transformer. Anything else is too close to call, and the first row decides.

Too close to call is not a draw. One day ahead the transformer had larger errors than the best formula on 49 of the 50 assets. On average, at that distance, it still had smaller errors than three of the seven formulas. The assets have their bad days together, so that is weaker evidence than it looks. Looking back, most of the gap comes from 52 days, the crash of spring 2020, when it forecast far too little. Without them the gap is smaller but does not go away. In a second run, with fewer days to learn from, it had the largest average error of all the models, and that is still too close to call. [The full story](docs/write-up-many-assets.md), and [the one of Bitcoin](docs/write-up.md), which came first and gave the same answer.

You can [try it](#try-it) on simulated prices with one command. To compare any two models on Bitcoin, download the repository and open `web/index.html` in a browser.

## What is being predicted

Not whether the price goes up or down, only how far it is likely to move:

![A simulated price with two forecasts of the next 22 days. After calm weeks the band is narrow. After turbulent weeks it is about three times as wide.](docs/images/what-a-forecast-is.png)

That is easier to predict than the direction, because calm days tend to follow calm days and turbulent ones follow turbulent ones. The price in this drawing is simulated, not a real one.

## How the race works

![Four rounds. In each one a model learns from all past days, 1,000 in the first round, and forecasts the next 66. Then the next round starts 66 days later.](docs/images/how-the-race-works.png)

The drawing is to scale for Bitcoin. On the 50 assets a round lasts 252 days, about a year of trading.

Simple formulas already forecast volatility well. It is often claimed that neural networks do it better, but three mistakes make that easy to claim by accident. The rules, written down before any result for [Bitcoin](docs/protocol.md) and for [the 50 assets](docs/protocol-many-assets.md), are made to avoid them:

- **Seeing the future.** Each forecast uses only the days before it. A test changes every later price and checks that the forecast stays the same.
- **Weak rivals.** The formulas get the same data as the networks. One is trained on the same measure of error, and another learns from many assets at once, so that the networks have no unfair advantage.
- **Calling luck a win.** Statistical tests decide whether a gap is real. If the transformer loses, that gets published too.

| Side | Models |
|---|---|
| Classic formulas | EWMA (recent days count more), HAR-RV (averages of the last day, week and month) and GARCH(1,1), with more versions of the last two |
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

The neural networks need PyTorch, about 3 GB on Linux. Each write-up ends with the commands that repeat its results, in about two hours on four cores.

## Data

- **50 assets:** 40 US stocks, five futures and five exchange rates from [VOLARE](https://volare.unime.it/) (Cipollini and others, 2026, [paper](https://doi.org/10.48550/arXiv.2602.19732)). Its terms allow research with a citation and say nothing about sharing. `uv run python -m volforecast.volare` downloads them with a free account.
- **Bitcoin:** one-minute BTC/USD prices from the Bitstamp exchange, published in [ff137/bitstamp-btcusd-minute-data](https://github.com/ff137/bitstamp-btcusd-minute-data) under CC BY-SA 4.0 up to 7 January 2025 (from "Zielak (mczielinski), Bitcoin Historical Data, Kaggle") and CC BY 4.0 after that.

This repository holds the scripts that download them, and no prices. [Why these sources, and what is odd in them](docs/data-sources.md).

## Learn more

- The write-ups, with question, data, method, results and limits: [50 assets](docs/write-up-many-assets.md) and [Bitcoin](docs/write-up.md)
- Every table: [50 assets](results/volare) and [Bitcoin](results/bitcoin)
- [What comes next](ROADMAP.md) and [what was done each day](JOURNAL.md)

The code is under the [MIT licence](LICENSE). It does not cover the prices, which keep their own licence and are not in this repository.

Much of the code is written by AI agents on a schedule. One agent builds each piece and a different one checks it: [how they work](docs/workers.md).
