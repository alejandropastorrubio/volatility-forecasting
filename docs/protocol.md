# Protocol for the first results

Written on 26 December 2026, before any two models were compared on real prices. The commit that adds this file is older than the one that adds the first results, so anyone can check the order. If something here has to change after a result is seen, the journal says so, with the reason, and both versions are reported.

## Question

Does a small transformer forecast the variance of Bitcoin better than the classic models, one, five and 22 days ahead?

One asset on one exchange cannot say more than that. See [data sources](data-sources.md).

## Data and target

- BTC/USD on Bitstamp, from 1 January 2017 to 22 December 2026: 3,643 days from midnight to midnight UTC, at the fixed commit in `download.py`.
- The target is the mean daily realised variance over the next 1, 5 or 22 days, from 5-minute returns inside each day. These are calendar days.

## Models

| Name | What it is | Fitted by |
| --- | --- | --- |
| `ewma` | Weighted average of past variance, decay 0.94 | Nothing is fitted |
| `har` | Regression on the last day, week and month | Least squares |
| `har-qlike` | The same inputs and floor as `har` | QLIKE, the loss of the networks |
| `garch` | GARCH(1,1) on daily open-to-close returns | Likelihood |
| `garch-scaled` | `garch` times the ratio of mean variance to mean squared return in the training days | Likelihood |
| `linear`, `lstm` | Networks on the same inputs as the transformer | QLIKE |
| `transformer` | The model in question | QLIKE |

`garch-scaled` is there because daily returns and realised variance are not on the same scale: on these prices, mean realised variance is 21% above the mean squared daily return, and 37% above it in the first 1,000 days. Without it, plain GARCH would start with a handicap. The gap involves no forecast, and this command measures it:

```bash
uv run python -c "
import numpy as np
from volforecast.download import SAMPLE_START, daily_prices, load_btcusd
from volforecast.realised import realised_variance
minutes = load_btcusd()[0][SAMPLE_START:]
prices = daily_prices(minutes)
squared = np.log(prices['close'] / prices['open']) ** 2
variance = realised_variance(minutes, 5)
print(variance.mean() / squared.mean(), variance[:1000].mean() / squared[:1000].mean())"
```

The sizes and training settings of the networks are the ones in the code at commit b01c893. They were set on simulated prices, and none is tuned on real ones.

## Splits

| Run | Window | Days before the first forecast | Role |
| --- | --- | --- | --- |
| `expanding` | Every day so far | 1,000 | Main result |
| `rolling` | The last 1,000 days | 1,000 | Check |
| `expanding-2000` | Every day so far | 2,000 | Check |
| `rolling-2000` | The last 2,000 days | 2,000 | Check |

Every model is fitted again every 66 days. All four runs are reported whatever they show, and the main one stays the main one.

Runs that start on different days are compared only on the days they share. For that, the two runs with 1,000 days get one more table each, over the days from the first forecast of the 2,000-day runs on. It covers all days and is not split into calm and turbulent, because each run sets the limit between the two from its own days.

From day 2,000 on, the two expanding runs train on the same history apart from the dates of the refits. So `expanding-2000` mostly repeats the main result on its last days. The check that changes the amount of training data is `rolling-2000` against `rolling`.

## Seeds

Each network runs with five seeds, 0 to 4. Its loss on a day is the mean loss of the five, which is what one training run gives on average. The forecasts are not averaged: that would be another model. The tables also show the best and the worst seed.

## Nothing is dropped

Every seed, refit and day counts. A seed that trains badly stays in. So does a GARCH fit whose search stops early: the code keeps the best parameters found, and the results say how many times that happened. If a run fails because of an error in the code, the error is fixed, every run it affects starts again and the journal says so.

## Losses, tests and periods

- QLIKE decides. MSE is reported next to it. A few extreme days dominate MSE, so it says less here.
- Every pair of models is compared with the Diebold-Mariano test in `dm.py`, with a 95% confidence interval for the difference. There are 28 pairs in each table and their p-values are not corrected. Only the rule below decides.
- The test uses at most 12 cosine waves for the standard error. On simulated losses, the earlier version rejected equal models up to a quarter of the time when forecast errors lasted for months. The change (V22 in the roadmap) was made before any result on real prices.
- The model confidence set is at 90%, with both statistics. It does not decide the answer.
- Results are split into calm and turbulent days, as `evaluate.py` defines them.

## How the answer is decided

At each horizon, in the main run, over all days:

- **The transformer wins** if its mean QLIKE is below that of all five classic models and the test rejects equality with each of them at the 5% level. Having to beat all five needs no correction for five tests.
- **It loses** if at least one classic model has a lower mean QLIKE and the test against that model rejects at the 5% level, after a Holm correction for five tests.
- **Otherwise the data cannot tell**, and the write-up says that.

There are three horizons, so one win in three is weak evidence. The evidence for a win at a horizon is the largest of the five p-values, and it counts as 1 if any classic model has a lower mean QLIKE. It is also reported after a Holm correction for three horizons.

## Ablations

The transformer reads two inputs per day: the log of the variance and the scaled return. In the main run it is trained again without each one, with the same five seeds, and compared with the full version by the same test on QLIKE. An input helps at a horizon if the full version has the lower mean QLIKE and the test rejects at the 5% level after a Holm correction for the six tests, two inputs at three horizons.

## What is published

Tables of mean losses, tests and counts, with attribution to both authors of the data. Never the prices, nor a daily series made from them. The files with daily forecasts hold the realised variance of each day, so they stay out of git.
