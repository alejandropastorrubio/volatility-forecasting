# Protocol for 50 assets

Written on 30 December 2026, before any two models were compared on these assets. The commit that adds this file is older than the one that adds the results, so anyone can check the order. If something here has to change after a result is seen, the journal says so, with the reason, and both versions are reported.

What was looked at first: the dates, the gaps, the broken days and the size of the variance next to that of the daily returns. No forecast was made.

Anything not mentioned here is as in the [protocol for Bitcoin](protocol.md).

## Question

Does a small transformer, trained on many assets at once, forecast variance better than the classic models, one, five and 22 trading days ahead?

On Bitcoin the data could not tell, and a network had at most 3,600 days to learn from. Forty stocks together give it 37,360 at the first fit and 107,920 at the last. That is where a transformer should gain, if it does.

## Data

[VOLARE](data-sources.md#volare), up to 30 November 2026. The target is the mean of `rv5`, the daily variance from 5-minute returns, over the next 1, 5 or 22 days on which the asset traded.

| Group | Assets | Forecasts made |
| --- | --- | --- |
| Stocks | 40 large US companies | 20 December 2018 to 28 October 2026, 1,974 days |
| Futures | C, CL, ES, GC, NG | From August or September 2013 to 28 October 2026, 3,368 days in all five |
| Exchange rates | AUDUSD, EURUSD, GBPUSD, USDCAD, USDJPY | From 31 July or 1 August 2013 to 29 October 2026, 3,432 days in all five |

All 1,974 days of the stocks are also in the other two groups.

**Broken days.** A day is left out of its asset, as if the market had been closed, when both of these hold:

- its high or low is more than 0.25 in logs beyond both the open and the close, and further than the close is from the open;
- its variance is above the square of that distance, so the jump there and back is in the variance too.

This is `in_variance` in `volare.find_spikes`. It reads the row of that day and nothing later, so a model could apply it live. It takes out two days of gold, 29 September and 29 December 2009, both before the first forecast. The other eleven days with a wrong low stay, because no model here reads highs or lows.

**Quiet days stay.** On some holidays the session is short and the variance is under 5% of the usual one. Leaving them out would need a line drawn by eye, and every model sees the same days.

## Models

| Name | Learns from | What it is |
| --- | --- | --- |
| `ewma`, `har`, `har-qlike`, `garch`, `garch-scaled` | One asset | As in the first protocol |
| `har-log` | One asset | HAR on logarithms, with a correction of the level |
| `har-log-pooled` | Its group | The same with one set of coefficients for the group, each asset on its own scale |
| `linear`, `lstm` | Its group | Networks on the same inputs as the transformer |
| `transformer` | Its group | The model in question |

The first seven are the classic models. `har-log-pooled` is there to be fair: without it, a win could come from learning from many assets and not from the transformer.

**One network for each group**, not one for each asset or one for all 50. Fifty networks for each seed do not fit in the budget below. The markets of a group open and close at about the same time and miss about the same days, and those of different groups do not. The network is not told which asset it is looking at.

The networks have the sizes and training settings of the first protocol, with two changes: at most 20 epochs, and training stops after 3 without progress instead of 10. An epoch over 40 assets has 40 times the steps. Both were chosen on simulated prices, and nothing is tuned on real ones.

## Splits

| Run | Window | Role |
| --- | --- | --- |
| `expanding` | Every day so far | Main result |
| `rolling` | The last 1,000 days | Check |

The first forecast comes after 1,000 days. Every model, classic or not, is fitted again every 252 days, about a year, and not every 66 as on Bitcoin. That is what makes the budget possible. In practice a classic model could be fitted every day for free, so this gives the networks no disadvantage and the classic models a small one.

There is no run with 2,000 days before the first forecast. It would leave 974 days for the stocks, too few for the test when errors last for months.

Only the transformer is tested against the others, not every pair of models as on Bitcoin.

Each network runs with seeds 0 to 4. Its loss on a day is the mean loss of the five. No seed, refit or day is dropped.

## How 50 assets give one answer

Markets move together, so 50 assets are not 50 separate pieces of evidence. The rule averages first and tests afterwards. For each horizon, in the main run:

1. For each day and model, take the mean QLIKE over the assets of a group, on the days that all of them have.
2. Take the mean of the three groups, on the days that all three have. Each group counts the same. With a weight per asset, 40 stocks that move together would decide for everything.
3. Compare the transformer with each of the seven classic models with the Diebold-Mariano test of the first protocol, on that one daily series.

Winning and losing are two separate claims, and each has its own 5% chance of being a mistake over the three horizons together. So the p-values of the rule are one-sided, half of the two-sided ones in the tables:

- **The transformer wins** if the test says it is better than each of the seven. The p-value of a win is the largest of the seven, with a Holm correction for the three horizons, and has to be below 5%.
- **It loses** if the test says that some classic model is better than it. The p-value of a loss is the smallest of the seven after a Holm correction for them, with another for the three horizons, and has to be below 5%.
- **Otherwise the data cannot tell.**

The headline says that the transformer is better if it wins at one horizon or more and loses at none, worse if it loses at one or more and wins at none, and both if both happen. The same sentence names any group below whose answer goes against it.

`volforecast.panel` holds this rule and the headline as code. It differs from the first protocol in two ways: there the tests were two-sided, and the horizons were not corrected.

### How often the rule is wrong

The rule was tried on simulated losses of eight models on 50 assets that move together, with the days and groups above. It changed once because of that, before any result: the first version used two-sided tests, made fewer mistakes than it is allowed to and missed most transformers that were a bit better.

| Simulated models | Mean gap in QLIKE | Says it wins | Says it loses |
| --- | ---: | ---: | ---: |
| All equal | 0 | 0% | 2.5% to 3.0% |
| Level with the best rival, the others worse | 0 to the best | 1.2% to 2.8% | 0.2% to 1.0% |
| The transformer a bit better | -0.015 to -0.017 | 20.0% | 0% |
| Better | -0.026 to -0.030 | 97.5% | 0% |
| A bit worse | +0.018 to +0.020 | 0% | 50.0% |
| Worse | +0.038 to +0.042 | 0% | 93.5% |

Each share is that of 400 samples with that answer at one horizon or more. In the first two rows both answers are mistakes, so they should stay under 5%. A gap of 0.015 is easily missed, and at 22 days even one of 0.030 is found in only 41% of the samples. "Cannot tell" does not mean equal, so the write-up gives the interval next to it.

A plain t-test that counts each asset on each day as separate evidence says that the transformer is worse in 84.5% to 90.0% of the samples in which all are equal. That is why the rule averages first.

```bash
uv run python -m volforecast.panel_simulation
```

How noisy real errors are is not known, so these are not the rates on real prices.

### What is reported next to the answer and does not change it

- **Each group on its own**, on all its days, by the same rule, with a Holm correction for the nine cases of three groups and three horizons.
- **How many assets it wins and loses**, at each horizon, by the same rule on each asset, with the Benjamini-Hochberg correction for 50 assets. Of the assets counted, at most 5% are expected to be mistakes.
- **Without each asset.** The averages are taken 50 times, each time without one asset. The models still learned from it. If leaving one out changes the answer, the write-up names it.
- **Each asset with the same weight** instead of each group.
- **Calm and turbulent days**, with the labels of `evaluate.py`, asset by asset.
- **MSE**, divided for each asset by its squared mean variance, because the level of variance is very different from one asset to another.
- **Where a win comes from.** The transformer against `linear` and `lstm`, two-sided, with a Holm correction for those six tests. If it wins and does not beat `linear`, the write-up says that the gain is from the data and not from attention.
- **The `rolling` run**, by the same rule.

A model that is bad and erratic can stop the transformer from winning, because its test does not reject. If that happens, the write-up says which one.

## Budget

The largest refit is the last one of the stocks: 40 assets with 2,764 days each. On simulated prices it takes this much processor time, for one seed:

| Network | Time | Epochs |
| --- | ---: | ---: |
| `linear` | 11 s | 4 |
| `lstm` | 100 s | 5 |
| `transformer` | 296 s | 5 |

```bash
uv run --group neural python -m volforecast.training_cost --assets 40 --days 2764 --seeds 1
```

The main run has 36 refits, 8 of stocks and 14 of each other group. Together they hold 8.7 times the windows of that one, and the check holds 4.0 times. With five seeds, training takes about 5 hours of processor time in the main run and 2.3 in the check. On four cores, and with the forecasts and the classic models, the estimate is an hour and a half for the main run and one hour for the check. Real prices may need more epochs. With all 20 in every fit, training would take three times as long.

If the time runs out, the check waits for the next run and the main run stays whole. The number of seeds, refits and assets does not change once a result has been seen.

## Limits known before the start

- The 40 companies are large today. Those that failed or shrank since 2015 are not there, so nothing here holds for them. That affects both sides of the comparison.
- The variance covers the trading session. For stocks it leaves out the night, when much of the news arrives.
- The network has 5,635 parameters, as on Bitcoin. A larger one might use the extra data better. That would be another experiment.

## What is published

Tables of mean losses, tests and counts, with the [citation](data-sources.md#volare) that VOLARE asks for. Never its files, nor a daily series made from them.
