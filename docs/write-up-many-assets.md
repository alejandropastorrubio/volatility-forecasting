# Does a small transformer forecast volatility better on 50 assets?

**No sign of it.** By the rule fixed before the run, the data cannot tell the transformer from the best classic model at 1, 5 or 22 days ahead, neither over all the assets nor in any of the three groups. On average its error is larger than that of the best formula at every horizon. That formula is a regression with four parameters, fitted on logarithms.

**One crash decides how clear the answer can be.** In the spring of 2020 the transformer forecast far too little. Those 52 days hold 71% to 83% of its gap to the best formula, and they are so unusual that the test cannot rule out luck.

## The question

On [Bitcoin](write-up.md) the data could not tell a small transformer from the best simple formula. One asset is little for a network to learn from, and one market says nothing about others. Here the same transformer learns from many assets at once, and the race runs on 40 stocks, five futures and five exchange rates.

The rules were [written down](protocol-many-assets.md) and merged before any two models were compared on these assets. This page says what they are and what came out.

## Data

Daily prices and realised variance from [VOLARE](data-sources.md#volare), a database for research, up to 30 November 2026. Realised variance is the sum of the squared 5-minute returns of a day. Each model forecasts its mean over the next 1, 5 and 22 trading days.

| Group | Assets | First forecast |
| --- | --- | --- |
| Stocks | 40 large US companies | 20 December 2018 |
| Futures | Corn, oil, the S&P 500, gold and natural gas | August or September 2013 |
| Exchange rates | Australian dollar, euro, pound, Canadian dollar and yen, each against the US dollar | 31 July or 1 August 2013 |

Two days of gold in 2009 are left out, because a wrong price is in their variance. A rule that reads only the day itself takes them out. Both are before the first forecast.

## Models

| Side | Models |
| --- | --- |
| Classic formulas | EWMA, HAR, HAR fitted on QLIKE, HAR on logarithms, GARCH(1,1) and its scaled version, each fitted on one asset. HAR on logarithms also in a pooled version, with one set of coefficients for each group |
| Neural networks | The transformer, an LSTM and a linear network, each trained on all the assets of a group at once |

The pooled HAR is there to be fair. Without it, a win of the transformer could come from learning from many assets, and not from being a transformer.

The networks have the same sizes as on Bitcoin, 399, 4,707 and 5,635 parameters, and nothing was tuned on real prices.

## Method

**Walking forward.** Every model starts with 1,000 days, forecasts for a year and is fitted again on all the days so far. In the first fit on stocks a network learns from 37,360 windows of 66 days, and in the last from 107,920. A test changes every later price and checks that no earlier forecast moves, also when the change is in another asset.

**One answer from 50 assets.** Markets move together, so 50 assets are not 50 separate pieces of evidence. The error of each model is averaged over the assets of a group, then over the three groups, day by day. The Diebold-Mariano test runs on that one series. In a simulation in which all models are equal, a plain t-test that counts every asset and day separately says that the transformer is worse in 84.5% to 90.0% of the samples.

**The rule.** At each horizon the transformer wins if it beats all seven classic models, and it loses if one of them beats it. Each claim has a 5% chance of being a mistake over the three horizons together. Otherwise the data cannot tell. In the simulation, a gap of 0.015 in QLIKE is found in 20% of the samples, and one of 0.026 in 97.5%. So "cannot tell" does not mean equal.

QLIKE is the measure of error. It is lowest on average when the forecast is the true expected variance. Lower is better.

## Results

![The gap in error between the transformer and HAR on logarithms. One day ahead, 49 of 50 dots are on the side of the formula, 47 at 5 days and 46 at 22. The 95% interval of the average includes zero at every horizon.](images/error-on-each-asset.png)

Each dot is an asset. Almost all are on the side of the formula: 49 of 50 one day ahead, 47 at 5 days and 46 at 22. That looks like a clear loss and is not one by the rule, because the assets had their bad days together. The interval of the average counts that, and it includes zero.

The table holds the QLIKE of the transformer minus that of each rival, over the 1,974 days that the three groups share. Below zero, the transformer is better. The p-value is in brackets, two-sided and not corrected.

| Rival | 1 day | 5 days | 22 days |
| --- | --- | --- | --- |
| EWMA | -0.021 (0.060) | +0.000 (0.998) | -0.005 (0.486) |
| HAR | +0.013 (0.532) | +0.017 (0.547) | +0.016 (0.595) |
| HAR on QLIKE | +0.028 (0.237) | +0.036 (0.308) | +0.035 (0.319) |
| HAR on logarithms | +0.030 (0.178) | +0.036 (0.247) | +0.036 (0.228) |
| HAR on logarithms, pooled | +0.028 (0.196) | +0.035 (0.259) | +0.035 (0.220) |
| GARCH(1,1) | -0.026 (0.007) | -0.012 (0.347) | -0.003 (0.812) |
| GARCH, scaled | -0.024 (0.017) | -0.008 (0.567) | +0.003 (0.893) |
| Linear network | +0.016 (0.401) | +0.027 (0.374) | +0.028 (0.314) |
| LSTM | +0.010 (0.234) | +0.016 (0.251) | +0.014 (0.207) |

- **Learning from many assets did not change the answer.** The pooled HAR, which learns from the same assets, is not better on average than the one that learns from a single asset.
- **The simpler the network, the smaller its error.** The linear network comes first and the LSTM second at every horizon. None of those gaps is clear either.
- **No group is different.** The closest to a loss is exchange rates one day ahead, with a p-value of 0.75 after the correction for nine cases.
- **No single asset wins or loses** after the correction for 50 assets, and leaving any one out does not change the answer.
- **On calm days the formula is better by a little, and clearly so at 1 and 5 days:** 0.010 (<0.001) and 0.007 (0.003) against HAR on logarithms. The rule does not cover these tests and they are not corrected.

[Every table](../results/volare/expanding/results.md) has the rest, squared error included.

### Why the crash matters so much

This was [asked after seeing the result](../results/volare/expanding/hindsight.md), so it explains and decides nothing. From 15 February to 30 April 2020:

| | 1 day | 5 days | 22 days |
| --- | --- | --- | --- |
| Share of the gap to HAR on logarithms that those 52 days hold | 71% | 83% | 83% |
| The transformer's forecast, divided by what came | 0.67 | 0.50 | 0.40 |
| The same for HAR on logarithms | 0.91 | 0.72 | 0.58 |
| Gap on all the other days | +0.009 | +0.006 | +0.006 |

Nearly every model was too low, and the transformer was the lowest of the ten at every horizon. A likely reason is that a network does not continue a pattern beyond what it has seen, while a regression on logarithms does. For the middle stock, the worst month of the crash had 5.7 times the variance of the worst month before it. That does not explain the exchange rates, where only one of five was above its past. This project has not tested the reason.

Without those days the gap is small, and the rule would say that the transformer loses at 1 and 5 days. So the crash makes the gap larger and the evidence weaker at the same time. Without it, the transformer would still not be ahead.

## Limits

- **The companies are large today.** Those that failed or shrank since 2015 are not in the data, so nothing here holds for them.
- **Stocks only during the session.** The variance leaves out the night, when much of the news arrives.
- **One size of transformer, not tuned.** A larger one might use the extra data better.
- **One fit a year.** In practice a formula can be fitted every day for free. On Bitcoin every model was fitted every 66 days.
- **Two inputs.** All models see daily numbers only, and no model sees the other assets when it forecasts one.
- **Short sessions stay in.** On 11 days the variance is under 5% of the usual one, mostly on holidays. Every model sees the same days.

## Run it again

The data needs a free account at [VOLARE](https://volare.unime.it/), in the environment variables `VOLARE_USERNAME` and `VOLARE_PASSWORD`. [Data sources](data-sources.md#volare) says what happens when the files change.

```bash
# Downloads 43 MB and prints a report
uv run python -m volforecast.volare

# The main run: an hour and forty minutes on four cores
uv run --group neural python -m volforecast.many_assets --data volare --window expanding

# The questions asked in hindsight, and the pictures
uv run --group neural python -m volforecast.many_hindsight results/volare/expanding
uv run python -m volforecast.figures
```

Each network runs with five seeds. The same seeds give the same numbers on the same kind of machine.

The data are from Cipollini, F., Cruciani, G., Gallo, G. M., Insana, A., Otranto, E., & Spagnolo, F. (2026). VOLatility Archive for Realized Estimates (VOLARE). <https://doi.org/10.48550/arXiv.2602.19732>.
