# Does a small transformer forecast Bitcoin's volatility better than simple formulas?

**No, as far as these data can tell.** Over 2,622 days the transformer is not clearly better or worse than the classic models at 1, 5 or 22 days ahead. At 1 and 5 days it does a little worse on average than a regression with four parameters, once that regression is fitted on the same loss as the network. The gap is within what chance can produce. In three more runs with other training days it never wins, and in two of them it loses at 1 and 5 days.

**What did matter was the loss.** Fitting the same regression on QLIKE, a loss made for volatility, instead of least squares improved it clearly on that loss at every horizon.

## The question

Volatility is how much a price moves, up or down. Risk limits, option prices and position sizes all depend on a forecast of it. Formulas with one to four parameters have done that job well for decades. It is often claimed that neural networks do it better.

Three mistakes make such a claim easy to get by accident: the model sees a little of the future, the rivals are weak, or luck is taken for skill. This project is built around avoiding them. The comparison was [written down](protocol.md) and committed before any two models were compared on real prices.

## Data

One-minute BTC/USD prices from the Bitstamp exchange, from 1 January 2017 to 22 December 2026: 3,643 complete days. A minute without a trade repeats the last price: 8% of the minutes of 2017 and under 4% of every later year. [Data sources](data-sources.md) explains the choice, the licences and the checks.

The quantity to forecast is realised variance: the sum of the squared 5-minute returns of a day. It is a much sharper measure of a day's volatility than the single return from open to close. Each model forecasts its mean over the next 1, 5 and 22 days. Bitcoin trades every day, so these are calendar days.

## Models

Every model gets the same table of past days, and nothing after the day of the forecast.

| Model | Idea | Parameters |
| --- | --- | ---: |
| EWMA | Average of past variance where recent days weigh more | 0 fitted |
| HAR | Regression on the mean variance of the last day, week and month | 4 per horizon |
| HAR on QLIKE | The same regression, fitted on the loss that judges it | 4 per horizon |
| GARCH(1,1) | Variance follows its last value and the last squared daily return | 3 |
| GARCH, scaled | The same, moved to the average level of realised variance | 3, plus a ratio |
| Linear network | One linear layer on the last 66 days | 399 |
| LSTM | A recurrent network on the last 66 days | 4,707 |
| Transformer | Two attention layers on the last 66 days | 5,635 |

Two of the classic models are there to be fair to that side:

- **HAR on QLIKE.** The networks are trained on QLIKE, the loss that decides the comparison. The usual HAR is fitted by least squares. If a network beat only that one, the reason could be the loss and not the network.
- **GARCH, scaled.** GARCH learns from daily returns. On these prices, realised variance is 21% higher on average than the squared daily return, so plain GARCH should forecast too low. It turned out not to, as the results explain.

The networks read two numbers per day: the log of the variance, and the daily return divided by the square root of that variance. Their sizes and training settings were chosen on simulated prices, and the main results use them unchanged. A section near the end tries other sizes.

## Method

**Walking forward.** The first forecast is made with 1,000 days of history. Every 66 days each model is fitted again on all the days so far. Between fits its parameters stay fixed and the data moves on. That gives 2,622 forecast days per horizon, from 27 September 2019 to 30 November 2026.

**No look-ahead, and a test for it.** The code that runs the models hands each one a copy of the past and nothing else. On simulated prices, a test then changes every price after a given day and requires all forecasts up to that day to stay the same.

**Losses.** QLIKE decides. It is log(forecast) + realised / forecast, and it is lowest on average when the forecast is the true expected variance, even though each day's measure is noisy. It looks at the ratio of the two, so calm and turbulent days count alike. The mean squared error is reported as well, but a handful of extreme days dominates it.

**Seeds.** A network trained twice with different random numbers gives different forecasts. Each one is trained with five seeds, and its loss on a day is the mean of the five. That is what somebody who trains it once gets on average.

**Luck.** The Diebold-Mariano test asks if the gap between two models could be chance. The hard part is that forecast errors last: a model that is too high today tends to be too high tomorrow, so 2,622 days hold much less evidence than 2,622 independent ones. The table comes from a simulation with 2,500 days and errors that last for a season. It holds the share of samples in which each version calls two equally good models different, one day ahead, and the share in which it finds a small real gap when errors last for weeks. The first should be 5%.

| Version of the test | Equal models called different | Small gap found |
| --- | ---: | ---: |
| Textbook | 53% | 98% |
| This project, until the day of the results | 23% | 91% |
| This project, as used here | 5% | 85% |

The last step was a [cap on one setting](../src/volforecast/dm.py). It was chosen on simulated losses, and pushed to GitHub before any two models were compared on real prices. The 5% is for 2,500 days. With 1,000 it is 10%, so in the two runs below with 1,622 days the test may still reject somewhat too often. The command is `uv run python -m volforecast.dm_simulation`.

**The rule.** At each horizon the transformer wins if it beats all five classic models and each test rejects equality at the 5% level. It loses if one of them beats it, after a correction for five tests. Otherwise the data cannot tell.

## Results

![QLIKE of each model minus that of the transformer, with 95% intervals. The regression fitted on QLIKE, the linear network and the LSTM are left of zero, which means better than the transformer.](images/transformer-against-others.png)

The table holds the QLIKE of the transformer minus that of each rival. Below zero, the transformer is better. The p-value is in brackets.

| Rival | 1 day | 5 days | 22 days |
| --- | --- | --- | --- |
| EWMA | -0.038 (0.017) | -0.005 (0.780) | +0.005 (0.834) |
| HAR | -0.024 (0.296) | -0.039 (0.061) | -0.036 (0.152) |
| HAR on QLIKE | +0.039 (0.068) | +0.026 (0.077) | +0.005 (0.765) |
| GARCH(1,1) | -0.053 (0.086) | -0.028 (0.291) | -0.044 (0.168) |
| GARCH, scaled | -0.126 (0.003) | -0.100 (0.011) | -0.130 (0.010) |
| Linear network | +0.038 (0.019) | +0.022 (0.051) | +0.023 (0.288) |
| LSTM | +0.026 (0.034) | +0.029 (0.009) | +0.012 (0.099) |

To give the numbers a scale: a forecast that is always a third too high costs 0.038 more than an exact one.

**The answer by the rule is "the data cannot tell" at all three horizons.** The transformer does not win, because HAR on QLIKE has the lower mean each time. At 22 days EWMA does too, by as little. It does not lose either, because no test against a classic model that beats it is clear enough. The evidence for a win, as the protocol defines it, is a p-value of 1 at every horizon, before and after the correction for three horizons.

**At one day ahead that answer is close to a loss.** It depends on the cap on the test, described above. The cap was not chosen for its effect here, because no result existed. But with the test as it was before, the transformer loses to HAR on QLIKE at one day (p-value 0.038 after the correction for five tests, against 0.204). Nothing changes at 5 and 22 days. The transformer is also outside the 90% model confidence set at 1 and 5 days, while HAR on QLIKE is in it at every horizon.

**Changing the loss gained more than changing the model at 1 and 5 days.** The transformer has a lower QLIKE than the usual HAR, by 0.024 to 0.039. That alone could pass for a small win of the network. But HAR on QLIKE beats the usual HAR by 0.062, 0.065 and 0.041, with p-values below 0.001, below 0.001 and 0.002. It has the same three inputs and four parameters. At 22 days the two gains are about equal. All of this holds for QLIKE. On squared error, HAR on QLIKE is 3% to 15% worse than the usual one, though not clearly.

**The simpler networks did no worse.** The linear network and the LSTM have a lower mean QLIKE than the transformer at every horizon. The rule does not cover these six tests and they are not corrected, so read them as a hint. In this run, neither of them beats HAR on QLIKE clearly at any horizon.

**Calm and turbulent days.** On calm days the transformer is behind HAR on QLIKE by 0.035 (0.087), 0.033 (0.048) and 0.013 (0.575) at 1, 5 and 22 days. On turbulent days it is behind by 0.051 (0.140) and 0.005 (0.843) at 1 and 5 days, and ahead by 0.020 (0.618) at 22. So it is not clearly better in either kind of period. These p-values are not corrected.

**Scaling GARCH was a mistake.** It was meant to remove a handicap, and it made the forecasts clearly worse. Plain GARCH turned out to forecast too high already, at one day ahead 28% above the squared returns it is made for and 16% above realised variance. The ratio learned in training, 1.37 falling to 1.22, is also above that of the forecast days, 1.10. So scaling adds to the error. The scaled version forecasts 48% too high at one day.

**Most of the gap at one day comes from 2020.** Without that year the transformer is 0.015 behind HAR on QLIKE at one day and not 0.039, and slightly ahead at 22 days.

**Squared error says little.** Almost every model is in the 90% model confidence set on that loss, because a few extreme days decide it.

**Seeds.** Two seeds of the transformer differ by up to 0.014 at one day ahead, and by up to 0.020 at 22. That is smaller than most gaps in the table, but a comparison with one seed could still have moved a close result.

The questions about the test, the years, the level of the forecasts and GARCH were asked after seeing the results. [In hindsight](../results/bitcoin/expanding/hindsight.md) has those numbers and the command behind them.

### Do the checks agree?

The protocol fixed three more runs, with other training days. The table holds the QLIKE of the transformer minus that of HAR on QLIKE, the best classic model at 1 and 5 days in the main run, with the p-value, and the answer of the rule.

| Run | Trained on | Days | 1 day | 5 days | 22 days |
| --- | --- | ---: | --- | --- | --- |
| Main | Every day so far, 1,000 or more | 2,622 | +0.039 (0.068), cannot tell | +0.026 (0.077), cannot tell | +0.005 (0.765), cannot tell |
| Rolling | The last 1,000 days | 2,622 | +0.061 (0.010), **loses** | +0.046 (0.006), **loses** | +0.016 (0.228), cannot tell |
| Expanding, 2,000 | Every day so far, 2,000 or more | 1,622 | +0.016 (0.136), cannot tell | +0.012 (0.160), cannot tell | -0.023 (0.233), cannot tell |
| Rolling, 2,000 | The last 2,000 days | 1,622 | +0.021 (0.029), **loses** | +0.029 (0.005), **loses** | +0.009 (0.554), cannot tell |

**The transformer wins in none of the twelve cases and loses in four.** The main run stays the main one, so the answer is still "cannot tell". At 1 and 5 days, the doubt that is left is between a tie and a loss. The four losses are not four separate pieces of evidence, because the runs share most of their days. The one with 1,000 rolling days at one day ahead is also borderline: on the days that all runs share it becomes "cannot tell".

**At 22 days nothing is settled.** The intervals are wide, and the best classic model changes. In three of the four runs it is EWMA, which fits nothing. The transformer minus EWMA is +0.005 (0.834) in the main run, and +0.037 (0.344) and +0.040 (0.264) in the two runs with 2,000 days.

**More history did not help the transformer clearly.** On the 1,622 days that all runs share, its QLIKE with 2,000 rolling days instead of 1,000 is 0.001 lower at one day, 0.015 higher at 5 days and 0.041 higher at 22. No test was planned for that comparison, so it is only a description.

**HAR on QLIKE beats the usual HAR in all four runs** on QLIKE, by 0.023 to 0.086. The p-value is below 0.05 in eleven of the twelve cases, and 0.073 in the other.

**The simplest network is the one to watch.** In both runs with 2,000 days the linear network beats HAR on QLIKE at one day ahead, by 0.043 (0.001) and 0.037 (0.005). With the last 1,000 days it is behind instead, by 0.043 (0.076). It is a single linear layer on the logs of past variance and the scaled returns, with 399 parameters for the three horizons. Both runs judge the same days, so they are closer to one piece of evidence than to two. The rule does not cover these tests and they are not corrected.

### Which input matters?

The transformer was trained again without each of its two inputs, on the days and seeds of the main run. The table holds the QLIKE of the full version minus that of the smaller one, so below zero the input helps. The p-value is in brackets, after Holm's correction for the six tests.

| Without | 1 day | 5 days | 22 days |
| --- | --- | --- | --- |
| The log of the variance | -0.274 (<0.001) | -0.197 (<0.001) | -0.083 (0.161) |
| The scaled return | +0.004 (0.982) | -0.008 (0.982) | -0.008 (0.982) |

**Past variance does the work.** By the rule of the protocol it helps at 1 and 5 days. At 22 days the gap points the same way and is not clear after the correction.

**The return adds nothing that can be seen here.** In shares, volatility tends to rise more after a fall than after a rise. A model that reads the sign of the return could use that. For Bitcoin, on these days, this transformer shows no gain from it. The return is divided by the square root of the day's variance, so it carries the direction of the move and not its size.

## Two ideas after the first answer

**This section is exploratory.** Both ideas came after the answer above was known, on the same days, and neither changes it. Nothing here is corrected for the number of tests.

1. **A transformer of another size.** Nine sizes were compared on the first 1,000 days only, before the first day that judges anything. The winner has one layer and a width of 32, with 10,915 parameters. The size used in the main results, two layers and a width of 16, came last of the nine. The choice was close: the second size was behind by 0.002 in QLIKE.
2. **The average of two forecasts,** that of the main transformer and that of HAR on logarithms, a regression that was not in the first comparison either.

The table holds the QLIKE of each one minus that of HAR on logarithms, which had the lowest QLIKE of the six models in this run at 1 and 5 days. Above zero is worse. The p-value is in brackets.

| | 1 day | 5 days | 22 days |
| --- | --- | --- | --- |
| Transformer, as in the main results | +0.047 (0.059) | +0.034 (0.069) | +0.024 (0.218) |
| Transformer, size chosen on the first days | +0.029 (0.108) | +0.023 (0.124) | +0.013 (0.403) |
| Average of the main transformer and HAR on logarithms | +0.009 (0.403) | +0.002 (0.741) | -0.002 (0.779) |

- **The chosen size did a little better than the main one,** by 0.018 (0.033), 0.011 (0.094) and 0.011 (0.384). Only the first gap would pass a single test. On average it is still behind the regression.
- **On QLIKE, averaging did not improve on the regression alone.** The average does better than the transformer, by 0.038 (0.014) at 1 day and 0.032 (0.013) at 5, and cannot be told from the regression.
- **On squared error it looks better.** There the average is ahead of the regression at every horizon, by 0.1% (0.939), 2.6% (0.130) and 7.0% (0.049). A few extreme days dominate that measure, and it does not decide here. It is a reason to look again on other data, not a result.

HAR on logarithms also beats the usual HAR, by 0.070 (0.002), 0.073 (0.002) and 0.060 (0.007) in QLIKE. It is fitted by least squares on logarithms. So fitting on QLIKE is not the only way to the gain that the first part of this page describes.

[The tables](../results/bitcoin/exploratory/results.md), and [the nine sizes](../results/bitcoin/exploratory/sizes.csv).

## Limits

- **One asset on one exchange.** Bitcoin trades day and night, without an opening or closing auction. A result here says nothing about shares or currencies. [The same race on 50 assets](write-up-many-assets.md) came later, with the same answer.
- **One size of transformer, not tuned, in the main results.** The exploratory section compares nine sizes on the first 1,000 days, up to 28,003 parameters, and runs the best one. One trained on many assets at once has not been tried on Bitcoin. On 50 other assets it [could not be told apart from the best formula](write-up-many-assets.md) either.
- **Two inputs.** All models see daily numbers only. A network that reads the intraday path directly is a different question.
- **The measure is an estimate.** Realised variance from 5-minute returns is noisy and carries some noise of the trading itself. All models are judged by the same measure.
- **The licence of the prices** is not fully clear, as [data sources](data-sources.md) explains, so the repository publishes no prices and no daily series.

## Run it again

Install [uv](https://docs.astral.sh/uv/getting-started/installation/). The first command also downloads the prices, 150 MB. The four runs take about two hours on four cores. Each writes its tables to a folder of `results/bitcoin`.

```bash
for window in expanding rolling expanding-2000 rolling-2000; do
  uv run --group neural python -m volforecast.evaluate --data bitcoin --window $window \
    --network-seeds 5 --models ewma har har-qlike garch garch-scaled linear lstm transformer
done

# The answer by the rule, for any run
uv run python -m volforecast.verdict results/bitcoin/expanding/pairs.csv

# The two runs with 1,000 days, on the days that all runs share
for window in expanding rolling; do
  uv run --group neural python -m volforecast.evaluate --data bitcoin --window $window \
    --network-seeds 5 --models ewma har har-qlike garch garch-scaled linear lstm transformer \
    --since 2022-06-23 --forecasts results/bitcoin/$window/forecasts.csv
done

# The ablations: about one more hour. The folder matters, or they replace the main tables
uv run --group neural python -m volforecast.evaluate --data bitcoin --window expanding \
  --network-seeds 5 --baseline transformer --out results/bitcoin/ablations \
  --models transformer transformer-no-return transformer-no-variance
uv run python -m volforecast.verdict results/bitcoin/ablations/pairs.csv --ablations

# The two ideas after the first answer: about an hour
uv run --group neural python -m volforecast.sizes --data bitcoin
uv run --group neural python -m volforecast.evaluate --data bitcoin --window expanding \
  --network-seeds 5 --baseline har-log --out results/bitcoin/exploratory \
  --models har har-qlike har-log transformer transformer-tuned transformer+har-log

# The figure and the pictures of the README, and the questions asked in hindsight
uv run python -m volforecast.figures
uv run python -m volforecast.hindsight results/bitcoin/expanding/forecasts.csv
```

The same seeds give the same numbers on the same kind of machine. On another one the last digits of the networks can differ.
