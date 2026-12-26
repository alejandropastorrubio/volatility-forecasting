# Results on bitcoin data, rolling window

One-minute BTC/USD prices from the Bitstamp exchange, from 1 January 2017 on. Up to 7 January 2025 they come from "Zielak (mczielinski), Bitcoin Historical Data, Kaggle", under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), and after that from "Bitstamp BTC/USD minute data, github.com/ff137/bitstamp-btcusd-minute-data", under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This repository does not hold them. The variance of a day, from midnight to midnight UTC, comes from its 5-minute returns. This is one asset on one exchange, so it says nothing about other markets.

Made with `uv run --group neural python -m volforecast.evaluate --models ewma har har-qlike garch garch-scaled linear lstm transformer --baseline har --network-seeds 5 --data bitcoin --window rolling --since 2022-06-23`.

The forecasts were made from 23 June 2022 to 30 November 2026.

Each cell is the mean loss minus that of `har`, so below zero is better. For MSE it is a percentage of the baseline's loss. The p-value of a Diebold-Mariano test against the baseline is in brackets. It is not corrected for the number of tests in the tables. `pairs.csv` has the same test for every pair of models.

The 95% interval is for the difference over all days. It covers the luck of the days, not the luck of the seeds.

The loss of a network on a day is the mean of the losses of its seeds. The column of seeds shows the difference for the best seed and for the worst, over all days. It is empty for a model with one seed or none.

The last column says whether the model is in the 90% model confidence set over all days, first with the statistic `max` and then with `range`. A very noisy model can keep a worse one in the first set. The second leaves out good models more often. At 22 days, or when losses are persistent, both leave out a good model more than 10% of the time: see `volforecast.mcs_simulation`.

Warnings in the whole run: none. A model warns when a fit stops before it has converged. Its forecasts are kept.

## BTC/USD, QLIKE (bitcoin data, rolling window)

| Days ahead | Model | All (1622 days) | 95% interval | Best and worst seed | In the 90% set |
| --- | --- | --- | --- | --- | --- |
| 1 | ewma | +0.0244 (0.233) | -0.0179 to +0.0667 |  | no / no |
| 1 | garch | +0.0342 (<0.001) | +0.0183 to +0.0502 |  | no / no |
| 1 | garch-scaled | +0.0637 (0.001) | +0.0298 to +0.0976 |  | no / no |
| 1 | har | baseline |  |  | yes / no |
| 1 | har-qlike | -0.0460 (0.027) | -0.0857 to -0.0063 |  | yes / yes |
| 1 | linear | -0.0383 (0.072) | -0.0804 to +0.0039 | -0.0408 to -0.0347 | yes / yes |
| 1 | lstm | -0.0092 (0.660) | -0.0537 to +0.0353 | -0.0172 to +0.0046 | yes / no |
| 1 | transformer | -0.0147 (0.385) | -0.0502 to +0.0208 | -0.0265 to +0.0027 | yes / no |
| 5 | ewma | -0.0184 (0.497) | -0.0757 to +0.0389 |  | yes / yes |
| 5 | garch | +0.0050 (0.708) | -0.0232 to +0.0331 |  | yes / no |
| 5 | garch-scaled | +0.0338 (0.012) | +0.0088 to +0.0589 |  | no / no |
| 5 | har | baseline |  |  | yes / no |
| 5 | har-qlike | -0.0423 (0.029) | -0.0793 to -0.0053 |  | yes / yes |
| 5 | linear | -0.0180 (0.480) | -0.0717 to +0.0357 | -0.0198 to -0.0159 | yes / yes |
| 5 | lstm | -0.0230 (0.395) | -0.0799 to +0.0339 | -0.0353 to -0.0107 | yes / yes |
| 5 | transformer | -0.0113 (0.628) | -0.0607 to +0.0381 | -0.0263 to +0.0073 | yes / no |
| 22 | ewma | -0.0254 (0.544) | -0.1139 to +0.0631 |  | yes / yes |
| 22 | garch | -0.0132 (0.311) | -0.0403 to +0.0139 |  | yes / yes |
| 22 | garch-scaled | +0.0191 (0.008) | +0.0059 to +0.0324 |  | no / no |
| 22 | har | baseline |  |  | yes / no |
| 22 | har-qlike | -0.0304 (0.087) | -0.0659 to +0.0052 |  | yes / yes |
| 22 | linear | -0.0375 (0.247) | -0.1047 to +0.0297 | -0.0386 to -0.0370 | yes / yes |
| 22 | lstm | -0.0195 (0.548) | -0.0882 to +0.0492 | -0.0365 to +0.0033 | yes / yes |
| 22 | transformer | -0.0257 (0.377) | -0.0868 to +0.0354 | -0.0402 to -0.0053 | yes / yes |

## BTC/USD, MSE (bitcoin data, rolling window)

| Days ahead | Model | All (1622 days) | 95% interval | Best and worst seed | In the 90% set |
| --- | --- | --- | --- | --- | --- |
| 1 | ewma | +11.3% (0.155) | -4.9% to +27.4% |  | yes / yes |
| 1 | garch | +8.7% (0.243) | -6.7% to +24.1% |  | yes / yes |
| 1 | garch-scaled | +23.0% (0.072) | -2.4% to +48.3% |  | no / no |
| 1 | har | baseline |  |  | yes / yes |
| 1 | har-qlike | -4.2% (0.245) | -11.7% to +3.3% |  | yes / yes |
| 1 | linear | +3.4% (0.632) | -11.6% to +18.4% | +3.0% to +3.8% | yes / yes |
| 1 | lstm | +3.7% (0.593) | -10.9% to +18.2% | -0.0% to +8.0% | yes / yes |
| 1 | transformer | -0.9% (0.845) | -10.7% to +8.9% | -4.7% to +4.2% | yes / yes |
| 5 | ewma | -10.6% (0.244) | -29.6% to +8.3% |  | yes / yes |
| 5 | garch | +1.1% (0.820) | -8.8% to +10.9% |  | yes / yes |
| 5 | garch-scaled | +25.4% (0.025) | +3.7% to +47.0% |  | no / no |
| 5 | har | baseline |  |  | yes / yes |
| 5 | har-qlike | -4.2% (0.408) | -14.9% to +6.5% |  | yes / yes |
| 5 | linear | -1.4% (0.901) | -25.7% to +22.8% | -1.5% to -1.4% | yes / yes |
| 5 | lstm | -5.5% (0.556) | -25.4% to +14.4% | -10.6% to +0.1% | yes / yes |
| 5 | transformer | -1.5% (0.885) | -23.2% to +20.3% | -10.7% to +9.5% | yes / yes |
| 22 | ewma | -37.2% (0.108) | -84.0% to +9.5% |  | yes / yes |
| 22 | garch | -14.1% (0.106) | -31.7% to +3.5% |  | yes / yes |
| 22 | garch-scaled | +21.8% (0.018) | +4.4% to +39.2% |  | no / no |
| 22 | har | baseline |  |  | yes / no |
| 22 | har-qlike | -19.1% (0.060) | -39.2% to +1.0% |  | yes / yes |
| 22 | linear | -31.8% (0.157) | -77.8% to +14.1% | -32.5% to -31.5% | yes / yes |
| 22 | lstm | -13.0% (0.484) | -52.1% to +26.2% | -25.4% to +2.4% | yes / yes |
| 22 | transformer | -14.5% (0.410) | -51.7% to +22.6% | -24.1% to +2.8% | yes / yes |
