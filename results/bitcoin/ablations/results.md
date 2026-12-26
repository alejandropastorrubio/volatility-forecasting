# Results on bitcoin data, expanding window

One-minute BTC/USD prices from the Bitstamp exchange, from 1 January 2017 on. Up to 7 January 2025 they come from "Zielak (mczielinski), Bitcoin Historical Data, Kaggle", under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), and after that from "Bitstamp BTC/USD minute data, github.com/ff137/bitstamp-btcusd-minute-data", under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This repository does not hold them. The variance of a day, from midnight to midnight UTC, comes from its 5-minute returns. This is one asset on one exchange, so it says nothing about other markets.

Made with `uv run --group neural python -m volforecast.evaluate --models transformer transformer-no-return transformer-no-variance --baseline transformer --network-seeds 5 --data bitcoin --window expanding`.

The forecasts were made from 27 September 2019 to 30 November 2026.

Each cell is the mean loss minus that of `transformer`, so below zero is better. For MSE it is a percentage of the baseline's loss. The p-value of a Diebold-Mariano test against the baseline is in brackets. It is not corrected for the number of tests in the tables. `pairs.csv` has the same test for every pair of models.

The 95% interval is for the difference over all days. It covers the luck of the days, not the luck of the seeds.

The loss of a network on a day is the mean of the losses of its seeds. The column of seeds shows the difference for the best seed and for the worst, over all days. It is empty for a model with one seed or none.

Turbulent days are the 25% with the highest variance over the month up to the day of the forecast.

The last column says whether the model is in the 90% model confidence set over all days, first with the statistic `max` and then with `range`. A very noisy model can keep a worse one in the first set. The second leaves out good models more often. At 22 days, or when losses are persistent, both leave out a good model more than 10% of the time: see `volforecast.mcs_simulation`.

Warnings in the whole run: none. A model warns when a fit stops before it has converged. Its forecasts are kept.

## BTC/USD, QLIKE (bitcoin data, expanding window)

| Days ahead | Model | All (2622 days) | 95% interval | Best and worst seed | Calm (1966 days) | Turbulent (656 days) | In the 90% set |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | transformer | baseline |  | -0.0081 to +0.0061 | baseline | baseline | yes / yes |
| 1 | transformer-no-return | -0.0035 (0.647) | -0.0198 to +0.0128 | -0.0246 to +0.0150 | +0.0022 (0.738) | -0.0206 (0.270) | yes / yes |
| 1 | transformer-no-variance | +0.2742 (<0.001) | +0.2024 to +0.3460 | +0.2585 to +0.2946 | +0.2555 (<0.001) | +0.3305 (0.030) | no / no |
| 5 | transformer | baseline |  | -0.0037 to +0.0075 | baseline | baseline | yes / yes |
| 5 | transformer-no-return | +0.0077 (0.327) | -0.0088 to +0.0242 | -0.0163 to +0.0296 | +0.0093 (0.222) | +0.0029 (0.876) | yes / yes |
| 5 | transformer-no-variance | +0.1973 (<0.001) | +0.1295 to +0.2650 | +0.1860 to +0.2119 | +0.1806 (0.003) | +0.2473 (0.035) | no / no |
| 22 | transformer | baseline |  | -0.0100 to +0.0104 | baseline | baseline | yes / yes |
| 22 | transformer-no-return | +0.0083 (0.421) | -0.0134 to +0.0300 | -0.0152 to +0.0228 | +0.0072 (0.349) | +0.0115 (0.739) | yes / yes |
| 22 | transformer-no-variance | +0.0830 (0.040) | +0.0044 to +0.1615 | +0.0699 to +0.0927 | +0.0878 (0.126) | +0.0684 (0.014) | no / no |

## BTC/USD, MSE (bitcoin data, expanding window)

| Days ahead | Model | All (2622 days) | 95% interval | Best and worst seed | Calm (1966 days) | Turbulent (656 days) | In the 90% set |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | transformer | baseline |  | -1.9% to +1.5% | baseline | baseline | yes / yes |
| 1 | transformer-no-return | -3.6% (0.137) | -8.5% to +1.3% | -4.8% to -2.7% | -0.9% (0.613) | -4.3% (0.139) | yes / yes |
| 1 | transformer-no-variance | +23.6% (<0.001) | +12.0% to +35.2% | +21.4% to +27.7% | +56.1% (<0.001) | +14.9% (0.042) | no / no |
| 5 | transformer | baseline |  | -2.2% to +1.8% | baseline | baseline | yes / yes |
| 5 | transformer-no-return | -2.2% (0.410) | -8.0% to +3.5% | -4.0% to -0.8% | +0.1% (0.913) | -6.0% (0.378) | yes / yes |
| 5 | transformer-no-variance | +34.5% (<0.001) | +18.5% to +50.5% | +31.4% to +42.0% | +30.7% (0.002) | +40.5% (0.059) | no / no |
| 22 | transformer | baseline |  | -3.0% to +5.2% | baseline | baseline | yes / yes |
| 22 | transformer-no-return | +4.3% (0.332) | -4.9% to +13.5% | +0.1% to +6.4% | +0.1% (0.968) | +11.2% (0.254) | yes / yes |
| 22 | transformer-no-variance | +26.4% (0.059) | -1.2% to +53.9% | +19.1% to +32.4% | +27.8% (0.213) | +24.0% (0.061) | yes / yes |
