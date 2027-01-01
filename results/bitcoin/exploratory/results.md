# Results on bitcoin data, expanding window

One-minute BTC/USD prices from the Bitstamp exchange, from 1 January 2017 on. Up to 7 January 2025 they come from "Zielak (mczielinski), Bitcoin Historical Data, Kaggle", under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), and after that from "Bitstamp BTC/USD minute data, github.com/ff137/bitstamp-btcusd-minute-data", under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This repository does not hold them. The variance of a day, from midnight to midnight UTC, comes from its 5-minute returns. This is one asset on one exchange, so it says nothing about other markets.

**Exploratory: `har-log`, `transformer+har-log`, `transformer-tuned`.** Added when the first answer on these prices was already known. It does not change that answer.

Made with `uv run --group neural python -m volforecast.evaluate --models har har-qlike har-log transformer transformer-tuned transformer+har-log --baseline har-log --network-seeds 5 --data bitcoin --window expanding`.

The forecasts were made from 27 September 2019 to 30 November 2026.

Each cell is the mean loss minus that of `har-log`, so below zero is better. For MSE it is a percentage of the baseline's loss. The p-value of a Diebold-Mariano test against the baseline is in brackets. It is not corrected for the number of tests in the tables. `pairs.csv` has the same test for every pair of models.

The 95% interval is for the difference over all days. It covers the luck of the days, not the luck of the seeds.

The loss of a network on a day is the mean of the losses of its seeds. The column of seeds shows the difference for the best seed and for the worst, over all days. It is empty for a model with one seed or none.

Turbulent days are the 25% with the highest variance over the month up to the day of the forecast.

The last column says whether the model is in the 90% model confidence set over all days, first with the statistic `max` and then with `range`. A very noisy model can keep a worse one in the first set. The second leaves out good models more often. At 22 days, or when losses are persistent, both leave out a good model more than 10% of the time: see `volforecast.mcs_simulation`.

Warnings in the whole run: none. A model warns when a fit stops before it has converged. Its forecasts are kept.

## BTC/USD, QLIKE (bitcoin data, expanding window)

| Days ahead | Model | All (2622 days) | 95% interval | Best and worst seed | Calm (1966 days) | Turbulent (656 days) | In the 90% set |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | har | +0.0702 (0.002) | +0.0305 to +0.1100 |  | +0.0861 (0.005) | +0.0227 (0.047) | no / no |
| 1 | har-log | baseline |  |  | baseline | baseline | yes / yes |
| 1 | har-qlike | +0.0080 (0.231) | -0.0058 to +0.0218 |  | +0.0148 (0.090) | -0.0122 (0.040) | yes / yes |
| 1 | transformer | +0.0467 (0.059) | -0.0021 to +0.0955 | +0.0386 to +0.0528 | +0.0493 (0.070) | +0.0389 (0.205) | no / no |
| 1 | transformer+har-log | +0.0089 (0.403) | -0.0134 to +0.0311 | +0.0053 to +0.0121 | +0.0149 (0.282) | -0.0093 (0.131) | yes / yes |
| 1 | transformer-tuned | +0.0292 (0.108) | -0.0075 to +0.0659 | +0.0215 to +0.0349 | +0.0336 (0.121) | +0.0160 (0.356) | no / no |
| 5 | har | +0.0729 (0.002) | +0.0337 to +0.1120 |  | +0.0875 (0.004) | +0.0291 (0.076) | no / no |
| 5 | har-log | baseline |  |  | baseline | baseline | yes / yes |
| 5 | har-qlike | +0.0077 (0.191) | -0.0044 to +0.0199 |  | +0.0138 (0.071) | -0.0106 (0.112) | yes / yes |
| 5 | transformer | +0.0342 (0.069) | -0.0032 to +0.0715 | +0.0305 to +0.0417 | +0.0473 (0.037) | -0.0052 (0.858) | no / no |
| 5 | transformer+har-log | +0.0024 (0.741) | -0.0129 to +0.0177 | -0.0010 to +0.0066 | +0.0111 (0.242) | -0.0237 (0.064) | yes / yes |
| 5 | transformer-tuned | +0.0227 (0.124) | -0.0072 to +0.0526 | +0.0169 to +0.0327 | +0.0367 (0.060) | -0.0192 (0.373) | yes / yes |
| 22 | har | +0.0595 (0.007) | +0.0191 to +0.1000 |  | +0.0785 (0.007) | +0.0026 (0.838) | no / no |
| 22 | har-log | baseline |  |  | baseline | baseline | yes / yes |
| 22 | har-qlike | +0.0184 (0.110) | -0.0048 to +0.0417 |  | +0.0261 (0.075) | -0.0044 (0.750) | yes / no |
| 22 | transformer | +0.0236 (0.218) | -0.0159 to +0.0631 | +0.0136 to +0.0339 | +0.0395 (0.151) | -0.0240 (0.614) | yes / yes |
| 22 | transformer+har-log | -0.0018 (0.779) | -0.0157 to +0.0120 | -0.0079 to +0.0028 | +0.0085 (0.403) | -0.0328 (0.066) | yes / yes |
| 22 | transformer-tuned | +0.0126 (0.403) | -0.0191 to +0.0444 | +0.0028 to +0.0267 | +0.0339 (0.160) | -0.0509 (0.030) | yes / yes |

## BTC/USD, MSE (bitcoin data, expanding window)

| Days ahead | Model | All (2622 days) | 95% interval | Best and worst seed | Calm (1966 days) | Turbulent (656 days) | In the 90% set |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | har | +0.4% (0.347) | -0.5% to +1.4% |  | +3.6% (0.009) | -0.4% (0.514) | yes / yes |
| 1 | har-log | baseline |  |  | baseline | baseline | yes / yes |
| 1 | har-qlike | +6.5% (0.074) | -0.7% to +13.8% |  | +1.4% (0.198) | +8.0% (0.086) | yes / yes |
| 1 | transformer | +10.1% (0.165) | -4.8% to +25.1% | +8.1% to +11.7% | +7.4% (0.032) | +10.9% (0.203) | yes / yes |
| 1 | transformer+har-log | -0.1% (0.939) | -1.6% to +1.5% | -0.9% to +0.8% | +1.8% (0.161) | -0.6% (0.429) | yes / yes |
| 1 | transformer-tuned | +6.9% (0.211) | -4.5% to +18.2% | +6.1% to +7.4% | +5.4% (0.054) | +7.3% (0.253) | yes / yes |
| 5 | har | +5.1% (0.106) | -1.3% to +11.5% |  | +4.6% (0.019) | +5.9% (0.333) | yes / yes |
| 5 | har-log | baseline |  |  | baseline | baseline | yes / yes |
| 5 | har-qlike | +20.5% (0.089) | -3.6% to +44.6% |  | +2.0% (0.063) | +49.7% (0.094) | yes / yes |
| 5 | transformer | +7.6% (0.119) | -2.3% to +17.6% | +5.3% to +9.5% | +7.4% (0.058) | +8.0% (0.366) | yes / yes |
| 5 | transformer+har-log | -2.6% (0.130) | -6.1% to +0.9% | -3.6% to -1.3% | +2.3% (0.187) | -10.2% (0.090) | yes / yes |
| 5 | transformer-tuned | +4.5% (0.152) | -1.9% to +11.0% | +3.2% to +6.0% | +6.0% (0.080) | +2.2% (0.671) | yes / yes |
| 22 | har | +10.9% (0.169) | -5.3% to +27.2% |  | +11.6% (0.016) | +10.1% (0.466) | yes / yes |
| 22 | har-log | baseline |  |  | baseline | baseline | yes / yes |
| 22 | har-qlike | +14.3% (0.161) | -6.6% to +35.1% |  | +3.0% (0.260) | +28.1% (0.172) | yes / yes |
| 22 | transformer | +0.6% (0.895) | -9.6% to +10.9% | -2.4% to +5.8% | +14.5% (0.123) | -16.3% (0.312) | yes / yes |
| 22 | transformer+har-log | -7.0% (0.049) | -14.0% to -0.1% | -8.4% to -4.4% | +4.1% (0.343) | -20.5% (0.085) | yes / yes |
| 22 | transformer-tuned | -2.7% (0.462) | -10.4% to +5.0% | -4.8% to +2.0% | +12.9% (0.119) | -21.7% (0.127) | yes / yes |
