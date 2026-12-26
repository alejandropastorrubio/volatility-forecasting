# Results on bitcoin data, rolling-2000 window

One-minute BTC/USD prices from the Bitstamp exchange, from 1 January 2017 on. Up to 7 January 2025 they come from "Zielak (mczielinski), Bitcoin Historical Data, Kaggle", under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), and after that from "Bitstamp BTC/USD minute data, github.com/ff137/bitstamp-btcusd-minute-data", under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This repository does not hold them. The variance of a day, from midnight to midnight UTC, comes from its 5-minute returns. This is one asset on one exchange, so it says nothing about other markets.

Made with `uv run --group neural python -m volforecast.evaluate --models ewma har har-qlike garch garch-scaled linear lstm transformer --baseline har --network-seeds 5 --data bitcoin --window rolling-2000`.

The forecasts were made from 23 June 2022 to 30 November 2026.

Each cell is the mean loss minus that of `har`, so below zero is better. For MSE it is a percentage of the baseline's loss. The p-value of a Diebold-Mariano test against the baseline is in brackets. It is not corrected for the number of tests in the tables. `pairs.csv` has the same test for every pair of models.

The 95% interval is for the difference over all days. It covers the luck of the days, not the luck of the seeds.

The loss of a network on a day is the mean of the losses of its seeds. The column of seeds shows the difference for the best seed and for the worst, over all days. It is empty for a model with one seed or none.

Turbulent days are the 25% with the highest variance over the month up to the day of the forecast.

The last column says whether the model is in the 90% model confidence set over all days, first with the statistic `max` and then with `range`. A very noisy model can keep a worse one in the first set. The second leaves out good models more often. At 22 days, or when losses are persistent, both leave out a good model more than 10% of the time: see `volforecast.mcs_simulation`.

Warnings in the whole run: none. A model warns when a fit stops before it has converged. Its forecasts are kept.

## BTC/USD, QLIKE (bitcoin data, rolling-2000 window)

| Days ahead | Model | All (1622 days) | 95% interval | Best and worst seed | Calm (1216 days) | Turbulent (406 days) | In the 90% set |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | ewma | -0.0106 (0.677) | -0.0646 to +0.0435 |  | -0.0219 (0.503) | +0.0233 (0.137) | no / no |
| 1 | garch | +0.0342 (0.028) | +0.0043 to +0.0642 |  | +0.0318 (0.083) | +0.0416 (0.020) | no / no |
| 1 | garch-scaled | +0.0877 (0.002) | +0.0402 to +0.1351 |  | +0.0854 (0.008) | +0.0946 (0.004) | no / no |
| 1 | har | baseline |  |  | baseline | baseline | no / no |
| 1 | har-qlike | -0.0716 (<0.001) | -0.1034 to -0.0398 |  | -0.0847 (<0.001) | -0.0325 (0.018) | no / no |
| 1 | linear | -0.1089 (<0.001) | -0.1549 to -0.0628 | -0.1116 to -0.1059 | -0.1216 (<0.001) | -0.0706 (0.016) | yes / yes |
| 1 | lstm | -0.0634 (0.003) | -0.1010 to -0.0258 | -0.0682 to -0.0553 | -0.0728 (0.009) | -0.0352 (0.028) | no / no |
| 1 | transformer | -0.0504 (0.006) | -0.0836 to -0.0172 | -0.0567 to -0.0422 | -0.0578 (0.017) | -0.0282 (0.087) | no / no |
| 5 | ewma | -0.0672 (0.085) | -0.1454 to +0.0109 |  | -0.0719 (0.179) | -0.0534 (0.003) | yes / yes |
| 5 | garch | -0.0057 (0.705) | -0.0376 to +0.0262 |  | -0.0153 (0.354) | +0.0231 (0.408) | no / no |
| 5 | garch-scaled | +0.0484 (0.021) | +0.0087 to +0.0881 |  | +0.0373 (0.105) | +0.0814 (0.007) | no / no |
| 5 | har | baseline |  |  | baseline | baseline | no / no |
| 5 | har-qlike | -0.0735 (0.002) | -0.1148 to -0.0323 |  | -0.0883 (0.004) | -0.0292 (0.079) | yes / yes |
| 5 | linear | -0.0741 (0.019) | -0.1336 to -0.0146 | -0.0771 to -0.0707 | -0.0808 (0.029) | -0.0539 (0.140) | yes / yes |
| 5 | lstm | -0.0760 (0.009) | -0.1296 to -0.0224 | -0.0854 to -0.0702 | -0.0820 (0.033) | -0.0583 (0.015) | yes / yes |
| 5 | transformer | -0.0448 (0.091) | -0.0978 to +0.0083 | -0.0526 to -0.0384 | -0.0494 (0.132) | -0.0308 (0.302) | no / no |
| 22 | ewma | -0.0927 (0.112) | -0.2106 to +0.0252 |  | -0.0869 (0.278) | -0.1102 (0.005) | yes / yes |
| 22 | garch | -0.0015 (0.894) | -0.0256 to +0.0226 |  | -0.0070 (0.632) | +0.0150 (0.450) | no / no |
| 22 | garch-scaled | +0.0625 (0.005) | +0.0225 to +0.1026 |  | +0.0529 (0.040) | +0.0912 (0.003) | no / no |
| 22 | har | baseline |  |  | baseline | baseline | no / no |
| 22 | har-qlike | -0.0610 (0.013) | -0.1064 to -0.0156 |  | -0.0748 (0.022) | -0.0197 (0.019) | yes / yes |
| 22 | linear | -0.0671 (0.062) | -0.1380 to +0.0039 | -0.0712 to -0.0619 | -0.0734 (0.102) | -0.0482 (0.263) | yes / yes |
| 22 | lstm | -0.0805 (0.027) | -0.1502 to -0.0108 | -0.0921 to -0.0710 | -0.0798 (0.098) | -0.0825 (0.021) | yes / yes |
| 22 | transformer | -0.0525 (0.086) | -0.1137 to +0.0086 | -0.0645 to -0.0456 | -0.0542 (0.150) | -0.0474 (0.176) | no / yes |

## BTC/USD, MSE (bitcoin data, rolling-2000 window)

| Days ahead | Model | All (1622 days) | 95% interval | Best and worst seed | Calm (1216 days) | Turbulent (406 days) | In the 90% set |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | ewma | +8.1% (0.325) | -9.1% to +25.3% |  | +4.7% (0.509) | +15.7% (0.303) | yes / yes |
| 1 | garch | +16.6% (0.029) | +2.1% to +31.2% |  | +14.6% (0.034) | +21.1% (0.080) | no / no |
| 1 | garch-scaled | +45.8% (0.007) | +14.8% to +76.9% |  | +35.5% (0.013) | +68.5% (0.017) | no / no |
| 1 | har | baseline |  |  | baseline | baseline | yes / yes |
| 1 | har-qlike | -3.0% (0.506) | -12.6% to +6.6% |  | -11.2% (<0.001) | +15.1% (0.252) | yes / yes |
| 1 | linear | -6.4% (0.388) | -21.8% to +9.1% | -7.2% to -5.6% | -14.5% (0.018) | +11.6% (0.494) | yes / yes |
| 1 | lstm | -2.5% (0.742) | -18.5% to +13.6% | -7.2% to +1.4% | -6.8% (0.114) | +7.0% (0.711) | yes / yes |
| 1 | transformer | -4.7% (0.422) | -16.9% to +7.6% | -8.9% to +4.0% | -7.5% (0.027) | +1.6% (0.938) | yes / yes |
| 5 | ewma | -24.4% (0.010) | -41.7% to -7.0% |  | -22.6% (0.117) | -27.6% (0.005) | yes / yes |
| 5 | garch | +8.0% (0.294) | -7.9% to +23.9% |  | +3.0% (0.603) | +17.2% (0.271) | no / no |
| 5 | garch-scaled | +53.7% (0.010) | +15.3% to +92.1% |  | +36.9% (0.026) | +84.7% (0.019) | no / no |
| 5 | har | baseline |  |  | baseline | baseline | no / no |
| 5 | har-qlike | -9.8% (0.123) | -22.6% to +3.1% |  | -24.9% (0.002) | +18.2% (0.153) | yes / no |
| 5 | linear | -7.2% (0.566) | -33.6% to +19.3% | -8.8% to -5.6% | -15.5% (0.164) | +8.3% (0.760) | yes / yes |
| 5 | lstm | -14.0% (0.190) | -36.0% to +8.0% | -19.0% to -8.9% | -23.5% (0.024) | +3.4% (0.878) | yes / yes |
| 5 | transformer | -9.8% (0.279) | -28.7% to +9.1% | -16.2% to +4.1% | -11.9% (0.184) | -6.0% (0.750) | yes / no |
| 22 | ewma | -54.6% (0.002) | -85.8% to -23.4% |  | -55.3% (0.037) | -53.4% (0.017) | yes / yes |
| 22 | garch | +9.3% (0.272) | -8.3% to +26.9% |  | +7.1% (0.420) | +12.9% (0.401) | no / no |
| 22 | garch-scaled | +74.1% (0.006) | +25.1% to +123.0% |  | +63.9% (0.021) | +90.8% (0.014) | no / no |
| 22 | har | baseline |  |  | baseline | baseline | no / no |
| 22 | har-qlike | -23.3% (0.003) | -37.2% to -9.4% |  | -34.4% (0.007) | -5.1% (0.403) | no / no |
| 22 | linear | -21.8% (0.234) | -59.8% to +16.1% | -23.8% to -20.1% | -21.3% (0.296) | -22.7% (0.472) | no / no |
| 22 | lstm | -35.4% (0.014) | -62.5% to -8.4% | -37.7% to -33.0% | -37.8% (0.042) | -31.6% (0.152) | no / no |
| 22 | transformer | -19.7% (0.091) | -43.0% to +3.6% | -32.3% to -6.2% | -19.6% (0.160) | -19.8% (0.328) | no / no |
