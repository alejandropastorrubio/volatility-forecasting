# Results on bitcoin data, expanding window

One-minute BTC/USD prices from the Bitstamp exchange, from 1 January 2017 on. Up to 7 January 2025 they come from "Zielak (mczielinski), Bitcoin Historical Data, Kaggle", under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), and after that from "Bitstamp BTC/USD minute data, github.com/ff137/bitstamp-btcusd-minute-data", under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This repository does not hold them. The variance of a day, from midnight to midnight UTC, comes from its 5-minute returns. This is one asset on one exchange, so it says nothing about other markets.

Made with `uv run --group neural python -m volforecast.evaluate --models ewma har har-qlike garch garch-scaled linear lstm transformer --baseline har --network-seeds 5 --data bitcoin --window expanding`.

The forecasts were made from 27 September 2019 to 30 November 2026.

Each cell is the mean loss minus that of `har`, so below zero is better. For MSE it is a percentage of the baseline's loss. The p-value of a Diebold-Mariano test against the baseline is in brackets. It is not corrected for the number of tests in the tables. `pairs.csv` has the same test for every pair of models.

The 95% interval is for the difference over all days. It covers the luck of the days, not the luck of the seeds.

The loss of a network on a day is the mean of the losses of its seeds. The column of seeds shows the difference for the best seed and for the worst, over all days. It is empty for a model with one seed or none.

Turbulent days are the 25% with the highest variance over the month up to the day of the forecast.

The last column says whether the model is in the 90% model confidence set over all days, first with the statistic `max` and then with `range`. A very noisy model can keep a worse one in the first set. The second leaves out good models more often. At 22 days, or when losses are persistent, both leave out a good model more than 10% of the time: see `volforecast.mcs_simulation`.

Warnings in the whole run: none. A model warns when a fit stops before it has converged. Its forecasts are kept.

## BTC/USD, QLIKE (bitcoin data, expanding window)

| Days ahead | Model | All (2622 days) | 95% interval | Best and worst seed | Calm (1966 days) | Turbulent (656 days) | In the 90% set |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | ewma | +0.0141 (0.546) | -0.0355 to +0.0638 |  | -0.0121 (0.583) | +0.0929 (0.037) | no / no |
| 1 | garch | +0.0293 (0.024) | +0.0047 to +0.0539 |  | +0.0256 (0.024) | +0.0402 (0.300) | no / no |
| 1 | garch-scaled | +0.1028 (<0.001) | +0.0686 to +0.1370 |  | +0.1094 (<0.001) | +0.0829 (<0.001) | no / no |
| 1 | har | baseline |  |  | baseline | baseline | no / no |
| 1 | har-qlike | -0.0623 (<0.001) | -0.0907 to -0.0338 |  | -0.0714 (0.003) | -0.0349 (0.012) | yes / yes |
| 1 | linear | -0.0613 (0.044) | -0.1205 to -0.0021 | -0.0647 to -0.0562 | -0.0818 (0.019) | +0.0002 (0.995) | yes / yes |
| 1 | lstm | -0.0498 (0.016) | -0.0886 to -0.0109 | -0.0572 to -0.0421 | -0.0691 (0.005) | +0.0082 (0.805) | yes / yes |
| 1 | transformer | -0.0235 (0.296) | -0.0705 to +0.0234 | -0.0316 to -0.0174 | -0.0368 (0.125) | +0.0162 (0.552) | no / no |
| 5 | ewma | -0.0335 (0.313) | -0.1028 to +0.0358 |  | -0.0479 (0.261) | +0.0097 (0.679) | yes / yes |
| 5 | garch | -0.0107 (0.366) | -0.0356 to +0.0142 |  | -0.0121 (0.166) | -0.0067 (0.817) | no / no |
| 5 | garch-scaled | +0.0611 (0.003) | +0.0257 to +0.0964 |  | +0.0659 (0.013) | +0.0467 (<0.001) | no / no |
| 5 | har | baseline |  |  | baseline | baseline | no / no |
| 5 | har-qlike | -0.0652 (<0.001) | -0.0943 to -0.0361 |  | -0.0737 (0.003) | -0.0396 (0.012) | yes / yes |
| 5 | linear | -0.0609 (0.015) | -0.1076 to -0.0142 | -0.0647 to -0.0563 | -0.0641 (0.049) | -0.0512 (0.017) | yes / yes |
| 5 | lstm | -0.0675 (0.002) | -0.1043 to -0.0306 | -0.0738 to -0.0567 | -0.0731 (0.014) | -0.0507 (0.033) | yes / yes |
| 5 | transformer | -0.0387 (0.061) | -0.0796 to +0.0021 | -0.0424 to -0.0312 | -0.0402 (0.125) | -0.0343 (0.240) | no / no |
| 22 | ewma | -0.0413 (0.363) | -0.1366 to +0.0539 |  | -0.0557 (0.342) | +0.0019 (0.960) | yes / yes |
| 22 | garch | +0.0082 (0.307) | -0.0086 to +0.0251 |  | +0.0201 (0.013) | -0.0272 (0.134) | no / no |
| 22 | garch-scaled | +0.0938 (<0.001) | +0.0505 to +0.1371 |  | +0.1150 (<0.001) | +0.0303 (0.261) | no / no |
| 22 | har | baseline |  |  | baseline | baseline | no / no |
| 22 | har-qlike | -0.0411 (0.002) | -0.0637 to -0.0185 |  | -0.0525 (0.002) | -0.0070 (0.224) | yes / yes |
| 22 | linear | -0.0588 (0.008) | -0.0990 to -0.0185 | -0.0607 to -0.0555 | -0.0586 (0.039) | -0.0594 (0.016) | yes / yes |
| 22 | lstm | -0.0477 (0.038) | -0.0922 to -0.0032 | -0.0575 to -0.0386 | -0.0537 (0.079) | -0.0296 (0.238) | yes / yes |
| 22 | transformer | -0.0360 (0.152) | -0.0872 to +0.0152 | -0.0459 to -0.0256 | -0.0391 (0.238) | -0.0266 (0.540) | yes / yes |

## BTC/USD, MSE (bitcoin data, expanding window)

| Days ahead | Model | All (2622 days) | 95% interval | Best and worst seed | Calm (1966 days) | Turbulent (656 days) | In the 90% set |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | ewma | +14.5% (0.119) | -4.3% to +33.3% |  | +3.8% (0.187) | +17.6% (0.129) | yes / yes |
| 1 | garch | -14.3% (0.414) | -51.2% to +22.5% |  | +1.4% (0.434) | -18.8% (0.400) | yes / yes |
| 1 | garch-scaled | -11.9% (0.479) | -47.4% to +23.6% |  | +11.2% (0.010) | -18.6% (0.386) | yes / yes |
| 1 | har | baseline |  |  | baseline | baseline | yes / yes |
| 1 | har-qlike | +6.1% (0.101) | -1.4% to +13.5% |  | -2.1% (0.201) | +8.5% (0.073) | yes / yes |
| 1 | linear | +7.8% (0.232) | -5.7% to +21.3% | +6.9% to +9.1% | +1.4% (0.578) | +9.6% (0.215) | yes / yes |
| 1 | lstm | +8.0% (0.351) | -10.0% to +26.0% | +5.3% to +11.0% | -2.8% (0.197) | +11.1% (0.304) | yes / yes |
| 1 | transformer | +9.7% (0.198) | -5.8% to +25.1% | +7.6% to +11.3% | +3.7% (0.183) | +11.4% (0.208) | yes / yes |
| 5 | ewma | +6.7% (0.240) | -5.1% to +18.4% |  | -0.9% (0.753) | +18.5% (0.123) | yes / yes |
| 5 | garch | -2.9% (0.655) | -16.5% to +10.8% |  | -1.1% (0.444) | -5.6% (0.700) | yes / yes |
| 5 | garch-scaled | +19.3% (0.029) | +2.3% to +36.4% |  | +6.5% (0.135) | +39.3% (0.140) | no / no |
| 5 | har | baseline |  |  | baseline | baseline | yes / yes |
| 5 | har-qlike | +14.6% (0.102) | -3.4% to +32.6% |  | -2.5% (0.060) | +41.4% (0.070) | yes / yes |
| 5 | linear | -4.3% (0.064) | -8.9% to +0.3% | -4.9% to -3.4% | +1.9% (0.549) | -14.0% (0.073) | yes / yes |
| 5 | lstm | -3.0% (0.037) | -5.8% to -0.2% | -5.7% to +0.5% | -2.7% (0.141) | -3.5% (0.196) | yes / yes |
| 5 | transformer | +2.4% (0.368) | -3.2% to +8.0% | +0.1% to +4.2% | +2.7% (0.296) | +2.0% (0.697) | yes / yes |
| 22 | ewma | +5.6% (0.622) | -18.6% to +29.8% |  | -11.0% (0.226) | +26.2% (0.182) | yes / yes |
| 22 | garch | -3.1% (0.527) | -13.7% to +7.4% |  | +6.6% (0.007) | -15.2% (0.164) | yes / yes |
| 22 | garch-scaled | +37.3% (0.009) | +11.3% to +63.4% |  | +40.0% (<0.001) | +34.1% (0.251) | no / no |
| 22 | har | baseline |  |  | baseline | baseline | yes / yes |
| 22 | har-qlike | +3.0% (0.530) | -7.2% to +13.2% |  | -7.7% (0.002) | +16.3% (0.084) | yes / yes |
| 22 | linear | -16.0% (0.175) | -40.2% to +8.2% | -17.2% to -14.8% | -1.9% (0.774) | -33.5% (0.185) | yes / yes |
| 22 | lstm | -13.3% (0.112) | -30.1% to +3.6% | -16.7% to -10.9% | -4.9% (0.330) | -23.6% (0.292) | yes / yes |
| 22 | transformer | -9.3% (0.285) | -27.3% to +8.8% | -12.0% to -4.6% | +2.6% (0.707) | -24.0% (0.338) | yes / yes |
