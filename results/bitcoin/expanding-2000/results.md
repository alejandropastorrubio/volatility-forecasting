# Results on bitcoin data, expanding-2000 window

One-minute BTC/USD prices from the Bitstamp exchange, from 1 January 2017 on. Up to 7 January 2025 they come from "Zielak (mczielinski), Bitcoin Historical Data, Kaggle", under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), and after that from "Bitstamp BTC/USD minute data, github.com/ff137/bitstamp-btcusd-minute-data", under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This repository does not hold them. The variance of a day, from midnight to midnight UTC, comes from its 5-minute returns. This is one asset on one exchange, so it says nothing about other markets.

Made with `uv run --group neural python -m volforecast.evaluate --models ewma har har-qlike garch garch-scaled linear lstm transformer --baseline har --network-seeds 5 --data bitcoin --window expanding-2000`.

The forecasts were made from 23 June 2022 to 30 November 2026.

Each cell is the mean loss minus that of `har`, so below zero is better. For MSE it is a percentage of the baseline's loss. The p-value of a Diebold-Mariano test against the baseline is in brackets. It is not corrected for the number of tests in the tables. `pairs.csv` has the same test for every pair of models.

The 95% interval is for the difference over all days. It covers the luck of the days, not the luck of the seeds.

The loss of a network on a day is the mean of the losses of its seeds. The column of seeds shows the difference for the best seed and for the worst, over all days. It is empty for a model with one seed or none.

Turbulent days are the 25% with the highest variance over the month up to the day of the forecast.

The last column says whether the model is in the 90% model confidence set over all days, first with the statistic `max` and then with `range`. A very noisy model can keep a worse one in the first set. The second leaves out good models more often. At 22 days, or when losses are persistent, both leave out a good model more than 10% of the time: see `volforecast.mcs_simulation`.

Warnings in the whole run: none. A model warns when a fit stops before it has converged. Its forecasts are kept.

## BTC/USD, QLIKE (bitcoin data, expanding-2000 window)

| Days ahead | Model | All (1622 days) | 95% interval | Best and worst seed | Calm (1216 days) | Turbulent (406 days) | In the 90% set |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | ewma | -0.0279 (0.257) | -0.0789 to +0.0231 |  | -0.0391 (0.228) | +0.0058 (0.658) | no / no |
| 1 | garch | +0.0359 (<0.001) | +0.0180 to +0.0538 |  | +0.0377 (0.004) | +0.0305 (0.045) | no / no |
| 1 | garch-scaled | +0.1294 (<0.001) | +0.0943 to +0.1645 |  | +0.1346 (<0.001) | +0.1139 (0.002) | no / no |
| 1 | har | baseline |  |  | baseline | baseline | no / no |
| 1 | har-qlike | -0.0817 (<0.001) | -0.1120 to -0.0515 |  | -0.0946 (<0.001) | -0.0433 (0.009) | no / no |
| 1 | linear | -0.1243 (<0.001) | -0.1713 to -0.0774 | -0.1289 to -0.1223 | -0.1391 (<0.001) | -0.0800 (0.008) | yes / yes |
| 1 | lstm | -0.0832 (<0.001) | -0.1123 to -0.0541 | -0.0864 to -0.0795 | -0.0930 (<0.001) | -0.0538 (0.007) | no / no |
| 1 | transformer | -0.0661 (<0.001) | -0.0893 to -0.0430 | -0.0725 to -0.0591 | -0.0687 (0.001) | -0.0584 (0.006) | no / no |
| 5 | ewma | -0.0915 (0.019) | -0.1654 to -0.0175 |  | -0.0978 (0.070) | -0.0725 (0.003) | yes / yes |
| 5 | garch | -0.0043 (0.600) | -0.0217 to +0.0131 |  | -0.0084 (0.227) | +0.0080 (0.749) | no / no |
| 5 | garch-scaled | +0.0925 (<0.001) | +0.0664 to +0.1186 |  | +0.0906 (<0.001) | +0.0981 (0.002) | no / no |
| 5 | har | baseline |  |  | baseline | baseline | no / no |
| 5 | har-qlike | -0.0859 (<0.001) | -0.1195 to -0.0524 |  | -0.1011 (<0.001) | -0.0405 (0.042) | yes / yes |
| 5 | linear | -0.0993 (0.002) | -0.1532 to -0.0455 | -0.1016 to -0.0976 | -0.1107 (0.003) | -0.0654 (0.107) | yes / yes |
| 5 | lstm | -0.0953 (<0.001) | -0.1333 to -0.0573 | -0.0988 to -0.0879 | -0.1053 (0.001) | -0.0653 (0.042) | yes / yes |
| 5 | transformer | -0.0743 (0.001) | -0.1136 to -0.0351 | -0.0821 to -0.0662 | -0.0772 (0.011) | -0.0657 (0.054) | no / no |
| 22 | ewma | -0.1215 (0.051) | -0.2439 to +0.0008 |  | -0.1154 (0.172) | -0.1398 (0.005) | yes / yes |
| 22 | garch | +0.0203 (0.010) | +0.0059 to +0.0346 |  | +0.0258 (0.007) | +0.0038 (0.826) | no / no |
| 22 | garch-scaled | +0.1366 (<0.001) | +0.1045 to +0.1688 |  | +0.1418 (<0.001) | +0.1210 (0.001) | no / no |
| 22 | har | baseline |  |  | baseline | baseline | no / no |
| 22 | har-qlike | -0.0624 (<0.001) | -0.0892 to -0.0356 |  | -0.0736 (0.002) | -0.0288 (0.003) | no / no |
| 22 | linear | -0.0907 (0.012) | -0.1579 to -0.0235 | -0.0960 to -0.0862 | -0.0981 (0.026) | -0.0687 (0.176) | yes / yes |
| 22 | lstm | -0.0920 (<0.001) | -0.1378 to -0.0463 | -0.1071 to -0.0845 | -0.0968 (0.006) | -0.0778 (0.034) | yes / yes |
| 22 | transformer | -0.0850 (0.007) | -0.1416 to -0.0283 | -0.0968 to -0.0693 | -0.0821 (0.033) | -0.0934 (0.031) | yes / yes |

## BTC/USD, MSE (bitcoin data, expanding-2000 window)

| Days ahead | Model | All (1622 days) | 95% interval | Best and worst seed | Calm (1216 days) | Turbulent (406 days) | In the 90% set |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | ewma | +4.2% (0.571) | -11.6% to +20.1% |  | +2.0% (0.769) | +9.1% (0.515) | yes / yes |
| 1 | garch | +17.2% (0.011) | +4.7% to +29.6% |  | +13.8% (0.010) | +24.4% (0.121) | no / no |
| 1 | garch-scaled | +67.0% (<0.001) | +40.6% to +93.4% |  | +50.8% (<0.001) | +101.5% (0.010) | no / no |
| 1 | har | baseline |  |  | baseline | baseline | yes / no |
| 1 | har-qlike | -5.6% (0.190) | -14.5% to +3.2% |  | -13.3% (<0.001) | +10.7% (0.312) | yes / yes |
| 1 | linear | -8.5% (0.204) | -22.3% to +5.3% | -10.0% to -6.7% | -13.7% (0.009) | +2.7% (0.866) | yes / yes |
| 1 | lstm | -5.6% (0.428) | -20.5% to +9.3% | -10.9% to -0.8% | -9.9% (0.019) | +3.5% (0.831) | yes / yes |
| 1 | transformer | -10.0% (0.013) | -17.5% to -2.5% | -16.3% to -4.4% | -8.2% (0.004) | -13.8% (0.262) | yes / yes |
| 5 | ewma | -30.8% (<0.001) | -45.4% to -16.2% |  | -28.5% (0.038) | -34.9% (0.003) | yes / yes |
| 5 | garch | +9.7% (0.189) | -5.5% to +24.9% |  | +2.9% (0.397) | +22.0% (0.284) | no / no |
| 5 | garch-scaled | +84.3% (<0.001) | +51.9% to +116.6% |  | +62.9% (<0.001) | +122.7% (0.010) | no / no |
| 5 | har | baseline |  |  | baseline | baseline | no / no |
| 5 | har-qlike | -14.1% (0.017) | -25.2% to -3.0% |  | -28.4% (<0.001) | +11.6% (0.273) | yes / no |
| 5 | linear | -14.3% (0.216) | -38.1% to +9.5% | -15.4% to -13.3% | -23.1% (0.027) | +1.5% (0.951) | yes / no |
| 5 | lstm | -18.4% (0.048) | -36.5% to -0.2% | -26.8% to -12.4% | -28.1% (0.001) | -1.0% (0.957) | yes / no |
| 5 | transformer | -15.9% (0.038) | -30.9% to -1.0% | -18.4% to -10.2% | -15.5% (0.054) | -16.7% (0.231) | yes / no |
| 22 | ewma | -61.0% (<0.001) | -89.4% to -32.6% |  | -61.0% (0.017) | -61.1% (0.007) | yes / yes |
| 22 | garch | +17.4% (0.011) | +4.8% to +30.1% |  | +20.7% (0.002) | +12.3% (0.430) | no / no |
| 22 | garch-scaled | +122.8% (<0.001) | +89.1% to +156.6% |  | +125.8% (<0.001) | +118.2% (0.004) | no / no |
| 22 | har | baseline |  |  | baseline | baseline | no / no |
| 22 | har-qlike | -23.6% (<0.001) | -32.0% to -15.1% |  | -33.0% (<0.001) | -8.7% (0.078) | no / no |
| 22 | linear | -29.9% (0.067) | -62.3% to +2.5% | -32.2% to -27.6% | -31.5% (0.075) | -27.4% (0.341) | no / no |
| 22 | lstm | -33.9% (0.005) | -55.1% to -12.7% | -44.9% to -25.7% | -37.2% (0.013) | -28.7% (0.126) | no / no |
| 22 | transformer | -29.5% (0.012) | -51.2% to -7.9% | -35.5% to -23.0% | -26.7% (0.056) | -34.0% (0.059) | no / no |
