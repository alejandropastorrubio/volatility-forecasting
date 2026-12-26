# Results on bitcoin data, expanding window

One-minute BTC/USD prices from the Bitstamp exchange, from 1 January 2017 on. Up to 7 January 2025 they come from "Zielak (mczielinski), Bitcoin Historical Data, Kaggle", under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), and after that from "Bitstamp BTC/USD minute data, github.com/ff137/bitstamp-btcusd-minute-data", under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This repository does not hold them. The variance of a day, from midnight to midnight UTC, comes from its 5-minute returns. This is one asset on one exchange, so it says nothing about other markets.

Made with `uv run --group neural python -m volforecast.evaluate --models ewma har har-qlike garch garch-scaled linear lstm transformer --baseline har --network-seeds 5 --data bitcoin --window expanding --since 2022-06-23`.

The forecasts were made from 23 June 2022 to 30 November 2026.

Each cell is the mean loss minus that of `har`, so below zero is better. For MSE it is a percentage of the baseline's loss. The p-value of a Diebold-Mariano test against the baseline is in brackets. It is not corrected for the number of tests in the tables. `pairs.csv` has the same test for every pair of models.

The 95% interval is for the difference over all days. It covers the luck of the days, not the luck of the seeds.

The loss of a network on a day is the mean of the losses of its seeds. The column of seeds shows the difference for the best seed and for the worst, over all days. It is empty for a model with one seed or none.

The last column says whether the model is in the 90% model confidence set over all days, first with the statistic `max` and then with `range`. A very noisy model can keep a worse one in the first set. The second leaves out good models more often. At 22 days, or when losses are persistent, both leave out a good model more than 10% of the time: see `volforecast.mcs_simulation`.

Warnings in the whole run: none. A model warns when a fit stops before it has converged. Its forecasts are kept.

## BTC/USD, QLIKE (bitcoin data, expanding window)

| Days ahead | Model | All (1622 days) | 95% interval | Best and worst seed | In the 90% set |
| --- | --- | --- | --- | --- | --- |
| 1 | ewma | -0.0276 (0.261) | -0.0785 to +0.0234 |  | no / no |
| 1 | garch | +0.0360 (<0.001) | +0.0178 to +0.0541 |  | no / no |
| 1 | garch-scaled | +0.1295 (<0.001) | +0.0941 to +0.1648 |  | no / no |
| 1 | har | baseline |  |  | no / no |
| 1 | har-qlike | -0.0819 (<0.001) | -0.1123 to -0.0514 |  | no / no |
| 1 | linear | -0.1241 (<0.001) | -0.1710 to -0.0771 | -0.1264 to -0.1202 | yes / yes |
| 1 | lstm | -0.0850 (<0.001) | -0.1163 to -0.0537 | -0.0934 to -0.0778 | no / no |
| 1 | transformer | -0.0710 (<0.001) | -0.0936 to -0.0483 | -0.0768 to -0.0675 | no / no |
| 5 | ewma | -0.0912 (0.020) | -0.1651 to -0.0173 |  | yes / yes |
| 5 | garch | -0.0043 (0.596) | -0.0217 to +0.0130 |  | no / no |
| 5 | garch-scaled | +0.0925 (<0.001) | +0.0662 to +0.1188 |  | no / no |
| 5 | har | baseline |  |  | no / no |
| 5 | har-qlike | -0.0858 (<0.001) | -0.1196 to -0.0521 |  | yes / no |
| 5 | linear | -0.1003 (0.001) | -0.1528 to -0.0478 | -0.1043 to -0.0975 | yes / yes |
| 5 | lstm | -0.0973 (<0.001) | -0.1352 to -0.0594 | -0.1030 to -0.0930 | yes / yes |
| 5 | transformer | -0.0788 (<0.001) | -0.1174 to -0.0402 | -0.0839 to -0.0727 | yes / no |
| 22 | ewma | -0.1217 (0.051) | -0.2440 to +0.0005 |  | yes / yes |
| 22 | garch | +0.0201 (0.010) | +0.0057 to +0.0344 |  | no / no |
| 22 | garch-scaled | +0.1364 (<0.001) | +0.1041 to +0.1687 |  | no / no |
| 22 | har | baseline |  |  | no / no |
| 22 | har-qlike | -0.0623 (<0.001) | -0.0894 to -0.0353 |  | no / no |
| 22 | linear | -0.0903 (0.009) | -0.1530 to -0.0276 | -0.0925 to -0.0884 | yes / yes |
| 22 | lstm | -0.0930 (<0.001) | -0.1397 to -0.0464 | -0.1067 to -0.0823 | yes / yes |
| 22 | transformer | -0.0892 (0.006) | -0.1473 to -0.0310 | -0.1024 to -0.0775 | yes / yes |

## BTC/USD, MSE (bitcoin data, expanding window)

| Days ahead | Model | All (1622 days) | 95% interval | Best and worst seed | In the 90% set |
| --- | --- | --- | --- | --- | --- |
| 1 | ewma | +4.3% (0.568) | -11.6% to +20.2% |  | yes / yes |
| 1 | garch | +17.2% (0.011) | +4.8% to +29.6% |  | no / no |
| 1 | garch-scaled | +67.1% (<0.001) | +40.8% to +93.5% |  | no / no |
| 1 | har | baseline |  |  | yes / no |
| 1 | har-qlike | -5.6% (0.188) | -14.4% to +3.1% |  | yes / yes |
| 1 | linear | -9.5% (0.142) | -22.6% to +3.7% | -11.0% to -7.9% | yes / yes |
| 1 | lstm | -6.7% (0.279) | -19.6% to +6.2% | -13.6% to -3.8% | yes / yes |
| 1 | transformer | -8.5% (0.021) | -15.4% to -1.5% | -14.4% to -2.9% | yes / yes |
| 5 | ewma | -30.7% (<0.001) | -45.4% to -16.1% |  | yes / yes |
| 5 | garch | +9.8% (0.183) | -5.3% to +24.8% |  | no / no |
| 5 | garch-scaled | +84.5% (<0.001) | +52.1% to +116.8% |  | no / no |
| 5 | har | baseline |  |  | no / no |
| 5 | har-qlike | -13.9% (0.018) | -25.1% to -2.8% |  | yes / no |
| 5 | linear | -15.4% (0.157) | -37.6% to +6.8% | -16.9% to -12.5% | yes / yes |
| 5 | lstm | -19.7% (0.012) | -34.1% to -5.3% | -23.5% to -16.5% | yes / yes |
| 5 | transformer | -16.9% (0.031) | -32.0% to -1.8% | -23.4% to -11.8% | yes / yes |
| 22 | ewma | -61.1% (<0.001) | -89.6% to -32.6% |  | yes / yes |
| 22 | garch | +17.2% (0.012) | +4.6% to +29.8% |  | no / no |
| 22 | garch-scaled | +122.5% (<0.001) | +88.6% to +156.3% |  | no / no |
| 22 | har | baseline |  |  | no / no |
| 22 | har-qlike | -23.5% (<0.001) | -32.0% to -15.0% |  | no / no |
| 22 | linear | -29.8% (0.065) | -61.6% to +2.1% | -30.3% to -28.5% | yes / no |
| 22 | lstm | -36.3% (<0.001) | -53.2% to -19.4% | -42.1% to -32.9% | yes / no |
| 22 | transformer | -29.9% (0.021) | -54.4% to -5.3% | -42.9% to -22.4% | yes / no |
