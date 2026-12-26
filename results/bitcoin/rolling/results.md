# Results on bitcoin data, rolling window

One-minute BTC/USD prices from the Bitstamp exchange, from 1 January 2017 on. Up to 7 January 2025 they come from "Zielak (mczielinski), Bitcoin Historical Data, Kaggle", under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), and after that from "Bitstamp BTC/USD minute data, github.com/ff137/bitstamp-btcusd-minute-data", under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This repository does not hold them. The variance of a day, from midnight to midnight UTC, comes from its 5-minute returns. This is one asset on one exchange, so it says nothing about other markets.

Made with `uv run --group neural python -m volforecast.evaluate --models ewma har har-qlike garch garch-scaled linear lstm transformer --baseline har --network-seeds 5 --data bitcoin --window rolling`.

The forecasts were made from 27 September 2019 to 30 November 2026.

Each cell is the mean loss minus that of `har`, so below zero is better. For MSE it is a percentage of the baseline's loss. The p-value of a Diebold-Mariano test against the baseline is in brackets. It is not corrected for the number of tests in the tables. `pairs.csv` has the same test for every pair of models.

The 95% interval is for the difference over all days. It covers the luck of the days, not the luck of the seeds.

The loss of a network on a day is the mean of the losses of its seeds. The column of seeds shows the difference for the best seed and for the worst, over all days. It is empty for a model with one seed or none.

Turbulent days are the 25% with the highest variance over the month up to the day of the forecast.

The last column says whether the model is in the 90% model confidence set over all days, first with the statistic `max` and then with `range`. A very noisy model can keep a worse one in the first set. The second leaves out good models more often. At 22 days, or when losses are persistent, both leave out a good model more than 10% of the time: see `volforecast.mcs_simulation`.

Warnings in the whole run: none. A model warns when a fit stops before it has converged. Its forecasts are kept.

## BTC/USD, QLIKE (bitcoin data, rolling window)

| Days ahead | Model | All (2622 days) | 95% interval | Best and worst seed | Calm (1966 days) | Turbulent (656 days) | In the 90% set |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | ewma | +0.0499 (0.017) | +0.0105 to +0.0892 |  | +0.0308 (0.091) | +0.1069 (0.019) | no / no |
| 1 | garch | +0.0380 (0.014) | +0.0091 to +0.0669 |  | +0.0305 (0.010) | +0.0607 (0.213) | no / no |
| 1 | garch-scaled | +0.0695 (<0.001) | +0.0352 to +0.1038 |  | +0.0626 (0.006) | +0.0902 (0.036) | no / no |
| 1 | har | baseline |  |  | baseline | baseline | yes / no |
| 1 | har-qlike | -0.0367 (0.020) | -0.0666 to -0.0068 |  | -0.0404 (0.044) | -0.0257 (0.049) | yes / yes |
| 1 | linear | +0.0064 (0.783) | -0.0435 to +0.0564 | +0.0025 to +0.0109 | -0.0093 (0.681) | +0.0537 (0.116) | yes / no |
| 1 | lstm | +0.0293 (0.276) | -0.0265 to +0.0851 | +0.0133 to +0.0422 | +0.0227 (0.393) | +0.0489 (0.141) | no / no |
| 1 | transformer | +0.0246 (0.282) | -0.0229 to +0.0721 | +0.0121 to +0.0378 | +0.0143 (0.534) | +0.0553 (0.069) | no / no |
| 5 | ewma | +0.0131 (0.597) | -0.0395 to +0.0657 |  | +0.0089 (0.769) | +0.0258 (0.228) | yes / no |
| 5 | garch | +0.0020 (0.898) | -0.0307 to +0.0346 |  | -0.0011 (0.936) | +0.0112 (0.727) | yes / no |
| 5 | garch-scaled | +0.0291 (0.062) | -0.0017 to +0.0599 |  | +0.0230 (0.192) | +0.0473 (0.031) | yes / no |
| 5 | har | baseline |  |  | baseline | baseline | yes / no |
| 5 | har-qlike | -0.0353 (0.018) | -0.0635 to -0.0071 |  | -0.0369 (0.052) | -0.0304 (0.080) | yes / yes |
| 5 | linear | +0.0017 (0.930) | -0.0404 to +0.0439 | -0.0017 to +0.0055 | +0.0030 (0.900) | -0.0021 (0.926) | yes / no |
| 5 | lstm | +0.0071 (0.758) | -0.0418 to +0.0559 | -0.0050 to +0.0193 | +0.0131 (0.636) | -0.0110 (0.650) | yes / no |
| 5 | transformer | +0.0108 (0.571) | -0.0296 to +0.0511 | +0.0023 to +0.0193 | +0.0142 (0.525) | +0.0007 (0.983) | yes / no |
| 22 | ewma | +0.0095 (0.777) | -0.0619 to +0.0808 |  | +0.0163 (0.700) | -0.0111 (0.505) | yes / yes |
| 22 | garch | -0.0169 (0.182) | -0.0429 to +0.0091 |  | -0.0094 (0.542) | -0.0393 (0.033) | yes / yes |
| 22 | garch-scaled | +0.0115 (0.330) | -0.0132 to +0.0362 |  | +0.0172 (0.306) | -0.0054 (0.814) | yes / yes |
| 22 | har | baseline |  |  | baseline | baseline | yes / no |
| 22 | har-qlike | -0.0229 (0.073) | -0.0483 to +0.0025 |  | -0.0267 (0.108) | -0.0115 (0.185) | yes / yes |
| 22 | linear | -0.0190 (0.483) | -0.0761 to +0.0381 | -0.0206 to -0.0165 | -0.0198 (0.525) | -0.0165 (0.619) | yes / yes |
| 22 | lstm | +0.0174 (0.520) | -0.0398 to +0.0746 | +0.0001 to +0.0394 | +0.0302 (0.396) | -0.0208 (0.466) | yes / yes |
| 22 | transformer | -0.0070 (0.747) | -0.0528 to +0.0389 | -0.0143 to +0.0031 | +0.0001 (0.996) | -0.0282 (0.354) | yes / yes |

## BTC/USD, MSE (bitcoin data, rolling window)

| Days ahead | Model | All (2622 days) | 95% interval | Best and worst seed | Calm (1966 days) | Turbulent (656 days) | In the 90% set |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | ewma | +14.8% (0.112) | -4.0% to +33.7% |  | +5.0% (0.063) | +17.7% (0.128) | yes / yes |
| 1 | garch | -11.9% (0.457) | -45.8% to +21.9% |  | +0.6% (0.759) | -15.5% (0.449) | yes / yes |
| 1 | garch-scaled | -12.0% (0.470) | -46.9% to +23.0% |  | +3.8% (0.261) | -16.5% (0.437) | yes / yes |
| 1 | har | baseline |  |  | baseline | baseline | yes / yes |
| 1 | har-qlike | +5.0% (0.144) | -2.0% to +12.1% |  | -1.9% (0.271) | +7.0% (0.100) | yes / yes |
| 1 | linear | +10.0% (0.118) | -2.9% to +22.9% | +8.5% to +11.7% | +6.7% (0.133) | +10.9% (0.125) | yes / yes |
| 1 | lstm | +12.4% (0.171) | -6.2% to +31.0% | +9.8% to +14.9% | +10.5% (0.064) | +13.0% (0.219) | yes / yes |
| 1 | transformer | +13.9% (0.078) | -1.8% to +29.6% | +11.4% to +18.6% | +6.7% (0.100) | +15.9% (0.083) | yes / yes |
| 5 | ewma | +8.3% (0.125) | -2.7% to +19.3% |  | +1.7% (0.486) | +18.4% (0.118) | yes / yes |
| 5 | garch | -3.7% (0.665) | -22.0% to +14.5% |  | -1.6% (0.322) | -6.9% (0.725) | yes / yes |
| 5 | garch-scaled | +9.9% (0.020) | +1.8% to +17.9% |  | -0.4% (0.897) | +25.6% (0.055) | yes / yes |
| 5 | har | baseline |  |  | baseline | baseline | yes / yes |
| 5 | har-qlike | +13.5% (0.078) | -1.7% to +28.8% |  | -1.1% (0.374) | +35.6% (0.054) | yes / yes |
| 5 | linear | +0.7% (0.857) | -7.7% to +9.1% | -0.3% to +2.0% | +5.2% (0.258) | -6.2% (0.586) | yes / yes |
| 5 | lstm | +5.5% (0.311) | -5.8% to +16.8% | +0.8% to +14.3% | +9.2% (0.171) | -0.0% (0.993) | yes / yes |
| 5 | transformer | +7.0% (0.186) | -3.8% to +17.7% | +3.3% to +13.9% | +4.9% (0.115) | +10.0% (0.401) | yes / yes |
| 22 | ewma | +8.3% (0.366) | -10.9% to +27.6% |  | -1.9% (0.781) | +19.1% (0.208) | yes / yes |
| 22 | garch | -11.3% (0.163) | -27.7% to +5.2% |  | -2.5% (0.544) | -20.6% (0.184) | yes / yes |
| 22 | garch-scaled | +9.0% (0.110) | -2.4% to +20.3% |  | +6.0% (0.404) | +12.2% (0.365) | yes / yes |
| 22 | har | baseline |  |  | baseline | baseline | yes / yes |
| 22 | har-qlike | -2.2% (0.548) | -9.7% to +5.4% |  | -4.5% (0.081) | +0.4% (0.951) | yes / yes |
| 22 | linear | -12.2% (0.428) | -44.7% to +20.2% | -12.8% to -11.1% | +0.9% (0.940) | -26.2% (0.346) | yes / yes |
| 22 | lstm | +9.1% (0.667) | -35.9% to +54.2% | -11.3% to +41.0% | +35.3% (0.236) | -18.7% (0.478) | yes / yes |
| 22 | transformer | -9.6% (0.404) | -33.9% to +14.6% | -11.5% to -6.3% | +6.5% (0.293) | -26.7% (0.311) | yes / yes |
