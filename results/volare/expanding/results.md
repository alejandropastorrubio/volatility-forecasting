# Results on 50 assets, VOLARE data, expanding window

Daily prices and 5-minute realised variance of 40 US stocks, five futures and five exchange rates, up to 30 November 2026, from VOLARE: Cipollini, F., Cruciani, G., Gallo, G. M., Insana, A., Otranto, E., & Spagnolo, F. (2026). VOLatility Archive for Realized Estimates (VOLARE). <https://doi.org/10.48550/arXiv.2602.19732>. This repository does not hold them.

Made with `uv run --group neural python -m volforecast.many_assets --data volare --window expanding --network-seeds 5`. The rules are in [the protocol](../../../docs/protocol-many-assets.md).

## The answer

**The transformer cannot be told apart from the best classic model.**

QLIKE is the measure of error, averaged over the assets of each group and then over the groups. `Lowest classic` is the classic model with the lowest error. The p-values are corrected as the protocol says.

| Days ahead | Answer | Lowest classic | p of a win | p of a loss |
| --- | --- | --- | --- | --- |
| 1 | the data cannot tell | `har-log` | 1.000 | 1.000 |
| 5 | the data cannot tell | `har-log` | 1.000 | 1.000 |
| 22 | the data cannot tell | `har-log` | 1.000 | 1.000 |

## The transformer against each model

QLIKE of the transformer minus that of the other model, with the p-value of the Diebold-Mariano test in brackets, not corrected. Below zero, the transformer is better. All 1,974 days that the three groups share.

| Other model | 1 day | 5 days | 22 days |
| --- | --- | --- | --- |
| `ewma` | -0.0210 (0.060) | +0.0000 (0.998) | -0.0054 (0.486) |
| `har` | +0.0128 (0.532) | +0.0174 (0.547) | +0.0160 (0.595) |
| `har-qlike` | +0.0276 (0.237) | +0.0356 (0.308) | +0.0355 (0.319) |
| `har-log` | +0.0298 (0.178) | +0.0358 (0.247) | +0.0363 (0.228) |
| `har-log-pooled` | +0.0284 (0.196) | +0.0347 (0.259) | +0.0352 (0.220) |
| `garch` | -0.0260 (0.007) | -0.0121 (0.347) | -0.0033 (0.812) |
| `garch-scaled` | -0.0238 (0.017) | -0.0085 (0.567) | +0.0027 (0.893) |
| `linear` | +0.0162 (0.401) | +0.0266 (0.374) | +0.0282 (0.314) |
| `lstm` | +0.0095 (0.234) | +0.0161 (0.251) | +0.0142 (0.207) |

## Each group

The same rule in each group on its own, corrected for the nine cases. The difference is with the lowest classic model.

| Group | 1 day | 5 days | 22 days |
| --- | --- | --- | --- |
| stocks (1,974 days) | cannot tell, +0.0307 to `har-log` | cannot tell, +0.0467 to `har-log-pooled` | cannot tell, +0.0443 to `har-log-pooled` |
| futures (3,368 days) | cannot tell, +0.0345 to `har-log` | cannot tell, +0.0376 to `har-log` | cannot tell, +0.0410 to `har-log` |
| forex (3,432 days) | cannot tell, +0.0071 to `har-log` | cannot tell, +0.0064 to `har-log` | cannot tell, +0.0043 to `har-log` |
| all assets (1,974 days) | cannot tell, +0.0304 to `har-log` | cannot tell, +0.0431 to `har-log-pooled` | cannot tell, +0.0416 to `har-log-pooled` |

`all assets` gives each asset the same weight, so it is mostly stocks.

## Asset by asset

The number of assets on which the transformer wins and loses by the same rule, with the Benjamini-Hochberg correction for the number of assets.

| Group | 1 day | 5 days | 22 days |
| --- | --- | --- | --- |
| stocks (40) | wins 0, loses 0 | wins 0, loses 0 | wins 0, loses 0 |
| futures (5) | wins 0, loses 0 | wins 0, loses 0 | wins 0, loses 0 |
| forex (5) | wins 0, loses 0 | wins 0, loses 0 | wins 0, loses 0 |

Clear or not, this is on how many assets the mean error of the transformer is larger than that of the classic model with the lowest error over all groups, which is in brackets: 49 of 50 at 1 day (`har-log`), 47 of 50 at 5 days (`har-log`), 46 of 50 at 22 days (`har-log`). Each asset uses all of its own days here, not only the shared ones.

Leaving out any one asset does not change the answer at any horizon.

## Calm and turbulent days

A day of an asset is turbulent if the variance of the month up to it is among the highest 25%. Differences in QLIKE, as above.

| Other model | 1 day, calm | 1 day, turbulent | 5 days, calm | 5 days, turbulent | 22 days, calm | 22 days, turbulent |
| --- | --- | --- | --- | --- | --- | --- |
| `ewma` | -0.0262 (0.001) | -0.0063 (0.900) | -0.0194 (0.052) | +0.0553 (0.549) | -0.0385 (0.274) | +0.0887 (0.405) |
| `har` | -0.0066 (0.002) | +0.0678 (0.408) | -0.0113 (<0.001) | +0.0988 (0.397) | -0.0143 (0.011) | +0.1020 (0.397) |
| `har-qlike` | +0.0083 (0.002) | +0.0825 (0.350) | +0.0048 (0.029) | +0.1230 (0.348) | +0.0039 (0.078) | +0.1251 (0.364) |
| `har-log` | +0.0104 (<0.001) | +0.0848 (0.317) | +0.0065 (0.003) | +0.1188 (0.318) | +0.0060 (0.073) | +0.1223 (0.309) |
| `har-log-pooled` | +0.0089 (<0.001) | +0.0837 (0.319) | +0.0053 (0.032) | +0.1178 (0.319) | +0.0054 (0.177) | +0.1199 (0.304) |
| `garch` | -0.0283 (<0.001) | -0.0192 (0.612) | -0.0236 (0.010) | +0.0206 (0.761) | -0.0223 (0.144) | +0.0505 (0.576) |
| `garch-scaled` | -0.0286 (<0.001) | -0.0100 (0.809) | -0.0224 (0.006) | +0.0309 (0.675) | -0.0175 (0.049) | +0.0598 (0.531) |
| `linear` | -0.0019 (0.333) | +0.0675 (0.374) | -0.0025 (0.198) | +0.1092 (0.350) | -0.0022 (0.585) | +0.1146 (0.325) |
| `lstm` | +0.0023 (0.197) | +0.0301 (0.334) | +0.0034 (0.061) | +0.0520 (0.325) | +0.0041 (0.116) | +0.0431 (0.314) |

## Where a gain would come from

The transformer against the two simpler networks, which learned from the same assets. The p-values here have a Holm correction for the six tests.

| Other model | 1 day | 5 days | 22 days |
| --- | --- | --- | --- |
| `linear` | +0.0162 (1.000) | +0.0266 (1.000) | +0.0282 (1.000) |
| `lstm` | +0.0095 (1.000) | +0.0161 (1.000) | +0.0142 (1.000) |

## Squared error

MSE of the transformer minus that of the other model. The squared error of each asset is divided by its squared mean variance.

| Other model | 1 day | 5 days | 22 days |
| --- | --- | --- | --- |
| `ewma` | +0.3767 (0.520) | +0.1610 (0.582) | -0.7191 (0.336) |
| `har` | +0.0228 (0.916) | +0.1227 (0.605) | -0.5877 (0.348) |
| `har-qlike` | -0.3851 (0.256) | -0.3271 (0.320) | -1.3648 (0.304) |
| `har-log` | +1.4511 (0.334) | +1.0302 (0.324) | +0.3261 (0.284) |
| `har-log-pooled` | +1.4798 (0.334) | +1.0022 (0.325) | +0.3360 (0.287) |
| `garch` | +0.5577 (0.465) | +0.2738 (0.540) | -0.3134 (0.284) |
| `garch-scaled` | +0.5514 (0.480) | +0.2585 (0.573) | -0.3359 (0.256) |
| `linear` | +1.1290 (0.343) | +0.8791 (0.336) | +0.3464 (0.315) |
| `lstm` | +0.1765 (0.340) | +0.1587 (0.292) | +0.0794 (0.209) |

## Every model

Mean QLIKE, the range of the network seeds, and whether the model is in the 90% model confidence set, first with the statistic `max` and then with `range`.

| Days ahead | Model | QLIKE | Seeds | In the 90% set | Warnings |
| --- | --- | --- | --- | --- | --- |
| 1 | `har-log` | -8.1801 |  | yes / yes |  |
| 1 | `har-log-pooled` | -8.1787 |  | yes / no |  |
| 1 | `har-qlike` | -8.1779 |  | yes / yes |  |
| 1 | `linear` | -8.1665 | -8.1677 to -8.1650 | yes / no |  |
| 1 | `har` | -8.1631 |  | yes / no |  |
| 1 | `lstm` | -8.1598 | -8.1622 to -8.1554 | yes / no |  |
| 1 | `transformer` | -8.1503 | -8.1538 to -8.1481 | yes / yes |  |
| 1 | `ewma` | -8.1293 |  | no / no |  |
| 1 | `garch-scaled` | -8.1265 |  | no / no |  |
| 1 | `garch` | -8.1243 |  | no / no |  |
| 5 | `har-log` | -8.1325 |  | yes / yes |  |
| 5 | `har-qlike` | -8.1323 |  | yes / yes |  |
| 5 | `har-log-pooled` | -8.1313 |  | yes / yes |  |
| 5 | `linear` | -8.1233 | -8.1253 to -8.1215 | yes / no |  |
| 5 | `har` | -8.1141 |  | yes / no |  |
| 5 | `lstm` | -8.1128 | -8.1160 to -8.1074 | yes / yes |  |
| 5 | `ewma` | -8.0967 |  | no / no |  |
| 5 | `transformer` | -8.0967 | -8.0987 to -8.0953 | yes / yes |  |
| 5 | `garch-scaled` | -8.0882 |  | no / no |  |
| 5 | `garch` | -8.0846 |  | no / no |  |
| 22 | `har-log` | -8.0345 |  | yes / yes |  |
| 22 | `har-qlike` | -8.0337 |  | yes / yes |  |
| 22 | `har-log-pooled` | -8.0335 |  | yes / yes |  |
| 22 | `linear` | -8.0264 | -8.0282 to -8.0250 | yes / no |  |
| 22 | `har` | -8.0143 |  | yes / no |  |
| 22 | `lstm` | -8.0125 | -8.0163 to -8.0033 | yes / yes |  |
| 22 | `garch-scaled` | -8.0009 |  | no / no |  |
| 22 | `transformer` | -7.9982 | -8.0017 to -7.9949 | yes / yes |  |
| 22 | `garch` | -7.9949 |  | no / no |  |
| 22 | `ewma` | -7.9929 |  | yes / yes |  |

`tests.csv` has the 95% intervals and every scope and period. `answers.csv` has the rule applied to each scope and asset.
