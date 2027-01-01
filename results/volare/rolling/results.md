# Results on 50 assets, VOLARE data, rolling window

Daily prices and 5-minute realised variance of 40 US stocks, five futures and five exchange rates, up to 30 November 2026, from VOLARE: Cipollini, F., Cruciani, G., Gallo, G. M., Insana, A., Otranto, E., & Spagnolo, F. (2026). VOLatility Archive for Realized Estimates (VOLARE). <https://doi.org/10.48550/arXiv.2602.19732>. This repository does not hold them.

Made with `uv run --group neural python -m volforecast.many_assets --data volare --window rolling --network-seeds 5`. The rules are in [the protocol](../../../docs/protocol-many-assets.md).

## The answer

**The transformer cannot be told apart from the best classic model.**

QLIKE is the measure of error, averaged over the assets of each group and then over the groups. `Lowest classic` is the classic model with the lowest error. The p-values are corrected as the protocol says.

| Days ahead | Answer | Lowest classic | p of a win | p of a loss |
| --- | --- | --- | --- | --- |
| 1 | the data cannot tell | `har-log` | 1.000 | 0.749 |
| 5 | the data cannot tell | `har-log-pooled` | 1.000 | 0.749 |
| 22 | the data cannot tell | `har-log-pooled` | 1.000 | 0.572 |

## The transformer against each model

QLIKE of the transformer minus that of the other model, with the p-value of the Diebold-Mariano test in brackets, not corrected. Below zero, the transformer is better. All 1,974 days that the three groups share.

| Other model | 1 day | 5 days | 22 days |
| --- | --- | --- | --- |
| `ewma` | +0.0289 (0.401) | +0.0425 (0.262) | +0.0369 (0.055) |
| `har` | +0.0561 (0.232) | +0.0515 (0.301) | +0.0320 (0.433) |
| `har-qlike` | +0.0752 (0.126) | +0.0746 (0.168) | +0.0583 (0.191) |
| `har-log` | +0.0778 (0.107) | +0.0740 (0.140) | +0.0588 (0.130) |
| `har-log-pooled` | +0.0774 (0.110) | +0.0748 (0.141) | +0.0650 (0.101) |
| `garch` | +0.0122 (0.659) | +0.0181 (0.509) | +0.0227 (0.306) |
| `garch-scaled` | +0.0116 (0.687) | +0.0182 (0.535) | +0.0235 (0.373) |
| `linear` | +0.0504 (0.255) | +0.0527 (0.270) | +0.0358 (0.315) |
| `lstm` | +0.0424 (0.200) | +0.0405 (0.185) | +0.0294 (0.102) |

## Each group

The same rule in each group on its own, corrected for the nine cases. The difference is with the lowest classic model.

| Group | 1 day | 5 days | 22 days |
| --- | --- | --- | --- |
| stocks (1,974 days) | cannot tell, +0.0436 to `har-log-pooled` | cannot tell, +0.0507 to `har-log-pooled` | cannot tell, +0.0362 to `har-log-pooled` |
| futures (3,368 days) | cannot tell, +0.1011 to `har-log` | cannot tell, +0.0961 to `har-log` | cannot tell, +0.0893 to `har-log-pooled` |
| forex (3,432 days) | cannot tell, +0.0265 to `har-log-pooled` | cannot tell, +0.0207 to `har-log-pooled` | cannot tell, +0.0144 to `har-log-pooled` |
| all assets (1,974 days) | cannot tell, +0.0538 to `har-log-pooled` | cannot tell, +0.0579 to `har-log-pooled` | cannot tell, +0.0449 to `har-log-pooled` |

`all assets` gives each asset the same weight, so it is mostly stocks.

## Asset by asset

The number of assets on which the transformer wins and loses by the same rule, with the Benjamini-Hochberg correction for the number of assets.

| Group | 1 day | 5 days | 22 days |
| --- | --- | --- | --- |
| stocks (40) | wins 0, loses 0 | wins 0, loses 0 | wins 0, loses 0 |
| futures (5) | wins 0, loses 0 | wins 0, loses 0 | wins 0, loses 0 |
| forex (5) | wins 0, loses 0 | wins 0, loses 0 | wins 0, loses 0 |

Clear or not, this is on how many assets the mean error of the transformer is larger than that of the classic model with the lowest error over all groups, which is in brackets: 50 of 50 at 1 day (`har-log`), 49 of 50 at 5 days (`har-log-pooled`), 50 of 50 at 22 days (`har-log-pooled`). Each asset uses all of its own days here, not only the shared ones.

Leaving out any one asset does not change the answer at any horizon.

## Calm and turbulent days

A day of an asset is turbulent if the variance of the month up to it is among the highest 25%. Differences in QLIKE, as above.

| Other model | 1 day, calm | 1 day, turbulent | 5 days, calm | 5 days, turbulent | 22 days, calm | 22 days, turbulent |
| --- | --- | --- | --- | --- | --- | --- |
| `ewma` | -0.0091 (0.256) | +0.1367 (0.341) | -0.0021 (0.840) | +0.1689 (0.304) | -0.0136 (0.699) | +0.1802 (0.218) |
| `har` | +0.0047 (0.117) | +0.2021 (0.261) | -0.0015 (0.796) | +0.2021 (0.293) | -0.0147 (0.281) | +0.1645 (0.312) |
| `har-qlike` | +0.0242 (<0.001) | +0.2197 (0.232) | +0.0207 (<0.001) | +0.2276 (0.258) | +0.0124 (0.121) | +0.1885 (0.278) |
| `har-log` | +0.0267 (<0.001) | +0.2228 (0.217) | +0.0225 (<0.001) | +0.2201 (0.243) | +0.0179 (0.037) | +0.1749 (0.250) |
| `har-log-pooled` | +0.0258 (<0.001) | +0.2239 (0.216) | +0.0218 (<0.001) | +0.2253 (0.237) | +0.0204 (0.023) | +0.1916 (0.212) |
| `garch` | -0.0167 (0.019) | +0.0940 (0.423) | -0.0120 (0.191) | +0.1034 (0.414) | -0.0085 (0.617) | +0.1111 (0.370) |
| `garch-scaled` | -0.0202 (0.002) | +0.1017 (0.396) | -0.0150 (0.081) | +0.1122 (0.390) | -0.0101 (0.442) | +0.1189 (0.350) |
| `linear` | +0.0019 (0.610) | +0.1879 (0.270) | +0.0022 (0.653) | +0.1961 (0.288) | -0.0057 (0.549) | +0.1535 (0.324) |
| `lstm` | +0.0063 (0.076) | +0.1448 (0.241) | +0.0083 (0.070) | +0.1319 (0.242) | +0.0075 (0.279) | +0.0917 (0.163) |

## Where a gain would come from

The transformer against the two simpler networks, which learned from the same assets. The p-values here have a Holm correction for the six tests.

| Other model | 1 day | 5 days | 22 days |
| --- | --- | --- | --- |
| `linear` | +0.0504 (0.925) | +0.0527 (0.925) | +0.0358 (0.925) |
| `lstm` | +0.0424 (0.925) | +0.0405 (0.925) | +0.0294 (0.613) |

## Squared error

MSE of the transformer minus that of the other model. The squared error of each asset is divided by its squared mean variance.

| Other model | 1 day | 5 days | 22 days |
| --- | --- | --- | --- |
| `ewma` | +0.8649 (0.325) | +0.4279 (0.338) | -0.5878 (0.400) |
| `har` | +1.1956 (0.283) | +0.4222 (0.356) | -0.8610 (0.351) |
| `har-qlike` | +0.5158 (0.417) | +0.2746 (0.541) | -0.8941 (0.320) |
| `har-log` | +1.9526 (0.287) | +1.2678 (0.292) | +0.4192 (0.262) |
| `har-log-pooled` | +1.9602 (0.287) | +1.2607 (0.291) | +0.4446 (0.240) |
| `garch` | +1.1208 (0.340) | +0.6759 (0.376) | +0.0315 (0.851) |
| `garch-scaled` | +1.1193 (0.350) | +0.6835 (0.390) | +0.0436 (0.817) |
| `linear` | +1.4682 (0.298) | +0.9987 (0.312) | +0.4002 (0.324) |
| `lstm` | +0.5126 (0.235) | +0.3424 (0.248) | +0.1451 (0.201) |

## Every model

Mean QLIKE, the range of the network seeds, and whether the model is in the 90% model confidence set, first with the statistic `max` and then with `range`.

| Days ahead | Model | QLIKE | Seeds | In the 90% set | Warnings |
| --- | --- | --- | --- | --- | --- |
| 1 | `har-log` | -8.1782 |  | yes / yes |  |
| 1 | `har-log-pooled` | -8.1779 |  | yes / yes |  |
| 1 | `har-qlike` | -8.1756 |  | no / yes |  |
| 1 | `har` | -8.1566 |  | no / no |  |
| 1 | `linear` | -8.1508 | -8.1527 to -8.1487 | no / no |  |
| 1 | `lstm` | -8.1428 | -8.1475 to -8.1396 | no / no |  |
| 1 | `ewma` | -8.1293 |  | no / no |  |
| 1 | `garch` | -8.1126 |  | no / no |  |
| 1 | `garch-scaled` | -8.1120 |  | no / no |  |
| 1 | `transformer` | -8.1004 | -8.1070 to -8.0969 | no / no |  |
| 5 | `har-log-pooled` | -8.1291 |  | yes / yes |  |
| 5 | `har-qlike` | -8.1288 |  | yes / yes |  |
| 5 | `har-log` | -8.1282 |  | yes / yes |  |
| 5 | `linear` | -8.1070 | -8.1082 to -8.1057 | yes / no |  |
| 5 | `har` | -8.1058 |  | yes / no |  |
| 5 | `ewma` | -8.0967 |  | yes / no |  |
| 5 | `lstm` | -8.0947 | -8.1030 to -8.0893 | yes / no |  |
| 5 | `garch-scaled` | -8.0724 |  | no / no |  |
| 5 | `garch` | -8.0723 |  | no / no |  |
| 5 | `transformer` | -8.0542 | -8.0568 to -8.0518 | yes / yes |  |
| 22 | `har-log-pooled` | -8.0210 |  | yes / yes |  |
| 22 | `har-log` | -8.0148 |  | yes / no |  |
| 22 | `har-qlike` | -8.0143 |  | yes / yes |  |
| 22 | `ewma` | -7.9929 |  | yes / yes |  |
| 22 | `linear` | -7.9918 | -7.9934 to -7.9880 | yes / no |  |
| 22 | `har` | -7.9880 |  | yes / no |  |
| 22 | `lstm` | -7.9854 | -7.9948 to -7.9771 | yes / yes |  |
| 22 | `garch-scaled` | -7.9795 |  | no / no |  |
| 22 | `garch` | -7.9787 |  | yes / no |  |
| 22 | `transformer` | -7.9560 | -7.9601 to -7.9536 | yes / yes |  |

`tests.csv` has the 95% intervals and every scope and period. `answers.csv` has the rule applied to each scope and asset.
