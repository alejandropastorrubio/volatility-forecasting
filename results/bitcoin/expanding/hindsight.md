# In hindsight: how far to trust the main results

These questions were asked after the main results on Bitcoin were seen. The protocol planned none of them, so none changes the answer.

Made with `uv run python -m volforecast.hindsight results/bitcoin/expanding/forecasts.csv`, after the command in [results.md](results.md).

## Does the answer depend on the change to the test?

The Diebold-Mariano test uses at most 12 cosine waves since the day of these results. The change was chosen on simulated losses, and pushed before any two models were compared on real prices. The p-values are for the transformer against `har-qlike`.

| Days ahead | Test | p-value | After Holm's correction | Answer |
| --- | --- | --- | --- | --- |
| 1 | as used | 0.068 | 0.204 | cannot tell |
| 1 | without the cap | 0.019 | 0.038 | loses |
| 5 | as used | 0.077 | 0.245 | cannot tell |
| 5 | without the cap | 0.073 | 0.219 | cannot tell |
| 22 | as used | 0.765 | 1.000 | cannot tell |
| 22 | without the cap | 0.828 | 1.000 | cannot tell |

## Does one year decide it?

QLIKE of the transformer minus that of `har-qlike`, by the year in which the forecast was made. Below zero, the transformer is better.

| Year | 1 day | 5 days | 22 days |
| --- | --- | --- | --- |
| 2019 | -0.011 | -0.083 | -0.073 |
| 2020 | +0.186 | +0.141 | +0.105 |
| 2021 | +0.035 | +0.037 | +0.072 |
| 2022 | +0.044 | +0.009 | -0.030 |
| 2023 | +0.016 | +0.004 | -0.048 |
| 2024 | -0.011 | +0.008 | -0.017 |
| 2025 | +0.018 | +0.011 | -0.027 |
| 2026 | -0.008 | +0.001 | +0.000 |
| all days | +0.039 | +0.026 | +0.005 |
| all but 2020 | +0.015 | +0.008 | -0.011 |

## How much is only the level?

The mean forecast over the mean realised variance, and the gap in QLIKE to `har` before and after each forecast is multiplied by the best single number for it. That number is only known afterwards.

| Days ahead | Model | Forecast over realised | Gap | Gap at the best level |
| --- | --- | --- | --- | --- |
| 1 | ewma | 1.00 | +0.014 | +0.054 |
| 1 | garch | 1.16 | +0.029 | +0.035 |
| 1 | garch-scaled | 1.48 | +0.103 | +0.032 |
| 1 | har | 1.20 | +0.000 | +0.000 |
| 1 | har-qlike | 1.15 | -0.062 | -0.031 |
| 1 | linear | 1.10 | -0.061 | -0.023 |
| 1 | lstm | 1.05 | -0.050 | -0.013 |
| 1 | transformer | 1.05 | -0.024 | +0.015 |
| 5 | ewma | 1.00 | -0.034 | +0.010 |
| 5 | garch | 1.21 | -0.011 | +0.005 |
| 5 | garch-scaled | 1.54 | +0.061 | +0.001 |
| 5 | har | 1.29 | +0.000 | +0.000 |
| 5 | har-qlike | 1.23 | -0.065 | -0.033 |
| 5 | linear | 1.16 | -0.061 | -0.018 |
| 5 | lstm | 1.11 | -0.067 | -0.023 |
| 5 | transformer | 1.10 | -0.039 | +0.008 |
| 22 | ewma | 0.99 | -0.041 | +0.004 |
| 22 | garch | 1.38 | +0.008 | +0.013 |
| 22 | garch-scaled | 1.75 | +0.094 | +0.006 |
| 22 | har | 1.41 | +0.000 | +0.000 |
| 22 | har-qlike | 1.34 | -0.041 | -0.017 |
| 22 | linear | 1.27 | -0.059 | -0.019 |
| 22 | lstm | 1.21 | -0.048 | +0.005 |
| 22 | transformer | 1.20 | -0.036 | +0.023 |

## Why did scaling GARCH not help?

The scaled version multiplies the forecast by the ratio of mean variance to mean squared return in the training days. All numbers are for one day ahead.

- That ratio is 1.37 at the first fit and 1.22 at the last. Over the forecast days it is 1.10.
- Plain GARCH forecasts 1.28 times the mean squared return that it is meant to forecast.
- Scaling raises QLIKE by 0.074. With the ratio of the forecast days, which nobody could have known, it would still raise it by 0.027.
