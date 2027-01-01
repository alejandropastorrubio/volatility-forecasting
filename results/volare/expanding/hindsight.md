# Questions asked in hindsight, VOLARE data, expanding window

Daily prices and 5-minute realised variance of 40 US stocks, five futures and five exchange rates, up to 30 November 2026, from VOLARE: Cipollini, F., Cruciani, G., Gallo, G. M., Insana, A., Otranto, E., & Spagnolo, F. (2026). VOLatility Archive for Realized Estimates (VOLARE). <https://doi.org/10.48550/arXiv.2602.19732>. This repository does not hold them.

Everything here was asked after seeing [the result](results.md). It decides nothing. The days of the crash were chosen by looking at where the gap is.

Made with `uv run --group neural python -m volforecast.many_hindsight results/volare/expanding`, from the forecasts of the run.

## How much of the gap is the crash of 2020?

QLIKE of the transformer minus that of `har-log`. The crash is from 15 February 2020 to 30 April 2020, 52 of the 1,974 days.

|  | 1 day | 5 days | 22 days |
| --- | --- | --- | --- |
| All days | +0.0298 | +0.0358 | +0.0363 |
| In the crash | +0.7989 | +1.1320 | +1.1486 |
| Share of the gap that the crash holds | 71% | 83% | 83% |
| Outside the crash | +0.0090 | +0.0061 | +0.0062 |
| Its 95% interval | +0.0052 to +0.0128 | +0.0021 to +0.0102 | +0.0009 to +0.0115 |
| What the rule would say without the crash | loses (0.003) | loses (0.044) | cannot tell (0.093) |

The p-value is that of a loss, corrected as in the protocol. The answer depends on which days count as the crash:

| Days left out | 1 day | 5 days | 22 days |
| --- | --- | --- | --- |
| 15 February 2020 to 31 March 2020 | cannot tell (0.911) | cannot tell (0.911) | cannot tell (0.911) |
| 15 February 2020 to 31 May 2020 | loses (0.003) | loses (0.049) | cannot tell (0.090) |
| 15 February 2020 to 30 June 2020 | loses (0.006) | cannot tell (0.073) | cannot tell (0.149) |
| 14 January 2020 to 30 April 2020 | loses (0.003) | loses (0.024) | loses (0.024) |

## Which assets hold the gap?

The five with the largest share over all days at 1 day ahead. An asset of a group of five weighs eight times one of 40. In brackets, the gap without that asset.

| Asset | 1 day | 5 days | 22 days |
| --- | --- | --- | --- |
| CL | 39% (+0.0195) | 40% (+0.0228) | 48% (+0.0197) |
| ES | 12% (+0.0297) | 9% (+0.0364) | 4% (+0.0397) |
| GC | 3% (+0.0330) | 2% (+0.0398) | 1% (+0.0411) |
| NG | 3% (+0.0332) | 2% (+0.0395) | 4% (+0.0396) |
| BA | 3% (+0.0293) | 3% (+0.0351) | 3% (+0.0355) |

## What gap could the rule have seen?

With the noise of these days, the smallest gap in QLIKE between the transformer and `har-log` that the rule calls a loss or a win at one horizon, when no other test helps. A win also needs the other rivals beaten.

|  | 1 day | 5 days | 22 days |
| --- | --- | --- | --- |
| A loss | 0.072 | 0.102 | 0.099 |
| A win | 0.050 | 0.071 | 0.069 |

## How far off were the forecasts in the crash?

Forecast divided by what came, averaged in logarithms over the days of the crash. One is right on average, and 0.50 is half of what came.

|  | 1 day | 5 days | 22 days |
| --- | --- | --- | --- |
| `har-qlike` | 1.04 | 0.87 | 0.74 |
| `har` | 0.95 | 0.76 | 0.63 |
| `ewma` | 0.94 | 0.81 | 0.76 |
| `har-log-pooled` | 0.92 | 0.72 | 0.58 |
| `har-log` | 0.91 | 0.72 | 0.58 |
| `linear` | 0.83 | 0.70 | 0.57 |
| `garch-scaled` | 0.78 | 0.65 | 0.56 |
| `garch` | 0.73 | 0.61 | 0.52 |
| `lstm` | 0.71 | 0.55 | 0.43 |
| `transformer` | 0.67 | 0.50 | 0.40 |

## Had the models seen anything like it?

The highest mean variance over 22 days in the crash, divided by the highest one before it.

| Group | Middle asset | Assets where it is above 1 |
| --- | --- | --- |
| stocks | 5.7 | 39 of 40 |
| futures | 1.2 | 3 of 5 |
| forex | 0.9 | 1 of 5 |

## The gap in each year

|  | 1 day | 5 days | 22 days |
| --- | --- | --- | --- |
| 2018 (7 days) | -0.0560 | +0.0383 | +0.0091 |
| 2019 (252 days) | +0.0070 | +0.0025 | +0.0016 |
| 2020 (253 days) | +0.1741 | +0.2405 | +0.2362 |
| 2021 (252 days) | +0.0194 | +0.0167 | +0.0093 |
| 2022 (251 days) | +0.0067 | +0.0097 | +0.0181 |
| 2023 (250 days) | +0.0066 | +0.0046 | +0.0030 |
| 2024 (252 days) | +0.0123 | +0.0047 | +0.0124 |
| 2025 (250 days) | +0.0078 | +0.0054 | +0.0032 |
| 2026 (207 days) | +0.0005 | -0.0067 | -0.0011 |
