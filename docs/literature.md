# What other studies find

Read on 2 January 2027. For each paper the abstract and the passages behind the line below were read, not the whole text. The numbers were not reproduced, and setups differ from ours in data, target and refitting, so none of this says what would happen here.

| Paper | What it reports | Roadmap |
| --- | --- | --- |
| Brini, [Forecasting realized volatility with time series foundation models](https://arxiv.org/abs/2607.05291), version 2 | On the 50 assets of VOLARE, pretrained models do not beat the classic ones as a group. Tiny Time Mixers beats HAR on logarithms narrowly. HAR with jumps, semivariances or quarticity falls behind at 1 and 5 days. It fits on 1,000 days, every day, and its main target is the variance of one day, not the mean of the next ones. | V41, V42 |
| Audrino and Chassot, [HARd to beat](https://arxiv.org/abs/2406.08041) | On 1,445 stocks, a HAR fitted often on a well chosen window is not beaten by machine learning with the same inputs. | V39 |
| Christensen, Siggaard and Veliyev, [A machine learning approach to volatility forecasting](https://arxiv.org/abs/2601.13014) | On Dow Jones stocks, machine learning beats the HAR family, more at longer horizons and with more predictors. | V38, V40 |
| Zhang, Zhang, Cucuringu and Qian, [Volatility forecasting with machine learning and intraday commonality](https://arxiv.org/abs/2202.08962) | Pooling stocks and adding market volatility generally helps. Neural networks do best. Intraday inputs help to forecast the next day. | V37, V40 |
| Chan and Chan, [Neural realized measures](https://arxiv.org/abs/2611.07287) | On cryptocurrencies, learning how to add up the returns of a day lowers forecast errors. | V37 |
| Cipollini and others, [VOLARE](https://arxiv.org/abs/2602.19732) | Describes the data, which include semivariances and quarticity. | V38 |

The studies disagree on whether machine learning beats HAR. Audrino and Chassot put part of that down to how HAR is fitted.
