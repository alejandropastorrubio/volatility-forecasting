# Data sources

**Choice:** one-minute BTC/USD prices from the Bitstamp exchange, published on GitHub as [ff137/bitstamp-btcusd-minute-data](https://github.com/ff137/bitstamp-btcusd-minute-data). It is the only source found that has intraday prices, covers more than ten years, comes with a licence that allows publishing results and data, and can be downloaded from the environment where this project runs.

It is one asset, and the research question needs several. [VOLARE](decisions/2026-12-27-volare.md) was accepted for that on 27 December 2026, and [its files](#volare) gave [the results on 50 assets](write-up-many-assets.md).

All pages were read on 23 December 2026, except the ones marked with another date.

## What the download script builds

**Bitcoin (V4).** Download the two Bitstamp files at a fixed commit, check them against a recorded SHA-256, and build daily open, high, low and close. Realised variance (V6) comes from the same minutes. The repository gets the script and no prices.

**VOLARE (V21).** Log in, download three files and check them. They hold daily prices and realised variance for 40 US shares, five futures and five exchange rates. The repository gets the script and none of the data.

A result on the first one is a result about Bitcoin on one exchange, and must be written up that way.

## Licence of the chosen source

There are two separate questions.

**What the repository says.** Its [DATA_LICENSE](https://github.com/ff137/bitstamp-btcusd-minute-data/blob/main/DATA_LICENSE) was read in full:

- Prices up to 7 January 2025 come from the Kaggle dataset [Bitcoin Historical Data](https://www.kaggle.com/datasets/mczielinski/bitcoin-historical-data) and are CC BY-SA 4.0. Required attribution: "Zielak (mczielinski), Bitcoin Historical Data, Kaggle".
- Prices after that were collected from the public Bitstamp API and are CC BY 4.0. Suggested attribution: "Bitstamp BTC/USD minute data, github.com/ff137/bitstamp-btcusd-minute-data".
- Both joined together are CC BY-SA 4.0.

**Whether its authors could grant that licence.** Both parts come from Bitstamp's API, and neither author is Bitstamp. Two pages that are blocked from the project's environment were read by Alejandro in a browser on 24 December 2026:

- The [Kaggle page](https://www.kaggle.com/datasets/mczielinski/bitcoin-historical-data) gives the licence as CC BY-SA 4.0, as the repository says.
- Bitstamp's [terms of use](https://www.bitstamp.net/legal/terms-of-use/ltd/), last updated on 30 May 2025, allow personal and non-commercial use of the material on its site, and forbid copying, scraping or republishing it, prices included. Its [API page](https://www.bitstamp.net/api/) says that Bitstamp allows its exchange data to be redistributed and used for statistics and new works, and asks companies that use it commercially to sign a licence.

The two Bitstamp pages do not fully agree, so some doubt remains. Alejandro [accepted it](decisions/2026-12-24-data-source.md) for a personal, non-commercial project that publishes no prices.

So the project publishes the download script and the results, with attribution to both authors. It never publishes the prices or a daily series made from them, and that includes the files with daily forecasts, which hold the realised variance of each day.

## What the data looks like

- **Period:** 1 January 2012 to 23 December 2026 at the commit below, with one row for every minute.
- **Checks passed:** no missing values, no gaps in the timestamps, no row where high or low contradicts open or close.
- **Quiet minutes:** the publisher fills minutes without trades, or with the exchange down, with a flat price and zero volume. They are 95% of 2012, 39% of 2013, 24% to 33% of each year from 2014 to 2016, 8% of 2017 and under 4% of every year since. Realised variance before 2017 rests on far fewer real prices.
- **Stops in trading:** the longest run of minutes without a trade is 108 hours from 5 January 2015, after the exchange was hacked. From 2017 on, the longest is 4.8 hours, on 25 April 2020. Find stops from runs of zero volume, not from the publisher's list in `data/provenance/btcusd_bitstamp_1min.csv`: that list also has long maintenance windows during which trading went on as normal: one of 13 days from 30 September 2026, and one of 30 days from 15 December 2026, of which these prices cover the first week.
- **Calm and turbulent periods:** both are there. From 2017 on, the median daily volatility of a year, annualised, goes from 35% in 2023 to 86% in 2017.

Suggestion for V4 and V7: start the main sample on 1 January 2017, and fix that date before any model is evaluated. That leaves 3,643 complete days.

These numbers come from the commands below, run from the root of this repository. They use 5-minute returns inside each day and 365 days a year.

```bash
base=https://raw.githubusercontent.com/ff137/bitstamp-btcusd-minute-data/5c8865a1954bcf3cbf0df64189fae1b21525aefc/data
mkdir -p data/raw
curl -fsS -o data/raw/history.csv.gz $base/historical/btcusd_bitstamp_1min_2012-2025.csv.gz
curl -fsS -o data/raw/updates.csv $base/updates/btcusd_bitstamp_1min_latest.csv
uv run python - <<'EOF'
import numpy as np
import pandas as pd

files = ["data/raw/history.csv.gz", "data/raw/updates.csv"]
bars = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
bars.index = pd.to_datetime(bars["timestamp"], unit="s")
body = bars[["open", "close"]]
wrong = (bars["high"] < body.max(axis=1)) | (bars["low"] > body.min(axis=1))
print(bars.index[0], bars.index[-1], "missing values:", bars.isna().sum().sum())
print("steps other than 60 s:", (bars["timestamp"].diff().iloc[1:] != 60).sum())
print("rows with contradictory prices:", wrong.sum())

quiet = bars["volume"] == 0
run = (quiet != quiet.shift()).cumsum()[quiet]
runs = pd.DataFrame({"start": run.index, "run": run.to_numpy()}).groupby("run")["start"].agg(["min", "size"])
for since in ["2012", "2017"]:
    longest = runs[runs["min"] >= since].nlargest(1, "size").iloc[0]
    print(f"longest stop since {since}: {longest['size'] / 60:.1f} hours from {longest['min']}")

day = bars.index.normalize()
opens = bars["open"].groupby(day).transform("first")
close = bars["close"].resample("5min").last()
start = close.shift().where(close.index != close.index.normalize(), opens.reindex(close.index))
start.iloc[0] = opens.iloc[0]
variance = (np.log(close / start) ** 2).groupby(close.index.normalize()).sum()
volatility = 100 * np.sqrt(365 * variance)
complete = bars.groupby(day).size() == 1440
print("complete days from 2017:", complete["2017":].sum())
daily = bars["close"].groupby(day).last().to_frame("close").assign(open=bars["open"].groupby(day).first())
gap = np.log(daily["open"] / daily["close"].shift()) ** 2
print("overnight share of variance from 2017, %:", 100 * gap["2017":].sum() / (gap + variance)["2017":].sum())
by_year = pd.DataFrame({
    "quiet minutes, %": 100 * quiet.groupby(bars.index.year).mean(),
    "median volatility, %": volatility.groupby(volatility.index.year).median(),
})
print(by_year.round(1))
EOF
```

## What a day is

Bitcoin trades all day, every day. A day here runs from midnight to midnight UTC. Its open is the first price of the day and its close the last.

This fits the project rule that variance covers open to close: with no closing hours, almost nothing happens between one close and the next open. From 2017 that move is 0.02% of the total variance, by the commands above. Three things do not carry over to equities:

- **The overnight move.** A share jumps between the close and the next open, and open-to-close variance leaves that out. For Bitcoin there is nothing to leave out.
- **The calendar.** The horizons of 1, 5 and 22 days are a day, a week and a month of stock trading. For Bitcoin they are 1, 5 and 22 calendar days, so 5 days is not a full week.
- **The shape of the day.** Bitcoin has no opening or closing auction, and it trades at weekends, when activity may differ.

A model that wins on Bitcoin may lose on equities. One asset cannot settle that.

## VOLARE

```bash
uv run python -m volforecast.volare
```

downloads 43 MB and prints the counts, dates and shares in this section. It needs a free account, in the environment variables `VOLARE_USERNAME` and `VOLARE_PASSWORD`. No output of the script shows them.

**Terms.** Research and analysis are allowed, with a citation in any publication. Nothing is said about sharing the files, so this repository holds neither them nor a daily series made from them. The citation they ask for is: Cipollini, F., Cruciani, G., Gallo, G. M., Insana, A., Otranto, E., & Spagnolo, F. (2026). VOLatility Archive for Realized Estimates (VOLARE). <https://doi.org/10.48550/arXiv.2602.19732>.

**What is used.** Open, high, low, close and `rv5`, the sum of squared 5-minute returns inside the day. That is the measure this project computes for Bitcoin.

| Group | Assets | Days of each asset | First day | Days that others in the group have and it lacks |
| --- | --- | --- | --- | --- |
| Stocks | 40 | 2,995 | 2 January 2015 | None |
| Futures | C, CL, ES, GC, NG | 4,397 to 4,440 | 28 September 2009, ES two days later | C 47, GC 23, NG 8, CL 6, ES 4 |
| Exchange rates | AUDUSD, EURUSD, GBPUSD, USDCAD, USDJPY | 4,455 to 4,458 | 25 September 2009, USDJPY three days later | 0 to 3 |

No row has missing, repeated or contradictory values. The longest gap is nine calendar days, in gold (GC) in October 2009.

### What a day is there

From the [documentation of the site](https://volare.unime.it/documentation), read on 30 December 2026:

- **Stocks:** from 9:30 to 16:05 in New York, five minutes past the close. Results that a company publishes just after 16:00 can enter that day. The ticks are cleaned of outliers first.
- **Futures and exchange rates:** almost the whole day, from quotes, with no cleaning. The site says that odd days can appear.
- **Left out by the publisher:** days with fewer than 40 observations or less than two hours of trading. That explains gaps.
- **Prices are not adjusted for splits.** The move from one close to the next open is wrong on the day of a split. This project uses only the move from open to close, which is not affected.

### Days that look broken

The script reports them and keeps them. The protocol of each comparison says what to do with them.

**A price far away and back.** On 13 days the low is at least 0.28 in logs, about 25%, below both the open and the close.

- In two of them, gold on 29 September and 29 December 2009, the variance has the spike too. The second one alone is 60% of all the variance of gold.
- In the other eleven, only the low is wrong: CL on 21 October, 13 November and 9 December 2009, GC on 17 November 2009, 24 February 2010 and 26 March 2018, NG on 27 October 2009, 16 November 2009 and 14 January 2010, ES on 29 March 2021 and GBPUSD on 4 June 2012. A model that reads highs and lows would be misled. One that reads the variance would not.

**One real day that looks broken.** 21 April 2020 is 15.5% of all the variance of oil (CL). The price fell by about half within the day and stayed down, so it is not in the list.

**Quiet days.** On 11 days the variance is under 5% of the median of the 22 days before: six in futures and five in exchange rates. All but one are holidays in the United States or Good Friday, when the session is short. The other is 14 July 2011 in GBPUSD.

### When the files change

VOLARE replaces its files at the start of each month and keeps no old version. The script leaves out every day after 30 November 2026 and compares the rest with a recorded SHA-256, to six significant digits. A new month changes nothing.

If VOLARE corrects an old day, loading fails and says which group changed. Then run the command above, which still prints the report, and compare it with this page. To accept the new values, put the SHA-256 it prints in `volare.py` and run again every result that used the old ones. They cannot be repeated otherwise.

## Comparison

How each page was read matters, because most providers are blocked from this environment:

- **Opened:** the page itself was read.
- **Excerpt:** the page is blocked. Only what a search engine showed of it was read, so it may be incomplete or out of date.

| Source | Data | Licence or terms | Read | What it says |
| --- | --- | --- | --- | --- |
| Bitstamp, by ff137 | BTC/USD, 1 minute, from 2012 | [DATA_LICENSE](https://github.com/ff137/bitstamp-btcusd-minute-data/blob/main/DATA_LICENSE) | Opened | CC BY-SA 4.0 and CC BY 4.0. Results and data may be published with attribution. |
| VOLARE | 40 US equities from 2015, 5 currency pairs and 5 futures from 2009: daily open, high, low, close and realised variance | [volare.unime.it](https://volare.unime.it/), [paper](https://arxiv.org/abs/2602.19732) | Site and the README of each file opened on 27 December, documentation on 30 December, paper not read | For research and analysis, with a citation in any publication. No licence and nothing about sharing the files, so they are not shared here. Needs a free account. |
| LSE Data (London Strategic Edge, not the London Stock Exchange) | US shares, currencies and crypto, 1 minute, last ten years on the free plan, with a key | [README, "Licence"](https://github.com/londonstrategicedge/lse-data#licence), [full terms](https://londonstrategicedge.com/terms) | README opened, full terms not read | Own research and model training allowed, also commercial. Data may not be redistributed. The README does not mention publishing results. |
| Binance | Crypto pairs, from 1 second | [Dataset terms 1.1](https://github.com/binance/binance-public-data/blob/master/TERMS_AND_CONDITIONS.md), [FAQ](https://github.com/binance/binance-public-data/blob/master/FAQ.md) | Opened | CC BY-NC-SA 4.0. Non-commercial charts and aggregate statistics may be published. Hosting the files for others may not. |
| Kraken | Crypto pairs, 1 minute, from the start of each market | [API guide](https://docs-legacy.kraken.com/api/docs/guides/global-intro/), [terms](https://www.kraken.com/legal/global-terms) | Excerpt | Commercial use of market data needs permission. The general terms forbid distributing its content. |
| Coinbase | Crypto pairs, intraday | [Market data terms](https://www.coinbase.com/legal/market_data) | Excerpt | Neither the data nor research derived from it may leave the organisation without consent. Rules it out. |
| Dukascopy | Currencies, metals and indices, from ticks | [Terms of use](https://www.dukascopy.com/swiss/english/legal-pages/terms-of-use/) | Excerpt | Own non-commercial use only. No terms specific to the historical files were found. |
| HistData | Currencies, 1 minute | [FAQ](https://www.histdata.com/f-a-q/) | Excerpt | No licence found, only that the data is free and has no warranty. |
| Stooq | Shares, indices, currencies, daily | [Terms](https://stooq.com/terms.html), [free data page](https://stooq.com/db/h/) | Excerpt | No redistribution without consent. Free files stop on 1 January 2027. |
| Alpha Vantage | US shares, intraday on a paid plan | [Terms](https://www.alphavantage.co/terms_of_service/), [API](https://www.alphavantage.co/documentation/) | Excerpt | Personal, non-commercial use. |
| Yahoo Finance | Shares and indices, daily | [Help page](https://help.yahoo.com/kb/SLN2311.html) | Excerpt | Downloading needs a paid plan. Its rules on redistribution were not found. |
| Deutsche Börse on AWS | Xetra and Eurex, 1 minute | [AWS registry](https://registry.opendata.aws/deutsche-boerse-pds/) | Excerpt, licence not found | No longer maintained. |
| Federal Reserve H.10, on FRED | Exchange rates, one value a day | [EUR/USD series](https://fred.stlouisfed.org/series/DEXUSEU) | Excerpt | Public domain, citation requested. No high, low or intraday prices, so no good variance measure. |

## If VOLARE stops being an option

- **LSE Data:** allow `londonstrategicedge.com` for the terms and `download.londonstrategicedge.com` for the data, create a free account and set its key as `LSE_API_KEY`. Where the company gets its data has not been checked.
- **Binance:** allow `data.binance.vision`. Read its terms first. Data sent to a cloud or AI provider is allowed only if the provider does not keep it or train on it, and this project runs in AI sessions. Results adapted from the data would have to be CC BY-NC-SA 4.0.

## Which hosts can be reached

Tested with `curl` from the project's environment on 23 December 2026. The tool that reads web pages has the same limits: it failed on `support.kraken.com` and `www.coinbase.com`, and no other blocked page was tried with it.

- **Reachable:** `github.com`, `raw.githubusercontent.com`, `pypi.org`, `files.pythonhosted.org`.
- **Allowed since 27 December 2026:** `volare.unime.it`. The files come from the same host.
- **Blocked:** `londonstrategicedge.com`, `data.binance.vision`, `api.binance.com`, `api.kraken.com`, `api.exchange.coinbase.com`, `www.bitstamp.net`, `datafeed.dukascopy.com`, `www.histdata.com`, `stooq.com`, `www.alphavantage.co`, `query1.finance.yahoo.com`, `fred.stlouisfed.org`, `registry.opendata.aws`, `www.kaggle.com`, `zenodo.org`, `huggingface.co`, `arxiv.org`.

`download.londonstrategicedge.com` was not tested.
