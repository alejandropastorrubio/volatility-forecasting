# Use the Bitstamp prices

Status: applied on 2026-12-26
Date: 2026-12-24
Resolves: question 1 of the journal entry of 23 December 2026 on the data source, and the data half of V15b and V15c

The one-minute BTC/USD prices chosen in V2 are accepted for results. The repository publishes the download script and the results, with attribution to both authors, and never the prices or a daily series made from them.

Two pages that the scheduled run could not open were read in a browser on 24 December 2026:

- The [Kaggle page](https://www.kaggle.com/datasets/mczielinski/bitcoin-historical-data) gives the licence as CC BY-SA 4.0.
- Bitstamp's [terms of use](https://www.bitstamp.net/legal/terms-of-use/ltd/), last updated on 30 May 2025, allow personal and non-commercial use of the material on its site, and forbid copying, scraping or republishing it, prices included. Its [API page](https://www.bitstamp.net/api/) says that Bitstamp allows its exchange data to be redistributed and used for statistics and new works, and asks companies that use it commercially to sign a licence.

The two Bitstamp pages do not fully agree, so some doubt remains. It is accepted for a personal, non-commercial project that publishes no prices.

To apply it: update the licence section of `docs/data-sources.md` with the above. Results on this data are about Bitcoin on one exchange and must say so. More assets from VOLARE are still wanted. Access has to be requested and its terms are not known yet.
