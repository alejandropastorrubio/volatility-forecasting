# Journal

Newest first. One entry per run of the daily agent.

## 2027-01-01: the first answer on 50 assets

The same run as the entry below, after a stop: a usage limit cut it off on 30 December and it went on two days later. Two more workers joined, only to check.

**The answer.** By the rule fixed in `docs/protocol-many-assets.md`, the data cannot tell the transformer from the best classic model at 1, 5 or 22 days ahead, over all 50 assets or in any of the three groups. The check with the last 1,000 days gives the same answer. [The write-up](docs/write-up-many-assets.md) has the full story.

| Piece | Built by | Checked by |
| --- | --- | --- |
| V26 main run, write-up, pictures and the page of hindsight | worker 1 | worker 5 |
| V26 check with the last 1,000 days | worker 1 | worker 5 |
| V29 two ideas on Bitcoin, code | worker 3 | worker 4 |
| V29 runs and text | worker 1 | worker 6 |

**Order of events.** The protocol was pushed at 07:33 UTC on 30 December and was on `main` at 07:38:45. The main run started at 07:33:29. Its first file of forecasts was written at 07:57 and its tables were opened two days later. It ended at 09:11, with 348 jobs and no warning. The check ran on 1 January, 62 minutes in two parts, because the container restarted after the first seven files. Until the second refit both runs learn from the same days, and worker 5 found their forecasts equal to the last bit there, before and after the restart.

**Results with numbers.** QLIKE of the transformer minus that of HAR on logarithms, the best classic model at every horizon. Above zero, the transformer is worse. The p-values are two-sided and not corrected.

| | 1 day | 5 days | 22 days |
| --- | --- | --- | --- |
| All days | +0.030 (0.178) | +0.036 (0.247) | +0.036 (0.228) |
| Assets on which its mean error is larger | 49 of 50 | 47 of 50 | 46 of 50 |
| Without the crash of spring 2020, asked in hindsight | +0.009 | +0.006 | +0.006 |
| In the check, all days | +0.078 (0.107) | +0.074 (0.140) | +0.059 (0.130) |

- **One crash holds 71% to 83% of the gap.** In those 52 days the transformer forecast 0.67, 0.50 and 0.40 of what came, and HAR on logarithms 0.91, 0.72 and 0.58.
- **Oil holds 39% to 48% of it.** Without oil the gap is about 0.02 and the answer is the same.
- **It is ahead of some formulas.** Its errors are lower than those of both GARCH models one day ahead, and on calm days lower than those of the usual HAR at every horizon.
- **With fewer days to learn from it falls behind everything.** In the check it has the largest average error of the ten models at every horizon, and its lead over GARCH is gone.
- Learning from many assets did not help HAR on average. The linear network and the LSTM both have lower errors than the transformer, and neither gap is clear.

**Merges.** Worker 1 merged pull request 9, with the protocol, on 30 December, and 10, with the answer, on 1 January, each once CI had passed on its last commit. It merges the one with V29 in the same way, so if this text is on `main`, that is what happened.

**Two ideas on Bitcoin, as exploration (V29).** They came after the first answer and do not change it. The p-values are not corrected.

- Nine sizes of transformer were compared on the first 1,000 days. One layer of width 32 won, and the size of the main results came last. On the days that judge, the chosen size has a lower error than the main one, by 0.018 (0.033) at 1 day, and is still behind HAR on logarithms by 0.029 (0.108).
- On QLIKE the average of the transformer and HAR on logarithms is no better than the regression alone: +0.009 (0.403), +0.002 (0.741) and -0.002 (0.779). On squared error it is ahead at 22 days, by 7.0% (0.049).
- The run trained the main transformer again, with the code as it is now. Its published gaps came out the same to the last digit.

**What went wrong, or against what was expected.**

- **The rule could see less than the simulation suggested.** Real losses are much noisier. Here only a gap to HAR on logarithms of about 0.07 at 1 day, or 0.10 at 5 and 22, would have counted as a loss on its own. The rule stays as it is for this data. A new one would be a choice made after seeing the result.
- **The first text about the result was too kind to the transformer.** It said that most of the gap is one crash, and not that the gap survives without it. The checker agreed with every number and sent the words back.
- A limit on the use of the account stopped a worker in the middle. `volforecast.sizes` writes its table only at the end, so a search that had done 42 of 45 fits had to start again.

**Worth knowing next time.**

- The container can restart when the session goes idle, even with work in the background. `many_assets` saves each file as it is ready and `--keep` goes on from there. `evaluate` and `sizes` do not.
- The command that `evaluate` prints in `results.md` leaves `--out` away. For the ablations and the exploratory run, repeating it as printed would replace the main tables of Bitcoin. The commands in the write-up are right. To fix: print `--out` when it is inside `results/`.
- A symbolic link to the data or the forecasts makes the two tests of `git check-ignore` fail. Copy the folder instead.

**New dependency.** None.

**Not verified.** Why the transformer forecast so little in the crash. Nobody trained a network on a single asset of the 50, so nothing here says what learning from many assets did for the networks.

**Next.** No item of the roadmap is left. Three candidates, none started:

1. What a network does beyond the range it has learned from. The crash points there, and the linear network did not have the problem.
2. A test with more power on 50 assets, chosen on simulated losses as noisy as the real ones and used on days that no run has seen.
3. The page for exploring results, with the 50 assets in it. Now it only has Bitcoin.

**Needs Alejandro.**

1. Choose the next items of the roadmap, or say that the project is finished. Its question has an answer now, on Bitcoin and on 50 assets.
2. Still open from 30 December: turn on the page in Settings, Pages, Source, "GitHub Actions".

## 2026-12-30: 50 assets load, their protocol is fixed, and the project has a front

Third run, with four workers. This entry was written before any two models were compared on the 50 assets, and it goes into `main` with their protocol. The results come in an entry of their own. No decision file was pending.

**What changed.** Every piece was checked by a worker other than its author, with cases of their own.

| Piece | Built by | Checked by |
| --- | --- | --- |
| V21 load VOLARE | worker 2 | workers 3 and 4 |
| V23 HAR on logarithms | worker 3 | worker 4 |
| V24 protocol for 50 assets, and its rule as code | worker 1 | worker 4 |
| V25 one network for many assets | worker 1 | worker 4 |
| V27 README and pictures | worker 4 | worker 1 |
| V28 page to explore the results | worker 4 | worker 2 |
| V30 workflow for the page | worker 2 | worker 1 |
| Cheaper forecasts | worker 2 | worker 1 |
| The command of V26, not yet run on real prices | worker 1 | worker 2 |

**VOLARE, with the real files.** The login works from here. The three files hold 119,800 days of 40 stocks, 22,132 of five futures and 22,283 of five exchange rates, up to 30 November 2026. No row is missing, repeated or contradictory. On 13 days the low is far below everything else, and in two of them, both of gold in 2009, the variance has the spike too. The protocol leaves those two out. Command: `uv run python -m volforecast.volare`.

**The rule for 50 assets was tried on simulated losses first, and changed because of it.**

- A plain t-test that counts each asset on each day as separate evidence says that the transformer is worse in 84.5% to 90.0% of the samples in which all models are equal. So the losses are averaged over the assets first, and one daily series is tested.
- The first version of the rule used two-sided tests. It made fewer mistakes than it is allowed to and missed most transformers that were a bit better. The final version gives each claim, winning and losing, its own 5%. In the hardest case, level with the best rival, it says by mistake that the transformer wins in 1.2% to 2.8% of the samples.
- It still misses small gaps. One of 0.015 in QLIKE is found in 20% of the samples, and one of 0.026 in 97.5%. So "cannot tell" does not mean equal. Command: `uv run python -m volforecast.panel_simulation`.

**Caught by a checker.**

- The rule skipped a rival with a missing p-value, so a failed test would have counted as a rival beaten. Now it stops.
- The file names of the 50-asset forecasts were not ignored by git. They hold the daily variance of VOLARE, which must not be shared. Now they are ignored in any folder, with a test.
- A password with an odd character could have shown up in an error of the download. Now every error there gives only its type, and a test uses false passwords to look for them in the output.

**Worth knowing next time.**

- With one asset, the pooled network is the network of that asset, and the pooled HAR is `har-log`. Only the data changes.
- PyTorch takes longer to fix a seed than to forecast. Without that, with one pass for the three horizons and with cheaper checks, a network forecasts about four times faster and every digit is the same.
- The full test suite takes 67 seconds instead of 170 with `uv run --locked --group neural --with pytest-xdist pytest -q -n 4` and `OMP_NUM_THREADS=1`. It adds nothing to the lockfile. When several workers run it at once it takes five minutes or more, so run the files you touched and then the whole suite once.
- `nice` does nothing between background commands here, because the kernel shares the processor by session. Writing a number to `/proc/<pid>/autogroup` does.
- VOLARE replaces its files at the start of each month and keeps no old version. The loader cuts them at 30 November 2026 and compares them with a recorded SHA-256.

**New dependency.** None.

**Not verified.** The deployment of the page has not run, because Pages is off. The papers behind the methods were not read. How noisy the errors of the models are on real prices is not known, so the error rates of the rule are those of a simulation.

**Next.** V26, the main run on the 50 assets, starts from the commit that holds this entry. V29, two ideas on Bitcoin, is training.

**Needs Alejandro.** Turn on the page: Settings, Pages, Source, "GitHub Actions". The next merge into `main` then publishes `web/`, and the README can link to it.

## 2026-12-26: first results on Bitcoin

Second run, with three workers. The four decisions of 24 December are applied, and the comparison ran on real prices for the first time.

**The answer.** By the rule fixed in `docs/protocol.md`, the data cannot tell the transformer from the classic models at 1, 5 or 22 days ahead. It wins in none of the four runs. [The write-up](docs/write-up.md) has the full story.

**Decisions applied.** All four files of 24 December: data source, fair HAR, licence and training window. Each one now says so.

**What changed.** Every piece was checked by a worker other than its author, with cases of their own.

| Piece | Built by | Checked by |
| --- | --- | --- |
| Decisions, 2,000-day splits, protocol | worker 1 | worker 3 |
| V19 HAR fitted on QLIKE | worker 3 | worker 1 |
| V20 GARCH on the scale of the target | worker 1 | worker 3 |
| V22 Diebold-Mariano test under persistent errors | worker 1 | worker 3 |
| V15a network seeds, both set statistics, every pair | worker 2 | worker 3 |
| V15b real prices and shared days | worker 2 | worker 3 |
| The rule of the protocol as code, and the figure | worker 1 | worker 3 |
| V16 ablations, code | worker 1 | workers 2 and 3 |
| V15c results on Bitcoin, and the hindsight page | worker 1 | worker 3 |
| V16 results and V17 write-up | worker 1 | workers 2 and 3 |

**Merge.** Worker 1 merges the pull request of this run itself, once CI has passed on its last commit. If this text is on `main`, that is what happened.

**Order of events, because it matters for the answer.** The protocol was written first. Its reviewer found five gaps, among them that a clear loss could have been read as evidence of a win. While closing them, the Diebold-Mariano test turned out to reject equal models too often when errors last for months, so it changed too (V22). V22 was committed at 06:14 UTC and both were pushed at 06:51. The first run with more than one model on real prices ended at 06:55, and its tables were opened at 07:25. Before that, only EWMA had run on real prices, alone, to test the command.

**Results with numbers.** QLIKE of the transformer minus that of HAR on QLIKE, the best classic model at 1 and 5 days in the main run. Above zero, the transformer is worse. The p-values are not corrected.

| Run | 1 day | 5 days | 22 days |
| --- | --- | --- | --- |
| Main: every day so far, from 1,000 on | +0.039 (0.068) | +0.026 (0.077) | +0.005 (0.765) |
| The last 1,000 days | +0.061 (0.010) | +0.046 (0.006) | +0.016 (0.228) |
| Every day so far, from 2,000 on | +0.016 (0.136) | +0.012 (0.160) | -0.023 (0.233) |
| The last 2,000 days | +0.021 (0.029) | +0.029 (0.005) | +0.009 (0.554) |

- By the rule, the transformer loses at 1 and 5 days in both rolling runs. The other eight cases cannot tell.
- On the days since June 2022, with 2,000 training days, the linear network beats HAR on QLIKE at one day by 0.043 (0.001) and 0.037 (0.005). With the last 1,000 days it does not. These tests are not corrected and no rule covers them.
- HAR on QLIKE beats the usual HAR by 0.041 to 0.065 in the main run. Without that decision of Alejandro's, the transformer would have looked better than HAR at every horizon.
- Without the log of the variance, the transformer's QLIKE is 0.274, 0.197 and 0.083 worse at 1, 5 and 22 days. Without the return it stays the same (gaps below 0.01). Past variance does the work.
- Cost: the four runs and the ablations took about two and a half hours on four cores.

**What went wrong, or against what was expected.**

- **The answer at one day depends on V22.** With the test as it was, the transformer loses to HAR on QLIKE at one day. The change was made and pushed before any comparison, so the answer stands, and `results/bitcoin/expanding/hindsight.md` says it.
- **V20 did harm.** GARCH on the scale of the target is clearly worse than plain GARCH. Plain GARCH already forecast too high, and the ratio learned in training was above that of the forecast days. It stays in the tables, because the protocol had fixed it.
- **V15a was going to report the autocorrelation of the loss differences** as a warning that the test is unreliable. It does not work: at one day it stays near 0.08 while false rejections go from 6% to 25% (scratch run). The cap on the waves replaced it.

**Worth knowing next time.**

- The test now uses at most 12 cosine waves. With 2,500 forecasts it rejects equal models 5% to 6% of the time even if errors have an autocorrelation of 0.99. Without the cap it was 17% to 23%, and with the textbook version 17% to 53%. With 1,000 forecasts it still rejects 9% to 10%. The price of the cap: at one day it finds a small real gap in 85% of the samples and not in 91%. Command: `uv run python -m volforecast.dm_simulation`. This replaces the numbers for that test in the entry of 23 December.
- An expanding window from 2,000 days on repeats the main run on its last days. Only the rolling window changes how much data a model learns from.
- QLIKE of a HAR has several minima after an extreme day, so its search starts from four points. From one, it ends more than 0.001 above the best in 3.3% of the fits. Command: `uv run pytest -s tests/test_har_qlike.py -k rarely`.
- Run all models of a window in one command. Five seeds on four cores leave three idle in the second round, unless other models fill the gap.
- `forecasts.csv` is written when all models have finished, so one failure loses the training of the others.
- Stopping the evaluation with `kill` leaves its processes running. Ctrl-C ends them.

**New dependency.** matplotlib, in the development group, for the figures that V17 asks for.

**Not verified.** The papers behind the methods were not read. The networks were not trained on another kind of machine, where the last digits can differ. Nothing here says how the models compare on shares or currencies.

**Next.** The roadmap has no item left that can start without Alejandro. V21, more assets, is the one that matters: one asset cannot answer the question.

**Needs Alejandro.**

1. V21: request access to VOLARE and read its terms, or choose a fallback in `docs/data-sources.md`. Until then the answer is about Bitcoin only.
2. New items for the roadmap. Three candidates, none started: a transformer tuned on the days before the first forecast, a HAR on the log of variance, because the linear network, which reads the log of the variance, had the lowest QLIKE at one day since June 2022 in three of the four runs, and training one network on several assets once V21 is done.

**Still open from 23 December.** Allow `download.pytorch.org` if the 3 GB install of PyTorch in CI should shrink to the CPU build.

## 2026-12-23: data source and download script, waiting for Alejandro

Second pull request of the same run. Both pieces were built by worker 2 and checked by worker 1. They are apart from the rest because part of the licence chain could not be verified. Only Alejandro merges this pull request, so if this text is on `main`, he has accepted the source.

The first pull request of the run, number 3, was merged by worker 1 as c68f971. Every piece had been checked by a peer, and the tests and CI had passed on its last commit, 9669d64.

**What changed.**

- **V2, data source.** `docs/data-sources.md` compares thirteen sources and chooses one-minute BTC/USD prices from Bitstamp, published on GitHub. It is the only source found that is open, has intraday prices and can be reached from the project's environment. A day is midnight to midnight UTC.
- **V4, download script.** `uv run python -m volforecast.download` fetches 150 MB from a fixed commit, checks the SHA-256, reports gaps, bad rows and stops in trading, and builds the price table. No price is committed.

**Results with numbers.** All from the command above, or from the ones in `docs/data-sources.md`.

- The files hold 7,877,020 minutes, without gaps, repeated minutes or contradictory prices.
- The main sample has 3,643 complete days, from 1 January 2017 to 22 December 2026. Before 2017 at least 24% of the minutes of each year have no trade.
- The longest stop in trading since 2017 is 287 minutes, on 25 April 2020.

**Worth knowing next time.**

- The publisher's list of outages is unreliable: it includes a maintenance window of 13 days in which trading went on, and one of 30 days that had seen a week of normal trading when the data end. The script finds stops from runs of zero volume.
- The sampling step matters. On this data, 1-minute returns give a mean realised variance 9% above 5-minute returns, and 30-minute returns one 10% below. The command is below. The step was fixed at 5 minutes before any model saw these prices.
- For Bitcoin, horizons of 1, 5 and 22 are calendar days, so 5 days is not a full week.
- `curl` reaches GitHub and PyPI from this environment, and no price provider that was tried.

```bash
uv run python -c "
from volforecast.download import SAMPLE_START, load_btcusd
from volforecast.realised import realised_variance
minutes = load_btcusd()[0][SAMPLE_START:]
mean = {step: realised_variance(minutes, step).mean() for step in (1, 5, 30)}
print({step: round(mean[step] / mean[5], 3) for step in mean})"
```

**Not verified.** Bitstamp's own terms and the Kaggle page of the older part of the data, up to 7 January 2025, could not be opened. Most of the other licence pages were only seen as search excerpts. The document marks which.

**Needs Alejandro.**

1. Accept this source for results, or not. Its licence file says CC BY-SA 4.0 up to 7 January 2025 and CC BY 4.0 after that. Whether its authors could grant that is the open point. Reading [Bitstamp's terms](https://www.bitstamp.net/terms-of-use/) and the licence field of the [Kaggle page](https://www.kaggle.com/datasets/mczielinski/bitcoin-historical-data) in a browser would close it. Merging this pull request, or a file in `docs/decisions/`, is enough of an answer.
2. One asset cannot answer the research question. The best candidate for several is VOLARE. According to search excerpts, it has shares, currencies and futures with daily prices and realised variance. It needs `volare.unime.it` allowed in the network settings, and its terms have to be read first. The document names two fallbacks.

## 2026-12-23: foundations, tests, models and the evaluation command

First run of the daily agent, with eight workers. No model has seen a market price yet. Everything below was measured on simulated prices or in simulations, so it tests the code and says nothing about markets.

**What changed.** Every piece was checked by a worker other than its author, on the exact commit, with the checker's own cases and not only the tests.

| Piece | Built by | Checked by |
| --- | --- | --- |
| V1 project skeleton, shared interfaces, CI | worker 1 | worker 2 |
| V3 simulated prices | worker 1 | worker 3 |
| V5 range-based variance | worker 1 | worker 3 |
| V6 realised variance | worker 1 | worker 3 |
| V7 walk-forward splits and look-ahead check | worker 3 | worker 6 |
| V8 losses and Diebold-Mariano test | worker 4 | workers 3 and 6 |
| V9 model confidence set | worker 5 | worker 3 |
| V10 EWMA and HAR-RV | worker 6 | worker 1 |
| V11 GARCH(1,1) | worker 7 | worker 4 |
| V12 linear network and LSTM | worker 8 | worker 2 |
| V13 small transformer | worker 8 | worker 2 |
| V14 evaluation command | worker 1 | worker 6 |

The data source (V2) and the download script (V4) are built and checked too, but they are not in this pull request. Part of the licence chain could not be verified, so they wait for Alejandro in a pull request of their own.

**Results with numbers.**

- **The textbook Diebold-Mariano test is too eager here.** When two equally good forecasts have errors that last for weeks (autocorrelation 0.9), it rejects 14% to 15% of the time at the 5% level for one-day forecasts. The version in `dm.py`, an equal-weighted cosine estimate of the variance with t critical values, rejects 5% to 6%. With errors that last for months (0.97), ours still rejects 9% to 11% at 1 and 5 days, against 17% to 34% for the textbook one. V15 should report how persistent the loss differences are. With 1,000 forecasts, ours finds a clearly better model in 97%, 94% and 65% of samples at 1, 5 and 22 days. These numbers are for QLIKE. With squared error it rejects 2% to 3% (scratch run), so expect it to find fewer real differences. Command: `uv run python -m volforecast.dm_simulation`.
- **The 90% model confidence set leaves out good models more often than stated with little data, at 22 days, or when losses are persistent.** With four equally good models and 2,500 dates it keeps all four in 89%, 90% and 86% of repeats at 1, 5 and 22 days. With 750 dates: 87%, 86% and 81%. When daily losses have autocorrelation 0.9, it keeps all four in 83% to 85% of repeats with 2,500 dates and 75% to 78% with 750. One very noisy model can protect a worse one with the default statistic. `statistic="range"` avoids that but keeps all the good models up to 8 points less often. Command: `uv run python -m volforecast.mcs_simulation`.
- **HAR needs a floor.** Least squares gave 23 forecasts at or below zero in 30,012. The floor, the smallest positive target in the fitting window, acted on 0.22% of them. This is with 500-day windows, shorter than the 1,000 days of our splits. Command: `uv run pytest -s tests/test_har.py -k floor_rarely`.
- **Range estimators are too low when prices are sampled.** With 78 prices a day, Parkinson gives 0.86 of the true variance, and Garman-Klass and Rogers-Satchell 0.80. `tests/test_ranges.py` holds the bounds.
- **Size and cost of the networks.** Linear 399 parameters, LSTM 4,707, transformer 5,635. One fit on 2,500 days takes 2 to 4, 12 to 26 and 21 to 40 seconds on one thread of a busy machine. Command: `uv run --group neural python -m volforecast.training_cost`.

**Decisions made, all before any real result.**

- Variance covers open to close. Range and intraday measures cannot see the overnight move, so GARCH uses open-to-close returns to stay on the same scale.
- The target is defined once, in `targets.py`. Models receive a copy of the days up to t and nothing else.
- QLIKE is log(forecast) + realised / forecast. It stays finite on a day with zero variance, and differences between models are the same as in the usual form.
- Splits: at least 1,000 days to train on and a refit every 66 days, expanding or rolling.
- A day is turbulent if the variance of the month up to it is in the top quarter. The label uses variance up to that day only. The threshold comes from the whole period, and no model sees it.
- Realised variance uses 5-minute returns.

**Worth knowing next time.**

- PyTorch without its CUDA packages does not import: the libraries are linked against them. The CPU build is on `download.pytorch.org`, which is blocked here. PyTorch is therefore in its own dependency group, `neural`, and CI installs all of it.
- `check_no_look_ahead` tries five dates by default and can miss a leak that touches few days. Give it many dates on a short table. It cannot see data that a model reads from outside the table.
- One start is not enough for the GARCH fit: the optimiser reported success up to 21 log-likelihood units below the best maximum. The code uses two. They can still miss it, mostly after one isolated extreme day: by more than 0.5 units in 13 of 200 samples of 500 days with a day of 10 daily deviations, and in 57 of 200 with 20. A third start was tried and dropped: forecasts did not clearly improve and a fit took 1.8 times as long.
- Such a day hurts GARCH itself, whatever the search: with 500 days and a day of 20 deviations, QLIKE to the true variance is 0.176 at one day with the best of 72 starts, against 0.008 in samples without such a day (scratch runs).
- GARCH forecasts the scale of squared open-to-close returns. If the variance measure is higher or lower on average, GARCH carries that gap as a bias. V15 has to deal with it openly.
- The confidence set needs 660 forecast days at 22 days ahead, and refuses fewer.
- To test for leaks, change one simulated table. Two simulations of different length with the same seed do not share highs and lows.
- Merge commits need the co-author line as well.
- Most papers are on blocked hosts. The methods were written from known formulas and compared with the `arch` 9.0.0 package in throwaway environments, where HAR, EWMA, GARCH and the confidence set agree.

**New dependencies.** numpy, pandas and scipy for tables, statistics and optimisation. PyTorch for the neural models, in the group `neural`. pytest and ruff for development.

**CI.** It passed with the PyTorch install at 3aa729a. The merge of this branch waits for it to pass on the last commit too.

**Not verified.** The papers behind the methods were not read. No result on real prices exists. The transformer has not been tuned, and its forecasts vary more between seeds than those of the LSTM.

**Next.** V15 was too big, so it is split in three. V15a, several network seeds and both confidence set statistics, is ready now. V15b and V15c, the results on real prices, wait for Alejandro's decision on the data. The seeds should run in separate processes: five seeds of the transformer on 3,500 days take an estimated one to two hours on one core. On simulated prices the spread between seeds was as large as the gap between models, so one seed proves nothing.

**Questions for Alejandro.**

1. Needs Alejandro: the data source, see the second pull request.
2. Should a second HAR, fitted on QLIKE or on log variance, join the baselines? The networks are trained on QLIKE and HAR by least squares, so a win on QLIKE could come from the loss and not from the model.
3. Are 1,000 training days right for the first window? In a scratch run on six simulated markets, the LSTM trailed HAR in most cases with 1,000 days and was level with 2,500. This has to be settled before the first real result.
4. Commits end with "Claude Opus 5.5", as the routine asks, but this run used Opus 5.6. Should the line change?
5. Needs Alejandro: allow `download.pytorch.org` if the 3 GB install of PyTorch in CI should shrink to the CPU build.

## 2026-12-18: set up

Repository created with its roadmap and these rules. The daily agent starts tomorrow.
