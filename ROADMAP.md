# Roadmap

Each item says what it needs first, which files it changes and when it is done. Items with nothing left under "Needs" can be built at the same time. Put tests for a new module in a new test file. `docs/workers.md` explains how the work is shared.

## Agreed interfaces

The code is in `src/volforecast/types.py`, which checks each table.

- **Prices:** a pandas DataFrame per asset, indexed by date in ascending order, with columns `open`, `high`, `low` and `close`.
- **Variance:** a pandas Series of daily variance, not annualised, on the same index. It covers open to close, because range and intraday measures cannot see the overnight move. A model that uses returns takes log(close / open).
- **History:** prices plus a `variance` column. It is all a model receives.
- **Forecaster:** `fit(history) -> None` and `predict(history, horizon) -> float`, the mean daily variance over the next `horizon` days, above zero. `history` ends at time t and nothing later is ever passed in. `fit` prepares all three horizons.
- **Target:** `targets.forward_mean_variance`, the only definition of what is forecast.
- **Forecast table:** columns `asset`, `date`, `horizon`, `model`, `forecast` and `realised`.

Everything is built and tested on the simulated prices from V3 first. Results on simulated prices test the code. They say nothing about markets and never go in the README as findings. What the first results on real prices compare, and how they are judged, is fixed in `docs/protocol.md`.

## Foundations

- [x] **V1. Project skeleton.** `uv` project, package `volforecast`, tests, CI on GitHub Actions, and the interfaces above as typed code.
  Needs: nothing. Files: `pyproject.toml`, `src/volforecast/types.py`, `.github/workflows/test.yml`.
  Done when: the tests run from a fresh clone with one command.
- [x] **V2. Data source.** Compare free sources of intraday or daily open, high, low and close prices for liquid assets. Check each licence on the provider's own pages. Pick one that allows publishing results, and ideally the data.
  Needs: nothing. Files: `docs/data-sources.md`.
  Done when: the comparison cites each licence page with the date it was read, and names one choice and the reason.
- [x] **V3. Simulated prices.** A generator with known true variance, calm and turbulent periods and a fixed seed.
  Needs: V1. Files: `src/volforecast/simulate.py`.
  Done when: sample variance matches the true variance within a stated tolerance.
- [x] **V4. Download script.** Fetch the chosen data and turn it into the price interface.
  Needs: V1 and V2. Files: `src/volforecast/download.py`.
  Done when: it runs from a fresh clone, reports gaps and bad rows, and commits no data the licence forbids sharing.

## Measures and evaluation

- [x] **V5. Range-based variance.** Parkinson, Garman-Klass and Rogers-Satchell from daily prices.
  Needs: V3. Files: `src/volforecast/ranges.py`.
  Done when: each matches a hand-worked example and is close to the true variance on simulated prices.
- [x] **V6. Realised variance.** From intraday returns, if the chosen source has them.
  Needs: V2 and V3. Files: `src/volforecast/realised.py`.
  Done when: it is tested on simulated intraday prices, or marked as not applicable with the reason.
- [x] **V7. Walk-forward splits.** Rolling and expanding windows, fixed before any result is seen.
  Needs: V1. Files: `src/volforecast/splits.py`.
  Done when: a test with a deliberately leaky forecaster fails for the right reason.
- [x] **V8. Losses and Diebold-Mariano test.** QLIKE, MSE and the test for horizons longer than one day.
  Needs: V1. Files: `src/volforecast/losses.py`, `src/volforecast/dm.py`.
  Done when: the test rejects about 5% of the time at the 5% level when two models are equally good, in a simulation.
- [x] **V9. Model confidence set.**
  Needs: V1. Files: `src/volforecast/mcs.py`.
  Done when: in a simulation it keeps the best model about as often as its stated level.
- [x] **V22. Diebold-Mariano test under persistent errors.** With errors that last for months, the test rejected equal models up to a quarter of the time. Cap the cosine waves behind its standard error.
  Needs: V8. Files: `src/volforecast/dm.py`, `src/volforecast/dm_simulation.py`.
  Done when: with 2,500 forecasts it rejects about 5% of the time even if errors have an autocorrelation of 0.99, and the cost in power is stated.

## Models

- [x] **V10. EWMA and HAR-RV.**
  Needs: V3. Files: `src/volforecast/models/ewma.py`, `src/volforecast/models/har.py`.
  Done when: both follow the forecaster interface and HAR recovers known coefficients from simulated data.
- [x] **V11. GARCH(1,1).**
  Needs: V3. Files: `src/volforecast/models/garch.py`.
  Done when: it recovers known parameters from simulated data within a stated tolerance.
- [x] **V12. Neural baselines.** A linear model and an LSTM on the same inputs as the transformer.
  Needs: V3. Files: `src/volforecast/models/neural.py`.
  Done when: both train on a CPU in minutes and give the same result twice with the same seed.
- [x] **V13. Small transformer** in PyTorch.
  Needs: V12, for the shared inputs and training loop. Files: `src/volforecast/models/transformer.py`.
  Done when: it trains on a CPU within one session, with its size and training time recorded.
- [x] **V19. HAR fitted on QLIKE.** Alejandro's decision of 24 December 2026. The same inputs and the same floor as the existing HAR, fitted on the loss of the networks, so that a win on QLIKE cannot come from the loss alone. In the evaluation command it is called `har-qlike`.
  Needs: V10 and V12. Files: `src/volforecast/models/har_qlike.py`.
  Done when: it recovers known coefficients from simulated data, and its QLIKE on the days it was fitted on is never above that of the least-squares HAR.
- [x] **V20. GARCH on the scale of the target.** GARCH forecasts squared daily returns, which are lower on average than realised variance. This version multiplies the forecast by the ratio of the two means in the training window. Plain GARCH stays. In the evaluation command it is called `garch-scaled`.
  Needs: V11. Files: `src/volforecast/models/garch_scaled.py`.
  Done when: on simulated prices with the variance measure multiplied by a known factor, the forecast follows the factor, and a leak test passes.

## Results

- [x] **V14. Evaluation command.** One command that writes the results table from any set of models.
  Needs: V7, V8, V9 and V10. Files: `src/volforecast/evaluate.py`.
  Done when: it runs end to end on simulated prices and labels the table as simulated.
- [x] **V15a. Network seeds, both set statistics and every pair.** An option for several network seeds, run in separate processes. A network's loss on a day is the mean over its seeds, and the table shows the best and the worst seed. The table also reports a 95% confidence interval of each difference and the confidence set with `statistic="range"`, because a very noisy model can protect a worse one in the default. A second file, `pairs.csv`, tests every pair of models.
  Needs: V13 and V14. Files: `src/volforecast/evaluate.py`.
  Done when: a run with three seeds of the transformer on simulated prices shows the spread between seeds, and two runs give the same files.
- [x] **V15b. Real prices in the evaluation command.** The same command on the downloaded data, labelled with its source and both authors, and with the four splits in `splits.py`.
  Needs: V4 and V15a. Files: `src/volforecast/evaluate.py`.
  Done when: it runs end to end on real prices with EWMA only, so that no comparison is seen before V15c, and git ignores the daily forecasts.
- [x] **V15c. Results on Bitcoin** at 1, 5 and 22 days, for calm and turbulent periods, with seeds and confidence intervals. The main run and three checks, as fixed in `docs/protocol.md` before any result.
  Needs: V15b, V19, V20 and V22. Files: `results/`.
  Done when: the four runs are published with the commands that repeat them, and the answer follows the rule in the protocol.
- [x] **V16. Ablations.** What the transformer gains from each input, as fixed in `docs/protocol.md`.
  Needs: V15b. Files: `results/bitcoin/ablations/`.
  Done when: the transformer without each input is compared with the full one, on the same days and seeds.
- [x] **V17. Write-up** with figures: question, data, method, results and limits.
  Needs: V15c and V16. Files: `docs/write-up.md`.
- [x] **V18. Licence.** MIT for the code, by Alejandro's decision of 24 December 2026. The prices keep their own licence.

## More assets

One asset cannot answer the research question. These items follow the decisions of 27 December 2026 in `docs/decisions/`.

- [x] **V21. Load VOLARE.** Log in, download the three files, check them and give the price interface with `rv5` as the variance. The login comes from `VOLARE_USERNAME` and `VOLARE_PASSWORD`. Report gaps, broken days and assets, as `download.py` does.
  Needs: V4. Files: `src/volforecast/volare.py`, `tests/test_volare.py`, `docs/data-sources.md`, `README.md` for the source.
  Done when: a made-up ZIP of the same shape goes through it in the tests, no test touches the network, a test with a false password finds it in no output, and git ignores the files. If the two variables are set, the journal gives the real counts. If not, it says so.
- [x] **V23. HAR on logarithms.** The same three averages, on the logarithm of the variance, with a correction so that the forecast of the variance is not too low on average. In the evaluation command it is called `har-log`.
  Needs: V10. Files: `src/volforecast/models/har_log.py`, `tests/test_har_log.py`.
  Done when: it recovers known coefficients from simulated data, its mean forecast is close to the mean target there, and a leak test passes.
- [x] **V24. Protocol for many assets.** Written and merged before any two models are compared on VOLARE. It fixes the assets, the splits, the rule for broken days, one network for each asset or one for all, how the answers of 50 assets become one, and the correction for testing many. It also sets a budget: the four Bitcoin runs with their ablations took two and a half hours on four cores for one asset, so 50 assets do not fit in a run without fewer refits, fewer seeds or a shared network.
  Needs: nothing. Files: `docs/protocol-many-assets.md`.
  Done when: a peer has tried to break the rule for the answer, and the time of one refit on 40 assets is measured on simulated prices.
- [x] **V25. One network for many assets.** Train the networks on all the assets of a group at once, each asset on its own scale. More data is where a transformer should gain.
  Needs: V13 and V24. Files: `src/volforecast/models/pooled.py`, `src/volforecast/walkforward.py`, tests.
  Done when: on simulated assets a leak test passes, for the days and between assets, and the time of a refit is within the budget of V24.
- [x] **V26. Results on 50 assets.**
  Needs: V21 with the real files, V23, V24 and V25. Files: `results/volare/`.
  Done when: the runs of the protocol are published with their commands, and the answer follows its rule, whatever it is.
- [x] **V29. Two ideas on Bitcoin, as exploration.** A transformer with its size chosen on the first 1,000 days only, and the plain average of the forecasts of the transformer and `har-log`.
  Needs: V23. Files: `src/volforecast/evaluate.py`, `results/bitcoin/exploratory/`, `docs/write-up.md`.
  Done when: both are in a table of their own that says they were thought of after the first answer, and the first answer does not change.

- [x] **V31. Cheaper forecasts.** Added on 30 December 2026, because a run on 50 assets makes 340,000 forecasts for each model and seed.
  Needs: V25. Files: `src/volforecast/walkforward.py`, `types.py`, `models/neural.py`, `models/pooled.py`.
  Done when: every forecast of every model has the same bits as before.

## The front of the project

- [x] **V27. A README that explains itself.** The answer in one sentence and one picture that anybody can read in ten seconds. Then a drawing of what a volatility forecast is, made from simulated prices and labelled as such, and a drawing of how the race works: train, forecast, move on. Badges for CI and the licence.
  Needs: nothing. Files: `README.md`, `docs/images/`, `src/volforecast/figures.py`.
  Done when: a peer who has not read the code can explain the project from the first screen, each picture has a command that draws it, no picture shows a daily series of real prices, and the file stays under 80 lines.
- [x] **V28. A page to explore the results.** One static page: pick a horizon, a run and two models, and see the gap, its interval and in plain words what it means. It reads the tables in `results/`.
  Needs: V27, for the pictures and the tone. Files: `web/`, `src/volforecast/export.py`, a test that the page's data match the tables.
  Done when: it works at 375 pixels, with a keyboard, with no server and no external script, and every number on it is in a published table.
- [x] **V30. The page online.** A workflow that publishes `web/` on GitHub Pages. It is skipped until Alejandro sets the source of Pages to "GitHub Actions" in the repository settings.
  Needs: V28. Files: `.github/workflows/pages.yml`.
  Done when: the workflow is ready, and the journal asks Alejandro to set the source of Pages to "GitHub Actions" in the repository settings.

## What the transformer has to learn

Two ideas thought of after the answer on 50 assets, and after seeing that most of the gap comes from the crash of spring 2020. The test period has been seen, so everything here is exploratory: it goes in tables of its own, and neither first answer changes.

- [ ] **V32. Correct the formula instead of replacing it.** The transformer learns only what HAR on logarithms misses: its forecast is the forecast of `har-log` times the exponential of the network's output. The output layer starts at zero, so training starts at `har-log`. The regression of each asset is fitted on the days its network trains on, also while the number of epochs is counted.
  Needs: V26. Files: `src/volforecast/models/residual.py`, `tests/test_residual.py`, `src/volforecast/many_assets.py`, `results/volare/exploratory/residual/`.
  Done when: an untrained network gives the forecasts of `har-log`, a leak test passes for days and between assets, and a table on the days, splits and seeds of the main run compares it with `har-log` and with the plain transformer, labelled as exploratory.
- [ ] **V33. Inputs and outputs relative to the recent level.** In each window, the variance is divided by its mean over the last 22 days, and the network forecasts a multiple of that mean. This tries one suspected reason for the low forecasts of spring 2020, that the network does not go beyond levels it has seen.
  Needs: V26. Files: `src/volforecast/models/relative.py`, `tests/test_relative.py`, `src/volforecast/many_assets.py`, `results/volare/exploratory/relative/`.
  Done when: multiplying every variance in a window by a constant multiplies the forecast by it, a leak test passes, and a table like that of V32 shows it with all days and without 15 February to 30 April 2020.
- [ ] **V34. Both together.** The correction of V32 on the relative inputs of V33.
  Needs: V32 and V33. Files: `src/volforecast/models/residual.py`, `src/volforecast/many_assets.py`, `results/volare/exploratory/both/`, `docs/write-up-many-assets.md`.
  Done when: one table compares the plain transformer, each idea alone, both and `har-log`, and the write-up reports it as exploratory, whatever it shows.

## More questions, also exploratory

Thought of at the same time as V32 to V34, so the same rule holds: tables of their own, and neither first answer changes. The daily forecasts are not in git, so an item that reads them has to make them again first.

- [ ] **V35. When does each model win?** Compare the transformer and `har-log` on days that were calm or turbulent by what was known on the day, and in each group of assets. Then try one rule that chooses or averages the two, written down before it is run.
  Needs: V26. Files: `docs/protocol-regimes.md`, `src/volforecast/regimes.py`, `tests/test_regimes.py`, `results/volare/exploratory/regimes/`.
  Done when: the split and the rule use no data after the day of the forecast, a leak test passes, and a table compares the rule with each of the two models.
- [ ] **V36. Risk ranges.** Turn the forecasts of one day ahead into value-at-risk at 1% and 5%: the loss from open to close that should be exceeded that often. Every model gets the same way of doing it, from its past forecasts and returns only.
  Needs: V26. Files: `src/volforecast/var.py`, `tests/test_var.py`, `results/volare/exploratory/var/`.
  Done when: the tests of how often the loss is exceeded reject about 5% of the time on simulated prices with a correct model, a leak test passes, and a table gives each model's result.
- [ ] **V37. A transformer that reads the day.** Bitcoin only: the inputs are the returns inside each recent day and not one number for each day.
  Needs: V15c. Files: `src/volforecast/models/intraday.py`, `tests/test_intraday.py`, `src/volforecast/intraday_run.py`, `results/bitcoin/exploratory/intraday/`.
  Done when: its size and inputs are written down before it sees real prices, one refit takes minutes on a CPU, a leak test passes, and a table compares it with `har-log` and the daily transformer on the same days and seeds.
- [ ] **V38. Downside and upside variance, and the noise of each day.** The [VOLARE paper](https://arxiv.org/abs/2602.19732) lists semivariances (`rsp5`, `rsn5`) and quarticity (`rq5`), which tells how noisy a day's variance is. Check that the files hold them, then give them to HAR on logarithms and to the transformer, so that both get the same new information.
  Needs: V26 and the VOLARE login. Files: `src/volforecast/volare.py`, `src/volforecast/models/semivariance.py`, `tests/test_semivariance.py`, `results/volare/exploratory/semivariance/`, `docs/data-sources.md`.
  Done when: a table compares both models with and without the new inputs, or `docs/data-sources.md` says the files do not hold them.

## From the literature

What each paper says, and how much of it was read, is in [docs/literature.md](docs/literature.md). The rule of V32 to V38 holds here too: all exploratory.

- [ ] **V39. A stronger HAR.** Our formulas are fitted once a year on 50 assets. [Audrino and Chassot](https://arxiv.org/abs/2406.08041) find that HAR is very sensitive to how often and on how many days it is fitted. Try daily fitting, windows of different lengths and weighted least squares, and choose on the first 1,000 days of each asset only.
  Needs: V26. Files: `src/volforecast/models/har_schemes.py`, `tests/test_har_schemes.py`, `results/volare/exploratory/har-schemes/`.
  Done when: the choice is recorded before the later days are scored, a leak test passes, and a table compares it with the HAR on logarithms and the transformer of the main run, saying that only the formula is refitted daily.
- [ ] **V40. The market as an input.** [Zhang and others](https://arxiv.org/abs/2202.08962) find that a proxy for market volatility helps pooled networks. Add the mean variance of the other stocks on the same day, to the transformer and to HAR on logarithms.
  Needs: V26. Files: `src/volforecast/models/market.py`, `tests/test_market.py`, `results/volare/exploratory/market/`.
  Done when: a leak test passes for days and between assets, and a table compares both models with and without the input.
- [ ] **V41. Average of the transformer and HAR on logarithms.** [Brini](https://arxiv.org/abs/2607.05291) finds that the equal average of a small pretrained model and HAR on logarithms matches the best single model on VOLARE. V29 tried the same average with our transformer on Bitcoin only.
  Needs: V26. Files: `src/volforecast/average.py`, `tests/test_average.py`, `results/volare/exploratory/average/`.
  Done when: a table compares the average with both on the days of the main run.
- [ ] **V42. A pretrained model.** Needs Alejandro. Brini finds that Tiny Time Mixers beats HAR on logarithms by a narrow margin, while most pretrained models do not. It needs a new dependency and its weights from `huggingface.co`, which is blocked.
  Needs: V26, and a yes to both. Files: `pyproject.toml`, `uv.lock`, `src/volforecast/models/pretrained.py`, `results/volare/exploratory/pretrained/`.
  Done when: the licence of the weights is recorded, and a table compares it with HAR on logarithms and our transformer.
