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
- [ ] **V21. More assets.** One asset cannot answer the research question. Needs Alejandro: request access to VOLARE and read its terms, or choose a fallback in `docs/data-sources.md`.
