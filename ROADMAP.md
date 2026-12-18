# Roadmap

- [ ] Data source: compare free sources of intraday or daily high-low-open-close prices for liquid assets. Check each licence on the provider's own pages and write the comparison in the README. Pick one that allows publishing results, and ideally the data. Commit a download script, not data the licence forbids sharing.
- [ ] Project skeleton: `uv` project, tests, CI on GitHub Actions.
- [ ] Realized measures: realized variance from intraday returns where available, range-based estimators from daily data, with tests.
- [ ] Baselines: HAR-RV, GARCH(1,1) and EWMA, fitted walk-forward, with leakage tests.
- [ ] Evaluation harness: QLIKE, MSE, Diebold-Mariano and model confidence set, one command that writes a results table.
- [ ] Small transformer in PyTorch, plus an LSTM and a linear model on the same inputs.
- [ ] Results across horizons (1, 5 and 22 days), assets and periods. Seeds and confidence intervals.
- [ ] Ablations: what the transformer gains from each input.
- [ ] Write-up with figures: question, data, method, results and limits.
- [ ] Needs Alejandro: choose a licence. Until then nobody may reuse the code.
