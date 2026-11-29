# Diary Entry 2 evidence

## Task 1 · Freeze an honest holdout

Task 23 uses the given LightGBM model with the same features, parameters, target scaling and scoring mask in both evaluations. MAPE is averaged across forecast weeks. Daily peak MAPE scores the hour of highest metered load on each day and averages by week.

| Evaluation | Scored weeks | LightGBM MAPE | LightGBM daily peak MAPE | Official MAPE |
| --- | ---: | ---: | ---: | ---: |
| Random split | 52 | 3.5293% | 3.3300% | 4.2851% |
| Forward in time | 52 | 4.2114% | 4.0713% | 4.4863% |

- **Random split.** Sample 52 distinct Saturday–Friday weeks from the 156 validation and test weeks in 2017–2019, using seed 3217. Fit once on the other eligible data from 7 February 2015 through the end of the final 2019 forecast week. This excludes the sampled weeks as training targets, but the fit can use later weeks and historical lag observations from sampled weeks.
- **Forward split.** Reproduce the task card's backtest schedule. Refit every 13 weeks using only eligible observations through the Tuesday 23:00 cutoff of the first forecast week in each block. Once observed, earlier 2019 outcomes can enter later fits as specified in the card. Score the 52 weeks whose Saturdays fall in 2019.
- **Interpretation.** Forward MAPE is 0.6821 percentage points higher. The random fit can learn from the future. The evaluation weeks and refit schedules also differ, so the gap measures the difference between the two evaluation protocols and does not isolate the effect of future training observations.

The frozen holdout covers **5 January 2019 00:00 through 3 January 2020 23:00** in Panama local time, across 52 complete forecast weeks (8,736 hourly rows before applying the scoring mask). The final Saturday is 28 December 2019. The 2020 monitoring stream starts with the forecast week of 4 January.

The SHA-256 in `config/config.yaml` is `e18607b9121e09b3e64c2b93dcbdc5eb8ddd8fb1f491dd318e50afc1a277b7e7`. It identifies a UTF-8 CSV representation of the sorted hourly records, with timestamps, cutoff and week, metered demand, raw official forecasts, source weather and calendar fields, and scoring eligibility.

Reproduce the scores and check the frozen start and fingerprint from the repository root:

```sh
.venv/bin/python -m load_forecast.holdout
```

Entry 1 baseline commit: `aa0e169`. The Entry 2 commit and MLflow run IDs will be recorded when the investigation is committed and logged.
