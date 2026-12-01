# Diary Entry 2 evidence

## Task 1 · Freeze an honest holdout

Task 23 uses the given LightGBM model with the same features, parameters, target scaling and scoring mask in both evaluations. MAPE is averaged across forecast weeks. Daily peak MAPE scores the hour of highest metered load on each day and averages by week.

| Evaluation | MLflow run ID | Scored weeks | LightGBM MAPE | LightGBM daily peak MAPE | Official MAPE |
| --- | --- | ---: | ---: | ---: | ---: |
| Random split | `cc15ff7e9d084d5985798cb25d24868c` | 52 | 3.5293% | 3.3300% | 4.2851% |
| Forward in time | `0d07dc26ae4742c1abdfa15bf3a1bf3f` | 52 | 4.2114% | 4.0713% | 4.4863% |

Both split-evaluation runs finished successfully with `git_commit=b2f6f7f472ec2bc7d7c3f3e29644385a05fc54e5` and `git_code_dirty=false`. Each records its evaluation-data fingerprint and the frozen forward-holdout fingerprint.

- **Random split.** Sample 52 distinct Saturday–Friday weeks from the 156 validation and test weeks in 2017–2019, using seed 3217. Fit once on the other eligible data from 7 February 2015 through the end of the final 2019 forecast week. This excludes the sampled weeks as training targets, but the fit can use later weeks and historical lag observations from sampled weeks.
- **Forward split.** Reproduce the task card's backtest schedule. Refit every 13 weeks using only eligible observations through the Tuesday 23:00 cutoff of the first forecast week in each block. Once observed, earlier 2019 outcomes can enter later fits as specified in the card. Score the 52 weeks whose Saturdays fall in 2019.
- **Interpretation.** Forward MAPE is 0.6821 percentage points higher. The random fit can learn from the future. The evaluation weeks and refit schedules also differ, so the gap measures the difference between the two evaluation protocols and does not isolate the effect of future training observations.

The frozen holdout covers **5 January 2019 00:00 through 3 January 2020 23:00** in Panama local time, across 52 complete forecast weeks (8,736 hourly rows before applying the scoring mask). The final Saturday is 28 December 2019. The 2020 monitoring stream starts with the forecast week of 4 January.

The SHA-256 in `config/config.yaml` is `e18607b9121e09b3e64c2b93dcbdc5eb8ddd8fb1f491dd318e50afc1a277b7e7`. It identifies a UTF-8 CSV representation of the sorted hourly records, with timestamps, cutoff and week, metered demand, raw official forecasts, source weather and calendar fields, and scoring eligibility.

Reproduce the scores and check the frozen start and fingerprint from the repository root:

```sh
.venv/bin/python -m load_forecast.holdout
```

Entry 1 baseline commit: `aa0e1691fef529144dcda6df7aee1227013125a2`.

## Task 2 · Gate it on every push

The root `Makefile` defines `ci` to run `lint`, `test`, `validate` and `gate` in that order. The GitHub Actions workflow at `.github/workflows/ci.yml` runs `make ci` on pushes and pull requests. The runner obtains the ignored datasets independently through KaggleHub; the failed-run logs show it downloading both CSV inputs before validation.

The local pipeline completed successfully with Ruff linting, all 7 tests, data and split validation, and the weekly MAPE gate. The gate reported 4.2114% against the 4.6700% threshold. The GitHub evidence is:

| Purpose | Commit | Result | Workflow run |
| --- | --- | --- | --- |
| Normal push to `main` | `e250c7826e2081fc464d9e144d599c38f4081305` | Passed | [Run 46250598746](https://github.com/KaiJazzopardi/load-forecast/actions/runs/46250598746) |
| Deliberately incorrect holdout fingerprint on `ci/fail-holdout-validation` | `60467caa204324dc0a5c6991ab36c24a75d9f2d6` | Failed in `validate` as intended; lint and all 7 tests passed | [Run 46251523476](https://github.com/KaiJazzopardi/load-forecast/actions/runs/46251523476) |
| Correct fingerprint restored on `ci/fail-holdout-validation` | `4516ff2630d209c6a4eda8e9c997114b837430e0` | Passed | [Run 46251987931](https://github.com/KaiJazzopardi/load-forecast/actions/runs/46251987931) |

The failure was caused by temporarily replacing the configured SHA-256 with zeros. Validation recomputed the holdout fingerprint as `e18607b9121e09b3e64c2b93dcbdc5eb8ddd8fb1f491dd318e50afc1a277b7e7` and stopped the pipeline. The correct fingerprint was restored and pushed, after which CI passed again. These runs show both that each push is gated and that the data integrity check rejects a changed holdout.

## Task 3 · Choose the gate metric

Weekly MAPE was selected as the gate metric, with daily-peak MAPE retained as a secondary metric. The paired 95% bootstrap intervals compare model and official-baseline weekly scores over the same 52 forward holdout weeks:

| Metric | LightGBM | Official baseline | LightGBM minus baseline, paired 95% interval |
| --- | ---: | ---: | ---: |
| Weekly MAPE | 4.2114% | 4.4863% | −0.2749 percentage points [−0.7401, +0.1842] |
| Daily peak MAPE | 4.0713% | 3.6514% | +0.4199 percentage points [−0.1114, +0.9558] |

The 4.67% threshold is the official weekly MAPE plus the interval's upper endpoint (4.4863% + 0.1842 = 4.6705%, rounded to two decimals). The model passes at 4.2114%. Because the limit is slightly above the official baseline, passing does not prove that the model outperforms the official forecast; the interval includes zero, and peak-hour MAPE is higher for LightGBM. The decision and limitations are recorded in [ADR-001](adr/ADR-001-weekly-mape-gate.md).

## Task 4 · Track and register it

Added MLflow 3.17.2 as a Compose service, using the existing Postgres service for tracking records and a persistent Docker volume for model artifacts. The UI is available locally at `http://localhost:5001` (container port 5000; host port 5000 is used by macOS Control Center on this machine). Since that address is not public, [`mlflow-run-records.md`](mlflow-run-records.md) snapshots the key parameters, metrics, commits and fingerprints for readers. The Python client and skops model serializer are installed through the `mlops` extra. Each tracked training run records its parameters, holdout metrics, Git commit, raw input CSV fingerprints, processed-frame fingerprint, frozen holdout fingerprint, gate result and logged model. The training code commit recorded by the completed runs is `bc017c3`.

Three successful runs used the same seed, LightGBM settings, refit schedule and frozen holdout; only the training window start changed. All three passed the preselected 4.67% weekly MAPE gate:

| MLflow run | Training start | Holdout weekly MAPE | Daily peak MAPE | Registry version |
| --- | --- | ---: | ---: | ---: |
| `6e1f6967bfb74e9889af2491b5ada95f` | 2015-02-07 | 4.2114% | 4.07% | 1 |
| `0bd2fa18d3274760b82dba6f9db517cc` | 2016-02-07 | 4.2513% | 4.14% | 2 |
| `12da9b340d0c45e4b9d4d6095e6ccd6d` | 2016-01-01 | 4.2019% | 4.05% | 3 |

The configured holdout fingerprint is `e18607b9121e09b3e64c2b93dcbdc5eb8ddd8fb1f491dd318e50afc1a277b7e7`; each run also records it as the `holdout_sha256` tag, alongside `data_sha256`, raw CSV SHA-256 tags and `git_commit`.

All three passing runs were registered under `load_forecast`. The `champion` alias was first pointed to version 3, confirmed in the registry listing, then rolled back to version 1. The final registry listing shows version 1 as `champion`. The alias exercise does not mean the API is serving from MLflow; serving the alias is the later Session 6 Stage 15 task.

Two unsuccessful attempts remain visible in MLflow as diagnostic runs and were not registered: run `b4a3aac6aba04cddaf99face2d8b5588` reached model logging but skops required explicit trust for LightGBM's model classes; after adding those exact trusted types, run `6e1f6967bfb74e9889af2491b5ada95f` completed. Run `f1667922b3a348f1abbaed87d5181e9b` used a training start later than the first validation cutoff and had no eligible rows for its first fit; the valid third window was set to 2016-01-01 before that run was scored.

## Task 5 · Plan the monitoring

The retrospective monitoring window is the 25 forecast weeks from 4 January through 20 June 2020. The figure plots weekly MAPE and a four-feature composite PSI on the same week axis. The PSI reference uses training-period inputs from 2015–2016; 2017–2018 calibrates the drift warning limit. The frozen 2019 holdout is not used to set the PSI threshold.

MLflow run `51d72ecac40f4097b27f31706335c81b` records the weekly PSI and MAPE values, summary metrics, the figure and CSV artifacts, and the source model run `12da9b340d0c45e4b9d4d6095e6ccd6d`. It finished with clean code commit `6e4a13013c5ac21043c2f8f737a0eb5c6c19ed67`; the run records the processed-data and frozen-holdout fingerprints. A public snapshot of this metadata is in [`mlflow-run-records.md`](mlflow-run-records.md), because the tracking UI is local.

The 2017–2018 95th-percentile composite PSI is 3.9604. All 25 monitoring weeks exceeded it, so the two-week input-drift alert began on 11 January. Weekly MAPE averaged 6.25%, peaking at 19.55% for the week of 21 March. The correlation between weekly PSI and MAPE was −0.32. PSI is a useful input warning here, but it did not track forecast error closely enough to trigger retraining on its own.

The first qualifying trailing 13-week MAPE window is labelled 28 March, at 6.84%, while the PSI alert persists. Since the full week’s actuals are needed to score it, that review could only happen after the week ended on 3 April (earliest review date: 4 April). The model block trained through 31 March was already fitted, so this retrospective trigger could not have caused that fit. A candidate retrain would be considered for a later block, validated chronologically, logged, and approved by a model owner before changing the champion alias.

See the [monitoring policy](monitoring-plan.md), [same-axis figure](figures/task-5-drift-and-mape.png) and [weekly measurements](figures/task-5-monitoring.csv). Regenerate them with `MPLCONFIGDIR=/tmp/load-forecast-mpl MPLBACKEND=Agg .venv/bin/python -m load_forecast.monitoring` after installing the optional `monitoring` extra.

## Task 6 · Write and review the model card

The model card for `load_forecast` version 1 is [`model-card-load-forecast-v1.md`](model-card-load-forecast-v1.md). It documents intended use, source data and scoring exclusions, evaluation and uncertainty, the retrospective monitoring plan, registry versions, and the difference between moving the MLflow alias and changing the API's saved snapshot.

A classmate reviewed the card against the manager, regulator and engineer-on-call perspectives. Their highest-priority feedback was that the alert response and rollback instructions did not work for the snapshot-serving API. The revision identifies the project maintainer as owner, explains the current snapshot path and fingerprint returned by `/forecast`, and adds steps to regenerate the version 1 rolling snapshot, restart the API, and verify the serving model fingerprint. It also distinguishes manual retrospective review from live alerting, clarifies the weekly and daily-peak metrics and what passing the 4.67% gate means, describes the anomaly rule and holdout exclusions, lists all three registered candidates, and corrects the daily-peak difference to 0.4199 percentage points.

The completed worksheet supplied for the review left the reviewer name and review date blank; they have not been inferred. The card revision is dated 1 December 2026. It was attached to registered version 1 in MLflow at `runs:/6e1f6967bfb74e9889af2491b5ada95f/model-card/model-card-load-forecast-v1.md`. Its SHA-256 is `759a887962813dcb9ed7fd69766d730aebcb2d9b28f6fae86352cdebf4d27ca9`; a local recomputation matched the attachment output.
