# Task 15 — Contribution of calendar graph context

| LightGBM variant | Mean weekly MAPE | Mean weekly daily-peak MAPE | MLflow run ID |
|---|---:|---:|---|
| Baseline, projected holiday flag and holiday ID | 4.6511% | 5.0002% | `3e904cb0ba5e4d9ebcee811766b04b40` |
| Knowledge-informed, same inputs plus RDF calendar context | 4.6300% | 4.8755% | `9a332ff4f6994e6dbee7c5c6bc1b03f1` |

Both variants used the same 52 frozen holdout weeks (week starts 5 January to 28 December 2019), 8,731 eligible hours, seed 3217, Tuesday 23:00 information cutoff, weather proxies, and 13-week rolling refits. Models fit the same expanding training windows. Weekly MAPE is the primary metric, with daily-peak MAPE as a secondary metric. The source commit for both runs is [e43289b](https://github.com/KaiJazzopardi/load-forecast/commit/e43289b2d164ee17740093255d16b59a63223260).

For each training and scoring week, only calendar observations through its own cutoff inform the forecast calendar. A future date receives a holiday flag and ID when the same month, day, and holiday ID appeared in at least two distinct observed years and the date has an unambiguous ID. The knowledge-informed variant queries RDF graphs built from the same calendar observations and projections to add bridge-day status, holiday-period code, and days to and since a holiday. Both variants omit the school flag and leave calendar-driven lag replacement disabled. The historical flags serve as a proxy for information available at the time. This projection can miss movable holidays and does not recreate an archived forecast-date calendar.

Compared with the baseline, graph context reduced weekly MAPE by **0.0211 percentage points**. The 95% paired bootstrap interval over holdout weeks was **−0.1458 to +0.1070 percentage points** (2,000 resamples). The interval spans zero, leaving the improvement uncertain in this one-seed comparison. The measured difference applies to the added graph-derived features under this shared calendar projection.

Both runs store the per-week scores and the graph fingerprint for each holdout week as MLflow artifacts. The frozen holdout SHA-256 is `e18607b9121e09b3e64c2b93dcbdc5eb8ddd8fb1f491dd318e50afc1a277b7e7`. The fingerprint of the ordered holdout graph manifest is `8e4fb4e0eeb351810f91fa50a92f6dc4fc6acc0bbfc2a0e6dc1a9e7114de6ea2`.

To reproduce both runs, check out the source commit, use the project's configured data and tracking server, install the `mlops` extra, and run `python -m load_forecast.calendar_ablation`.
