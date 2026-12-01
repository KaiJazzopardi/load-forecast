# Entry 1 evidence · From notebook to monitored service

Working notes for the Sessions 01–04 entry, due 23 November 2026. The scope is Task 23, the Panama weekly load forecast. The tables record measured results for the student to review and interpret in their own reflection.

## Notebook baseline

| Measurement                                     | Local result                                                                           |
| ----------------------------------------------- | -------------------------------------------------------------------------------------- |
| 2019 holdout                                    | 52 Saturday–Friday weeks                                                               |
| LightGBM vs official forecast                   | 4.21% vs 4.49% weekly MAPE                                                             |
| LightGBM vs official at each day's metered peak | 4.07% vs 3.65% MAPE                                                                    |
| 2019 paired MAPE gap                            | −0.27 percentage points, 95% interval [−0.73, +0.18]                                   |
| Part B rolling model fits                       | 14 fits across 181 validation, test and monitoring weeks in 13 s on one local run      |
| Packaged training command                       | 15.97 s elapsed locally, including preparation, backtest, scoring and saving the model |

Run from the project folder with the existing data under `data/raw/panama_load/`. Use Restart and Run All in the notebook for the data tables and Part B timing. Use the command below for the packaged baseline and unit tests.

```sh
/usr/bin/time -p .venv/bin/python -m load_forecast.train
.venv/bin/python -m pytest -q
```

Raw file SHA-256 prefixes for this run are `ef52f68fc898` (metered load), `002a40a01b7d` (official forecast), and `e60a5cc5864c` (test workbook). Before submission, tie this evidence to the project commit used to reproduce it.

## Data checks

| What the card says                                                                                       | What the local run found                                                                                                                                | Consequence for the model                                                                                                                                                         | Guard or check                                                                                                                                        |
| -------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| Zero-coded official forecasts are missing                                                                | 72 hours across 13 February, 19 November and 20 November 2016                                                                                           | Counting those hours would inflate the official forecast's error                                                                                                                  | `tests/test_data.py` verifies that zeros are masked and excluded from the shared scoring set                                                          |
| Collapse threshold is half the median load at the same hour in the preceding four weeks, on non-holidays | Eight flagged hours. At noon on 20 January 2019, load was 85.19 MW against a 1,171.93 MW median                                                         | A collapse can distort evaluation. The pipeline excludes flagged targets from fitting and scoring                                                                                 | `tests/test_data.py` checks exclusion, the holiday exception and preservation of the input frame                                                      |
| Saturday forecast starts after a Tuesday 23:00 cutoff                                                    | The week of 9 February 2019 has 168 hours at horizons 73–240 h, with a cutoff on 5 February at 23:00                                                    | Wednesday–Friday must use an older weekly lag than Saturday–Tuesday                                                                                                               | `tests/test_protocol.py` checks the Tuesday-to-Wednesday lag transition. Feature construction asserts that lag positions stay at or before the cutoff |
| Packaged test temperature may contain target-hour actuals                                                | Tocumen temperatures match the observed hour in all 14 test workbook sheets                                                                             | Target-hour actual temperatures would leak future information. The notebook's retrospective weather experiment produced 3.78% 2019 MAPE versus 4.21% for the cutoff-safe baseline | Notebook Section 1 aligns workbook temperatures to observations. Baseline features use a pre-cutoff proxy                                             |
| Adjacent hour investigated beyond the card's noon example                                                | At 11:00 on 20 January 2019, load was 704.64 MW against a 1,159.30 MW median (60.8%). The official forecast was 1,153.50 MW, an absolute error of 63.7% | This hour remains in the scoring set under the existing rule. The record alone cannot establish the cause                                                                         | The notebook's data checks display both hours, their ratios and whether each is scored                                                                |

## Training logs

Session 02 Stage 4 sends timestamped training logs to stdout with a severity and module on each line. In local checks, all three logging levels produced the same fitted model and reproduced the Stage 3 baseline.

| Command setting     | What the run showed                                                                                                                                 |
| ------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| `LOG_LEVEL=INFO`    | 48,888 rows loaded from the hourly cache, 14 LightGBM fits with seed 3217, holdout scores, and a saved model trained through 31 March 2020 at 23:00 |
| `LOG_LEVEL=DEBUG`   | The same summary plus 14 per-cutoff records with fit and backtest row counts, and the 8 collapsed-load hours and 72 zero-coded forecasts            |
| `LOG_LEVEL=WARNING` | The successful run saved an identical model and emitted no records                                                                                  |

Reproduce from the project folder with `LOG_LEVEL=DEBUG .venv/bin/python -m load_forecast.train`. The fit counts, cutoff and scores provide evidence for the training run. Session 04 will supply the batch prediction logs and throughput measurements.

## Training command

Session 02 Stage 5 installed `load-forecast-train`. A local run from the project folder exited with status 0, logged 14 fits in 12.98 s, reproduced 4.21% 2019 MAPE and 4.07% daily-peak MAPE, and saved the same fitted booster as the earlier baseline.

| Check                                                                                                         | Observed result                                                                                   |
| ------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- |
| `.venv/bin/load-forecast-train` with a temporary `MODEL_PATH`                                                 | Exit 0 and a readable model at the configured path                                                |
| Installed command and `.venv/bin/python -m load_forecast.train` with `CONFIG_PATH` pointing to a missing file | Both exited 1, logged `Training failed` with the missing path and traceback, and created no model |

The failure check shows that a scheduler can detect an unsuccessful run from its exit status and use the log to diagnose the cause.

## Testing the training pipeline

Session 02 Section 4 used eight weeks of synthetic hourly data with seed 3217. The fixtures run locally without the Panama data or Kaggle access.

| Check                                                                                      | Observed result                                                                                                                                             |
| ------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `.venv/bin/python -m pytest -q`                                                            | Seven tests passed, covering config precedence, scoring rules, the cutoff lag switch, missing CSV columns, repeatable fitting and the training command      |
| Deliberately removed the input copy in a temporary version of `prepare_load`               | The side-effect test failed because preparation added two columns to the caller's data frame                                                                |
| Ran `python -m load_forecast.train` on the synthetic CSVs in a temporary directory         | The command exited 0, built its parquet cache and saved a readable LightGBM model                                                                           |
| Ran the installed command from the real raw Panama files with an empty processed directory | Rebuilt 48,888 hourly rows and reproduced 4.21% 2019 MAPE and 4.07% daily-peak MAPE. The rebuilt data and fitted model matched the earlier baseline exactly |

The Section 4 cold-cache check used the existing local Python environment. The Session 03 fresh-copy result is recorded below.

An environment check reproduced a `ModuleNotFoundError` when bare `pytest` resolved to Anaconda's executable. Running `.venv/bin/python -m pytest -q` used the environment where the package was installed and passed all seven tests.

## Session 03 fresh-copy reproducibility

On 14 November 2026, a temporary copy with the project files and raw inputs started with no local overrides, processed cache, model or inherited virtual environment. A fresh Python 3.14.5 environment on Apple Silicon macOS installed the exact versions in `requirements.txt` and the editable package using the commands in `README.md`. LightGBM used the host's Homebrew `libomp` 23.1.5. The CSV fingerprint prefixes matched the originals.

| Check                                          | Result                                                                                               |
| ---------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| Dependency and test checks                     | All installed pins matched, `pip check` found no conflicts, and bare `pytest` passed all seven tests |
| First training run, starting from the raw CSVs | Built a 48,888-row hourly cache and completed 14 fits in 12.42 s                                     |
| Second run, starting from the rebuilt cache    | Completed 14 fits in 12.51 s and produced an identical fitted LightGBM booster                       |
| 2019 holdout, both runs                        | 4.21% MAPE and 4.07% daily-peak MAPE, with the official forecast at 4.49% and 3.65%                  |

The seed is 3217 for Python, NumPy and LightGBM. The chronological holdout preserves the information available at the Tuesday cutoff. This check establishes reproducibility on the tested host.

## Session 03 prediction API

The batch training command publishes a historical forecast snapshot after running the shared preprocessing and rolling backtest. The API loads it once at startup and serves those values directly. This avoids a second preprocessing path. All 30,408 hourly values across 181 stored weeks matched the earlier notebook backtest exactly.

| HTTP check on local Uvicorn                                   | Result                                                             |
| ------------------------------------------------------------- | ------------------------------------------------------------------ |
| `GET /health`                                                 | HTTP 200 and `{"status":"ok"}`                                     |
| `GET /forecast?week=2019-02-09`                               | HTTP 200, with all 168 hourly values matching the snapshot         |
| Example forecast cutoff and training cutoff                   | 5 February 2019 at 23:00 and 1 January 2019 at 23:00, respectively |
| Example fitted model fingerprint                              | SHA-256 prefix `564628a04832`                                      |
| Sunday 10 February 2019 and unavailable Saturday 27 June 2020 | HTTP 422 and 404, respectively                                     |

The seven tests passed, including the synthetic training-to-API check. The local HTTP check also confirmed that the service logs the requested week and fitted model fingerprint. The example commands are in the README.

The terminal later selected Anaconda's `uvicorn`, which could not import the package installed in the project environment. The README shows how to activate `.venv`, refresh zsh's command lookup with `rehash`, and verify the path before running bare `uvicorn`. An endpoint check with the project environment returned HTTP 200 and all 168 hours for the example week.

## Session 03 container

The Stage 9 Dockerfile uses Python 3.14.5 on Debian slim and installs the pinned Python dependencies plus the OpenMP runtime for LightGBM. It rebuilds the forecast snapshot from the two raw CSVs at image build time. The API loads that snapshot at startup. The build context excludes the local Python environment, settings overrides, cache, and saved models.

On 15 November 2026, Docker Desktop 4.99.0 with Docker Engine 29.9.3 built and ran `load-forecast:0.1` on Apple Silicon. The seven local tests also passed.

| Check                                       | Observed result                                                                                                         |
| ------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| Image size from `docker image inspect`      | 1,325,099,959 bytes (1.33 GB), Linux ARM64, platform manifest prefix `bda116470a7e`                                     |
| Build-time training                         | Rebuilt the cache from the CSVs and completed 14 fits in 13.88 s                                                        |
| 2019 holdout on Linux                       | LightGBM at 4.21% MAPE and 4.07% daily-peak MAPE. Official forecast at 4.49% and 3.65%                                  |
| Container serving parity                    | Both API calls returned HTTP 200. The week of 9 February 2019 matched all 168 values and metadata in the Linux snapshot |
| Comparison with the macOS backtest snapshot | All 30,408 hourly values across 181 weeks matched exactly                                                               |
| Shutdown                                    | `docker stop` took 0.59 s, and the container exited with status 0                                                       |
| Runtime configuration failure               | A missing `CONFIG_PATH` produced a traceback and exit status 1                                                          |
| Cached rebuild                              | Docker reused all build steps and produced the same platform manifest                                                   |

The [Docker instructions](../README.md#build-and-run-with-docker) show how to reproduce the build, size measurement, and HTTP comparison.

## Session 04 prediction records

Stage 10 runs the API and PostgreSQL together with Docker Compose. Each successful forecast request stores one row with its request time, target week, forecast cutoff, training cutoff, model fingerprint, and all 168 hourly values. The model fingerprint identifies the fitted model that produced that week's forecast. PostgreSQL keeps the records in the `db-data` volume. During a database outage the API returns the forecast and logs the failed write.

On 15 November 2026, the `load-forecast:0.2` build reproduced 4.21% MAPE and 4.07% daily-peak MAPE on the 2019 holdout. The Compose API was tested on host port 8889 because 8888 was occupied.

| Check                                                      | Observed result                                                                                                                                                                            |
| ---------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Requests for 9 February 2019, 1 June 2019 and 4 April 2020 | Three rows with distinct model fingerprint prefixes `564628a04832`, `2649978f2a42` and `f72822a354c9`. All 504 hourly values and the forecast metadata matched the HTTP responses exactly. |
| Invalid weekday and unavailable Saturday                   | HTTP 422 and 404, respectively. The row count stayed at three.                                                                                                                             |
| Removed and recreated both containers                      | All three rows survived.                                                                                                                                                                   |
| Stopped PostgreSQL temporarily                             | The API returned the same forecast, logged the failed insert, and the row count stayed at three after recovery.                                                                            |

The outage illustrates a monitoring trade-off. A successful HTTP response can coincide with a gap in the prediction record.

## Session 04 monitoring replay

On 16 November 2026, all four Compose services ran on the Apple Silicon Mac. Prometheus scraped the API every five seconds. I replayed five February 2020 weeks followed by five weeks beginning 28 March 2020, with each group given the same request schedule. The full date lists and replay commands are in `monitoring/traffic.py` and the README.

| Measurement                                                       | February weeks | Weeks from 28 March |
| ----------------------------------------------------------------- | -------------: | ------------------: |
| Successful weekly responses                                       |            280 |                 280 |
| Observed weekly responses per second                              |           4.01 |                4.01 |
| Client p95, including HTTP and JSON decoding                      |       47.89 ms |            64.10 ms |
| Prometheus handler p95 estimate, including the database write     |       32.00 ms |            61.46 ms |
| Mean pre-cutoff seven-day load from histogram counters            |    1,268.38 MW |         1,082.89 MW |
| Mean weekly MAPE against metered load for the five selected weeks |          3.17% |               9.33% |

The historical batch backtest generated 181 weeks and 30,408 hourly values in 14.64 seconds of backtest time, including 14 fits. That is 12.36 weekly forecasts per second for this historical workload. The HTTP replay measures separately how fast stored forecasts are served.

The request count held steady as the load feature fell by 14.6%. The API kept serving valid responses even as the later group's forecast error rose. The error comparison uses metered outcomes and describes these selected weeks, which span two fitted model versions in the later group.

PostgreSQL recorded all 560 requests. The [Grafana dashboard capture](diary-entry-1-grafana.png) shows the request rate, latency, and the drop in the input feature over the replay.

## Evidence to add before submission

- Complete the four-layer architecture diagram, compare weekly batch plus dispatch sign-off with an alternative using measured results, and record the AI Act classification with the provision, provider and deployer.
- Assemble the 400–600-word written PDF, a PDF deck with 5–8 content slides, and an own-voice video of up to five minutes. Use the same investigation across all three.
- Disclose AI help with the refactor, checks and preparation of these evidence notes. Review the findings and add your own choices, surprises and evidence that would change your view.
