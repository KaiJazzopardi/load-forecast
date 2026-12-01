# Monitoring plan

## Signals and reference periods

The retrospective monitoring window is the 25 complete forecast weeks from **4 January to 20 June 2020**. Each point is a Saturday-starting forecast week. The drift signal and forecast score are plotted against that same weekly axis in [the monitoring figure](figures/task-5-drift-and-mape.png); the underlying values are in [the weekly CSV](figures/task-5-monitoring.csv).

The input signal is a composite Population Stability Index (PSI), the arithmetic mean of PSI for four load-history inputs: `lag_672`, `lag_504`, `lag_week_avail` and `level_7d`. These are among the LightGBM model's strongest gain-ranked inputs. For each feature, ten quantile bins are fixed from eligible training-period rows from **7 February 2015 through 31 December 2016**. The 2019 frozen holdout is not used to set the drift reference or threshold.

To set a data-specific warning limit, the same weekly PSI calculation is applied to the pre-holdout calibration period **2017–2018**. Its 95th percentile is **3.9604**. This is a composite, hourly, season-sensitive PSI, so generic textbook PSI cut-offs are not used. A warning is raised when the composite is above 3.9604 for **two consecutive weeks**.

The performance signal is weekly MAPE, calculated with the project scoring mask (metered load and official forecast available; collapsed-load anomalies excluded). The chart also shows the trailing **13-week mean** to align the retraining review with the configured 13-week refit cadence. The horizontal metric line is **4.67%**, the preselected weekly MAPE gate threshold from Task 3.

## Observations and policy

- The composite PSI ranged from **4.53 to 6.36** during 2020. All 25 weeks exceeded the 3.9604 limit; the two-week warning therefore began on **11 January 2020**. This is an input-drift warning, not proof that the model has become inaccurate.
- Mean weekly MAPE was **6.25%**, and the worst week was **19.55%** (week starting 21 March). The next week was **18.24%**. The relationship was not monotonic: the observed correlation between weekly composite PSI and weekly MAPE was **−0.32**. PSI was already elevated before the large March error spike, so PSI alone would not have identified when model quality deteriorated.
- The trailing 13-week mean MAPE first exceeded 4.67% at the point labelled **28 March 2020**, at **6.84%**, while the PSI warning remained active. That point is the start of the 13th forecast week, not the time the full-week score became available. Actual demand for that week runs through Friday 3 April, so the earliest operational review is **4 April 2020**. The next model block was already trained through **31 March 2020**; this retrospective trigger could not have caused that fit.

**Operational proposal:** raise an investigation alert after two consecutive weekly PSI values exceed the calibrated 3.9604 limit. Do not retrain from PSI alone. After actuals arrive, at each 13-week review, trigger a candidate retraining run when the trailing 13-week mean MAPE exceeds 4.67% while the PSI warning is active. For this retrospective stream, that review first becomes possible on 4 April; a candidate could then be evaluated for a later forecast block. Validate it on a new chronological evaluation window and log it to MLflow; a human model owner must approve any champion-alias change. If PSI remains high but MAPE remains below the gate, investigate the inputs and keep monitoring rather than retraining automatically.

This policy separates a leading input signal from a delayed outcome signal. PSI is available from forecast-time inputs; MAPE becomes available only after actual demand arrives. In the historical stream, the drift warning started early; the first qualifying 13-week MAPE window was labelled 28 March, and its outcome-based review became possible on 4 April.

## Limits and reproduction

This is a retrospective plan on 25 historical weeks, not a live alerting service. The short stream includes a sharp regime change and cannot establish long-run false-alarm rates. The PSI limit is specific to the stated feature set, binning, and reference/calibration periods; it must be recalibrated only through a reviewed process using stable, non-holdout data. The reported correlation is descriptive and does not establish that drift caused forecast error.

With the project's data and saved forecast snapshot available, install the optional plotting dependency and regenerate the report from the repository root:

```sh
.venv/bin/python -m pip install -e '.[monitoring]'
MPLCONFIGDIR=/tmp/load-forecast-mpl MPLBACKEND=Agg .venv/bin/python -m load_forecast.monitoring
```
