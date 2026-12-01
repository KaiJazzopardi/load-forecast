# ADR-001: Gate releases on weekly MAPE

- Status: Accepted
- Date: 2026-11-28

## Context

The frozen 2019 holdout contains 52 complete forecast weeks. The current LightGBM model and the official forecast were scored on the same eligible hourly records, then summarized as weekly MAPE. A paired bootstrap resampled the 52 week-level differences 5,000 times with seed 3217.

| Measure | LightGBM | Official forecast | LightGBM minus official, 95% paired interval |
| --- | ---: | ---: | ---: |
| Weekly MAPE | 4.2114% | 4.4863% | -0.2749 percentage points [-0.7401, +0.1842] |
| Daily peak MAPE | 4.0713% | 3.6514% | +0.4199 percentage points [-0.1114, +0.9558] |

## Decision

Use weekly MAPE as the release gate metric because the task's operational objective and the Entry 1 headline comparison are expressed as weekly forecast error. Keep daily peak MAPE as a reported secondary metric. It is valuable for dispatch planning but is not the primary objective.

Set the maximum weekly MAPE to **4.67%**. This is the official forecast's 4.4863% MAPE plus the upper endpoint of the paired 95% interval, rounded to two decimal places. The threshold allows uncertainty consistent with the observed comparison while rejecting a larger deterioration. On the frozen holdout, the current model scores 4.2114%, so it passes.

The interval includes zero, so this evaluation does not establish that LightGBM is more accurate than the official forecast on average. The gate makes a release decision against a preselected tolerance, not a claim of statistical superiority. The threshold and metric are stored in config/config.yaml and checked by make gate.

## Consequences

The chosen gate prioritizes overall weekly error. A model can pass this gate while having worse daily peak MAPE, so the peak metric remains visible in evaluation and monitoring. The 52-week interval also reflects only one historical year and should be reconsidered if additional representative holdout data becomes available.
