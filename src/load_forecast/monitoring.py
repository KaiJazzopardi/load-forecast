"""Build a retrospective weekly drift and forecast-quality monitoring report."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import load_config
from .evaluation import weekly
from .train import prepare_backtest


def population_stability_index(reference, current, *, bins: int) -> float:
    """Calculate PSI using quantile bins fixed from the reference population."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]
    if not len(reference) or not len(current):
        raise ValueError("PSI requires non-empty reference and current feature values")

    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    expected = np.histogram(reference, bins=edges)[0] / len(reference)
    observed = np.histogram(current, bins=edges)[0] / len(current)
    expected = np.clip(expected, 1e-6, None)
    observed = np.clip(observed, 1e-6, None)
    expected /= expected.sum()
    observed /= observed.sum()
    return float(np.sum((observed - expected) * np.log(observed / expected)))


def _forecast_array(df: pd.DataFrame, stream, model_path: Path) -> np.ndarray:
    """Align the saved hourly forecast snapshot to the processed data index."""
    path = model_path.with_name(f"{model_path.name}.forecasts.json")
    if not path.exists():
        raise FileNotFoundError(f"Forecast snapshot not found: {path}; run training first")
    forecasts = json.loads(path.read_text(encoding="utf-8"))
    predictions = np.full(len(df), np.nan)
    for week in stream:
        key = pd.Timestamp(week).date().isoformat()
        if key not in forecasts:
            raise ValueError(f"Forecast snapshot is missing monitoring week {key}")
        hours = forecasts[key]["hours"]
        if len(hours) != 168:
            raise ValueError(f"Expected 168 hourly forecasts for {key}, found {len(hours)}")
        positions = df.index.get_indexer(pd.to_datetime([row["timestamp"] for row in hours]))
        if (positions < 0).any():
            raise ValueError(f"Forecast snapshot timestamps do not align for {key}")
        predictions[positions] = [row["load_mw"] for row in hours]
    return predictions


def _psi_for_week(reference, current, features, *, bins: int) -> dict:
    scores = {
        feature: population_stability_index(reference[feature], current[feature], bins=bins)
        for feature in features
    }
    scores["psi_composite"] = float(np.mean(list(scores.values())))
    return scores


def build_report(config: dict) -> pd.DataFrame:
    """Return one row per stream week with drift and scored model quality."""
    df, features, _, _, stream = prepare_backtest(config)
    prediction = _forecast_array(df, stream, config["model_path"])
    metrics = weekly(df, prediction, stream)
    settings = config["monitoring"]
    selected = settings["drift_features"]
    reference_start = pd.Timestamp(settings["reference_start"])
    reference_end = pd.Timestamp(settings["reference_end"])
    calibration_start = pd.Timestamp(settings["calibration_start"])
    calibration_end = pd.Timestamp(settings["calibration_end"])

    training_rows = (
        (df.index >= reference_start)
        & (df.index < reference_end)
        & df.nat_demand.notna().values
        & ~df.anomaly.values
    )
    reference = features.loc[training_rows, selected].dropna()
    if reference.empty:
        raise ValueError("No eligible rows in the configured PSI reference period")

    calibration_weeks = [
        week for week in sorted(df.week.unique())
        if calibration_start <= week < calibration_end
    ]
    calibration_scores = []
    for week in calibration_weeks:
        current = features.loc[(df.week == week).values, selected].dropna()
        calibration_scores.append(
            _psi_for_week(reference, current, selected, bins=settings["psi_bins"])
        )
    if not calibration_scores:
        raise ValueError("No weeks in the configured PSI calibration period")
    calibration = pd.DataFrame(calibration_scores)
    drift_threshold = float(calibration.psi_composite.quantile(settings["psi_alert_quantile"]))

    rows = []
    for week in stream:
        key = pd.Timestamp(week).date().isoformat()
        current = features.loc[(df.week == week).values, selected].dropna()
        scores = _psi_for_week(reference, current, selected, bins=settings["psi_bins"])
        rows.append({"week": key, **scores, "weekly_mape": float(metrics.loc[week, "mape"])})

    report = pd.DataFrame(rows).set_index("week")
    report.index = pd.to_datetime(report.index)
    report.index.name = "week_start"
    report["rolling_mape"] = report.weekly_mape.rolling(
        settings["metric_window_weeks"], min_periods=settings["metric_window_weeks"]
    ).mean()
    report["mape_available_after"] = report.index + pd.Timedelta(days=7)
    report["psi_alert"] = report.psi_composite > drift_threshold
    consecutive = settings["psi_alert_consecutive_weeks"]
    report["persistent_psi_alert"] = (
        report.psi_alert.astype(int).rolling(consecutive, min_periods=consecutive).sum() == consecutive
    )
    report["retraining_trigger"] = (
        report.persistent_psi_alert
        & (report.rolling_mape > config["gate"]["threshold"])
    )
    report.attrs["psi_alert_threshold"] = drift_threshold
    report.attrs["psi_calibration_p95"] = drift_threshold
    report.attrs["reference_start"] = reference_start
    report.attrs["reference_end"] = reference_end
    report.attrs["calibration_start"] = calibration_start
    report.attrs["calibration_end"] = calibration_end
    return report


def plot_report(report: pd.DataFrame, output_dir: Path, *, metric_threshold: float) -> Path:
    """Save the drift and forecast metric on a shared weekly time axis."""
    output_dir.mkdir(parents=True, exist_ok=True)
    figure, drift_axis = plt.subplots(figsize=(11, 5.8), constrained_layout=True)
    metric_axis = drift_axis.twinx()

    drift_axis.plot(
        report.index, report.psi_composite, color="#007f7b", linewidth=2,
        marker="o", markersize=4, label="Composite input PSI",
    )
    drift_axis.axhline(
        report.attrs["psi_alert_threshold"], color="#007f7b", linestyle="--", linewidth=1.4,
        label=f"PSI alert ({report.attrs['psi_alert_threshold']:.2f}; calibration 95th percentile)",
    )
    metric_axis.plot(
        report.index, report.weekly_mape * 100, color="#aa3c56", alpha=0.55,
        linewidth=1, marker="o", markersize=3, label="Weekly MAPE",
    )
    metric_axis.plot(
        report.index, report.rolling_mape * 100, color="#aa3c56", linewidth=2.2,
        label="13-week rolling MAPE",
    )
    metric_axis.axhline(
        metric_threshold * 100, color="#aa3c56", linestyle="--", linewidth=1.4,
        label=f"Metric threshold ({metric_threshold:.2%})",
    )

    triggered = report.index[report.retraining_trigger]
    if len(triggered):
        trigger_week = triggered[0]
        review_date = trigger_week + pd.Timedelta(days=7)
        drift_axis.axvline(review_date, color="#444444", linestyle=":", linewidth=1.5)
        drift_axis.annotate(
            f"Earliest review\n{review_date:%d %b %Y}",
            xy=(review_date, report.loc[trigger_week, "psi_composite"]),
            xytext=(10, -35), textcoords="offset points", fontsize=8,
            arrowprops={"arrowstyle": "->", "color": "#444444"},
        )

    drift_axis.set_title("Weekly input drift and forecast error · 2020 monitoring stream")
    drift_axis.set_xlabel("Forecast week (Saturday start)")
    drift_axis.set_ylabel("Composite PSI (mean across four input features)", color="#007f7b")
    metric_axis.set_ylabel("MAPE (%)", color="#aa3c56")
    drift_axis.xaxis.set_major_locator(mdates.MonthLocator())
    drift_axis.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    drift_axis.grid(axis="y", alpha=0.2)
    lines, labels = [], []
    for axis in (drift_axis, metric_axis):
        handles, axis_labels = axis.get_legend_handles_labels()
        for handle, label in zip(handles, axis_labels, strict=True):
            if not label.startswith("_"):
                lines.append(handle)
                labels.append(label)
    drift_axis.legend(lines, labels, loc="upper left", frameon=False, fontsize=8)

    path = output_dir / "task-5-drift-and-mape.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    return path


def _git_provenance() -> tuple[str, bool]:
    """Return the checked-out commit and whether project code/config is dirty."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(subprocess.run(
            [
                "git", "status", "--porcelain", "--untracked-files=no", "--",
                "src/load_forecast", "config", "pyproject.toml", "requirements.txt",
            ],
            capture_output=True, text=True, check=True,
        ).stdout.strip())
        return commit, dirty
    except (OSError, subprocess.CalledProcessError):
        return "unknown", True


def _log_mlflow_report(config: dict, report: pd.DataFrame, csv_path: Path, figure_path: Path) -> str:
    """Log the monitoring series, its source model and generated artifacts."""
    try:
        import mlflow
        from mlflow import MlflowClient
    except ImportError as error:
        raise RuntimeError(
            "Install MLflow with `python -m pip install -e '.[mlops]'` to log this report"
        ) from error

    tracking_uri = config["mlflow"]["tracking_uri"]
    source_run_id = config["monitoring"]["source_model_run_id"]
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(config["mlflow"]["experiment"])
    client = MlflowClient()
    source_run = client.get_run(source_run_id)
    commit, code_dirty = _git_provenance()
    snapshot_path = Path(config["model_path"]).with_name(
        f"{Path(config['model_path']).name}.forecasts.json"
    )
    snapshot_sha256 = hashlib.sha256(snapshot_path.read_bytes()).hexdigest()
    settings = config["monitoring"]
    metrics = {
        "monitoring_week_count": float(len(report)),
        "psi_alert_threshold": float(report.attrs["psi_alert_threshold"]),
        "psi_alert_week_count": float(report.psi_alert.sum()),
        "mean_weekly_mape": float(report.weekly_mape.mean()),
        "max_weekly_mape": float(report.weekly_mape.max()),
        "psi_mape_correlation": float(report.psi_composite.corr(report.weekly_mape)),
        "mape_gate_threshold": float(config["gate"]["threshold"]),
        "retraining_trigger_week_count": float(report.retraining_trigger.sum()),
    }
    for week, row in report.iterrows():
        period = week.strftime("%Y%m%d")
        for column in ("psi_composite", "weekly_mape", "rolling_mape"):
            value = float(row[column])
            if np.isfinite(value):
                metrics[f"{column}_{period}"] = value
        metrics[f"psi_alert_{period}"] = float(row.psi_alert)
        metrics[f"retraining_trigger_{period}"] = float(row.retraining_trigger)

    params = {
        "monitoring_start": report.index.min().date().isoformat(),
        "monitoring_end": report.index.max().date().isoformat(),
        "source_model_run_id": source_run_id,
        "drift_features": ",".join(settings["drift_features"]),
        "psi_bins": settings["psi_bins"],
        "psi_alert_quantile": settings["psi_alert_quantile"],
        "psi_alert_consecutive_weeks": settings["psi_alert_consecutive_weeks"],
        "metric_window_weeks": settings["metric_window_weeks"],
        "reference_period": f"{settings['reference_start']} to {settings['reference_end']}",
        "calibration_period": f"{settings['calibration_start']} to {settings['calibration_end']}",
    }
    with mlflow.start_run(run_name="monitoring-2020-retrospective") as run:
        mlflow.log_params({key: str(value) for key, value in params.items()})
        mlflow.log_metrics(metrics)
        tags = {
            "run_type": "retrospective_monitoring",
            "git_commit": commit,
            "git_code_dirty": str(code_dirty).lower(),
            "source_model_run_id": source_run_id,
            "source_snapshot_sha256": snapshot_sha256,
            "holdout_sha256": config["holdout"]["sha256"],
        }
        for key in ("data_sha256", "raw_data_sha256", "holdout_sha256"):
            value = source_run.data.tags.get(key)
            if value:
                tags[f"source_{key}"] = value
        mlflow.set_tags(tags)
        mlflow.log_artifact(str(csv_path), artifact_path="monitoring")
        mlflow.log_artifact(str(figure_path), artifact_path="monitoring")
    return run.info.run_id


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/config.yaml"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("entries/entry-02/evidence/figures")
    )
    parser.add_argument(
        "--log-mlflow", action="store_true",
        help="log summary and weekly monitoring metrics plus artifacts to MLflow",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    report = build_report(config)
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "task-5-monitoring.csv"
    report.to_csv(csv_path, float_format="%.8f")
    figure_path = plot_report(
        report, output_dir, metric_threshold=config["gate"]["threshold"]
    )
    if args.log_mlflow:
        run_id = _log_mlflow_report(config, report, csv_path, figure_path)
        print(f"MLflow monitoring run: {run_id}")
    first_trigger = report.index[report.retraining_trigger]
    print(f"Monitoring periods: {len(report)} weeks ({report.index.min():%Y-%m-%d} to {report.index.max():%Y-%m-%d})")
    print(f"Composite PSI alert threshold: {report.attrs['psi_alert_threshold']:.4f}")
    print(f"PSI-alert weeks: {int(report.psi_alert.sum())}/{len(report)}")
    print(f"Mean weekly MAPE: {report.weekly_mape.mean():.2%}; max: {report.weekly_mape.max():.2%}")
    if len(first_trigger):
        trigger_week = first_trigger[0]
        print(f"First trigger period: week of {trigger_week:%Y-%m-%d}; "
              f"earliest review after actuals: {(trigger_week + pd.Timedelta(days=7)):%Y-%m-%d}")
    else:
        print("No retraining trigger")
    print(f"Saved {csv_path} and {figure_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
