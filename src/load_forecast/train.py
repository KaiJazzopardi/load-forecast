"""Run the baseline backtest, save its model and track the run in MLflow."""

import argparse
import hashlib
import logging
import subprocess
from pathlib import Path
from time import perf_counter

import pandas as pd

from .backtest import backtest, save_model
from .calendar_kb import build_kb, calendar_days, kb_day_features, validate_calendar
from .config import load_config
from .data import FILES, get_raw, load_panama, prepare_load, sha256
from .evaluation import summary, weekly
from .features import MAIN, attach_calendar_features, build_features, seasonal_naive
from .forecast_store import forecast_path, save_forecasts
from .logging_setup import setup_logging
from .protocol import apply_protocol, split_weeks
from .seed import set_seed

logger = logging.getLogger(__name__)


def prepare_evaluation_frame(config: dict):
    """Load the scoring inputs and chronological week splits."""
    data_dir = config["data_dir"]
    gap_hours = config["gap_hours"]
    frame = load_panama(data_dir / "raw" / "panama_load", data_dir / "processed", config["kaggle_handle"])
    frame, _ = prepare_load(frame, anomaly_ratio=config["anomaly_ratio"])
    df = apply_protocol(frame, data_end=config["data_end"], gap_hours=gap_hours)
    validation, test, stream = split_weeks(
        df, valid_start=config["valid_start"], test_start=config["test_start"], stream_start=config["stream_start"]
    )
    logger.info("Weeks: %d validation, %d test, %d stream", len(validation), len(test), len(stream))
    return df, validation, test, stream


def prepare_backtest(config: dict):
    """Prepare the given model's inputs and chronological week splits."""
    df, validation, test, stream = prepare_evaluation_frame(config)
    days = calendar_days(df)
    graph = build_kb(days)
    conforms, _, report = validate_calendar(graph)
    if not conforms:
        raise ValueError(report)
    day_features = kb_day_features(graph, days.index)
    assert day_features.kb_holiday.eq(days.holiday).all(), "KB disagrees with the holiday flag"
    assert day_features.kb_school.eq(days.school).all(), "KB disagrees with the school flag"
    df = attach_calendar_features(df, day_features)
    logger.info("Calendar graph: %d triples (SHACL validated)", len(graph))

    features = build_features(df, gap_hours=config["gap_hours"])
    return df, features, validation, test, stream


def _git_provenance() -> tuple[str, bool, bool]:
    """Return the source commit and dirty flags for the worktree and model code."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
        ).stdout.strip()
        dirty = bool(subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, check=True,
        ).stdout.strip())
        code_dirty = bool(subprocess.run(
            [
                "git", "status", "--porcelain", "--untracked-files=no", "--",
                "src/load_forecast", "config", "pyproject.toml", "requirements.txt",
            ],
            capture_output=True, text=True, check=True,
        ).stdout.strip())
        return commit, dirty, code_dirty
    except (OSError, subprocess.CalledProcessError):
        return "unknown", True, True


def _data_fingerprints(config: dict) -> dict[str, str]:
    """Hash both source CSVs and a stable manifest identifying the training inputs."""
    raw_dir = config["data_dir"] / "raw" / "panama_load"
    hashes = {
        name: sha256(get_raw(FILES[key], raw_dir, config["kaggle_handle"]))
        for name, key in (("load", "load"), ("official", "official"))
    }
    manifest = "\n".join(f"{name}:{value}" for name, value in sorted(hashes.items()))
    hashes["combined"] = hashlib.sha256(manifest.encode("utf-8")).hexdigest()
    return hashes


def _frame_fingerprint(df) -> str:
    """Hash a stable CSV representation of the processed training frame."""
    csv = df.to_csv(
        index_label="datetime",
        date_format="%Y-%m-%dT%H:%M:%S",
        float_format="%.9g",
        na_rep="NA",
        lineterminator="\n",
    )
    return hashlib.sha256(csv.encode("utf-8")).hexdigest()


def _log_run(mlflow, config: dict, run, df, features, test_weeks, predictions, models, fit_seconds) -> None:
    """Record reproducibility metadata, holdout results and the fitted model."""
    from .holdout import verify_holdout

    holdout_sha = verify_holdout(config, df, test_weeks)
    data_hashes = _data_fingerprints(config)
    scores = weekly(df, predictions, test_weeks)
    official = weekly(df, df.official.to_numpy(), test_weeks)
    metric_columns = {
        "mape": "mape",
        "daily_peak_mape": "peak_ape",
    }
    metric_name = config["gate"]["metric"]
    metric_column = metric_columns[metric_name]
    threshold = float(config["gate"]["threshold"])
    measured = float(scores[metric_column].mean())
    passed = measured <= threshold

    params = {
        "seed": config["seed"],
        "train_start": config["train_start"].date().isoformat(),
        "valid_start": config["valid_start"].date().isoformat(),
        "test_start": config["test_start"].date().isoformat(),
        "stream_start": config["stream_start"].date().isoformat(),
        "gap_hours": config["gap_hours"],
        "retrain_every_weeks": config["retrain_every_weeks"],
        "data_end": config["data_end"].isoformat(),
        "n_fits": len(models),
    }
    params.update({f"lightgbm.{key}": value for key, value in config["lightgbm"].items()})
    mlflow.log_params({key: str(value) for key, value in params.items()})
    mlflow.log_metrics({
        "holdout_mape": float(scores.mape.mean()),
        "holdout_daily_peak_mape": float(scores.peak_ape.mean()),
        "holdout_bias": float(scores.bias.mean()),
        "holdout_weekly_peak_error_mw": float(scores.weekly_peak_err_mw.mean()),
        "official_holdout_mape": float(official.mape.mean()),
        "official_holdout_daily_peak_mape": float(official.peak_ape.mean()),
        "gate_threshold": threshold,
        "training_seconds": fit_seconds,
    })
    commit, dirty, code_dirty = _git_provenance()
    mlflow.set_tags({
        "git_commit": commit,
        "git_dirty": str(dirty).lower(),
        "git_code_dirty": str(code_dirty).lower(),
        "data_load_sha256": data_hashes["load"],
        "data_official_sha256": data_hashes["official"],
        "data_sha256": _frame_fingerprint(df),
        "raw_data_sha256": data_hashes["combined"],
        "holdout_sha256": holdout_sha,
        "gate_metric": metric_name,
        "gate_passed": str(passed).lower(),
    })
    latest_week = max(models)
    train_rows = (
        (df.index >= config["train_start"]) & (df.index <= latest_week - pd.Timedelta(hours=config["gap_hours"] + 1))
        & df.nat_demand.notna().values & ~df.anomaly.values
    )
    input_example = features.loc[train_rows, MAIN].head(3)
    logged = mlflow.sklearn.log_model(
        models[latest_week],
        name="model",
        input_example=input_example,
        serialization_format="skops",
        skops_trusted_types=[
            "collections.OrderedDict",
            "lightgbm.basic.Booster",
            "lightgbm.sklearn.LGBMRegressor",
        ],
    )
    mlflow.set_tag("model_uri", logged.model_uri)
    last_run = Path("models/last_run_id")
    last_run.parent.mkdir(parents=True, exist_ok=True)
    last_run.write_text(run.info.run_id, encoding="utf-8")
    logger.info("MLflow run %s recorded; frozen-holdout gate %s", run.info.run_id, "passed" if passed else "failed")


def _run_training(config: dict, mlflow=None, run=None) -> None:
    """Run the baseline backtest, save the last model, and optionally track the run."""
    df, features, validation, test, stream = prepare_backtest(config)
    gap_hours = config["gap_hours"]
    target_weeks = validation + test + stream
    started = perf_counter()
    model_pred, models = backtest(
        df, features, MAIN, target_weeks,
        gap_hours=gap_hours, retrain_every_weeks=config["retrain_every_weeks"],
        train_start=config["train_start"], model_params=config["lightgbm"], keep=True,
    )
    fit_seconds = perf_counter() - started
    logger.info("Rolling backtest: %d fits with seed %d in %.2f s", len(models), config["seed"], fit_seconds)
    forecasts = {
        "official": df.official.values,
        "seasonal naive": seasonal_naive(df, gap_hours=gap_hours),
        "LightGBM": model_pred,
    }
    logger.info(
        "Holdout scores for weeks starting on or after %s and before %s",
        config["test_start"].date(), config["stream_start"].date(),
    )
    for name, predictions in forecasts.items():
        metrics = summary(df, predictions, test, name)
        logger.info(
            "%s: MAPE %.2f%%, daily peak MAPE %.2f%%",
            name, 100 * metrics["MAPE"], 100 * metrics["MAPE at daily peak"],
        )
    latest_week = max(models)
    model_path = config["model_path"]
    save_model(models[latest_week], model_path)
    cutoff = latest_week - pd.Timedelta(hours=gap_hours + 1)
    logger.info("Saved the model trained through %s to %s", cutoff, model_path)
    path = forecast_path(model_path)
    save_forecasts(
        df, model_pred, models, target_weeks,
        levels=features["level_7d"].to_numpy(), gap_hours=gap_hours, path=path,
    )
    logger.info("Published %d weekly forecasts to %s", len(target_weeks), path)
    if mlflow is not None and run is not None:
        _log_run(mlflow, config, run, df, features, test, model_pred, models, fit_seconds)


def run_training(config: dict, train_start: str | None = None) -> None:
    """Train once, recording the run unless tracking is explicitly disabled."""
    if train_start is not None:
        config["train_start"] = pd.Timestamp(train_start)
    tracking_uri = config["mlflow"]["tracking_uri"]
    if tracking_uri.lower() == "none":
        logger.warning("MLflow tracking is disabled for this run")
        _run_training(config)
        return

    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(config["mlflow"]["experiment"])
    run_name = f"train-start-{config['train_start']:%Y-%m-%d}"
    with mlflow.start_run(run_name=run_name) as run:
        try:
            _run_training(config, mlflow, run)
        except Exception as error:
            mlflow.set_tags({"run_status": "failed", "error_type": type(error).__name__})
            raise


def main() -> int:
    """Run training and report success or failure to the calling process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-start", help="override train_start (YYYY-MM-DD)")
    args = parser.parse_args()
    try:
        config = load_config()
        set_seed(config["seed"])
        setup_logging(config["log_level"])
        run_training(config, args.train_start)
    except Exception:
        setup_logging()
        logger.exception("Training failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
