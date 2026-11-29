"""Run the baseline backtest and save the last fitted model."""

import logging
from time import perf_counter

import pandas as pd

from .backtest import backtest, save_model
from .calendar_kb import build_kb, calendar_days, kb_day_features, validate_calendar
from .config import load_config
from .data import load_panama, prepare_load
from .evaluation import summary
from .features import MAIN, attach_calendar_features, build_features, seasonal_naive
from .forecast_store import forecast_path, save_forecasts
from .logging_setup import setup_logging
from .protocol import apply_protocol, split_weeks
from .seed import set_seed

logger = logging.getLogger(__name__)


def prepare_backtest(config: dict):
    """Prepare the given model's inputs and chronological week splits."""
    data_dir = config["data_dir"]
    gap_hours = config["gap_hours"]
    frame = load_panama(data_dir / "raw" / "panama_load", data_dir / "processed", config["kaggle_handle"])
    frame, _ = prepare_load(frame, anomaly_ratio=config["anomaly_ratio"])
    df = apply_protocol(frame, data_end=config["data_end"], gap_hours=gap_hours)
    validation, test, stream = split_weeks(
        df, valid_start=config["valid_start"], test_start=config["test_start"], stream_start=config["stream_start"]
    )
    logger.info("Weeks: %d validation, %d test, %d stream", len(validation), len(test), len(stream))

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

    features = build_features(df, gap_hours=gap_hours)
    return df, features, validation, test, stream


def run_training(config: dict) -> None:
    """Run the baseline backtest and save its last fitted model."""
    df, features, validation, test, stream = prepare_backtest(config)
    gap_hours = config["gap_hours"]
    target_weeks = validation + test + stream
    started = perf_counter()
    model_pred, models = backtest(
        df, features, MAIN, target_weeks,
        gap_hours=gap_hours, retrain_every_weeks=config["retrain_every_weeks"],
        train_start=config["train_start"], model_params=config["lightgbm"], keep=True,
    )
    logger.info("Rolling backtest: %d fits with seed %d in %.2f s", len(models), config["seed"], perf_counter() - started)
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


def main() -> int:
    """Run training and report success or failure to the calling process."""
    try:
        config = load_config()
        set_seed(config["seed"])
        setup_logging(config["log_level"])
        run_training(config)
    except Exception:
        setup_logging()
        logger.exception("Training failed")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
