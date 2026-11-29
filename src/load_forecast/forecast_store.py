"""Publish weekly forecasts from the rolling backtest as a single JSON snapshot."""

import json
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from .protocol import WEEK_HOURS


def forecast_path(model_path: Path) -> Path:
    return model_path.with_name(f"{model_path.name}.forecasts.json")


def save_forecasts(df, predictions, models, target_weeks, *, levels, gap_hours: int, path: Path) -> None:
    """Store each week's predictions with the cutoff and the fitted model that produced them."""
    weeks = {}
    fits = iter(sorted(models.items()))
    fitted_week, model = next(fits)
    next_fit = next(fits, None)
    gap = pd.Timedelta(hours=gap_hours + 1)
    version = sha256(model.booster_.model_to_string().encode("utf-8")).hexdigest()

    for week in target_weeks:
        if next_fit is not None and week >= next_fit[0]:
            fitted_week, model = next_fit
            next_fit = next(fits, None)
            version = sha256(model.booster_.model_to_string().encode("utf-8")).hexdigest()
        rows = df.week.eq(week).to_numpy()
        values = predictions[rows]
        if len(values) != WEEK_HOURS or not np.isfinite(values).all():
            raise ValueError(f"Expected {WEEK_HOURS} finite forecasts for {week.date()}")
        key = week.date().isoformat()
        weeks[key] = {
            "week": key,
            "forecast_cutoff": (week - gap).isoformat(),
            "training_cutoff": (fitted_week - gap).isoformat(),
            "model_version": version,
            "level_7d_mw": float(levels[rows][0]),
            "hours": [
                {"timestamp": timestamp.isoformat(), "load_mw": float(value)}
                for timestamp, value in zip(df.index[rows], values, strict=True)
            ],
        }

    temporary_path = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(weeks, temporary, allow_nan=False, separators=(",", ":"))
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
