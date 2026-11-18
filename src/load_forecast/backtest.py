"""Fit the existing LightGBM forecaster on rolling training windows."""

import logging
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd


logger = logging.getLogger(__name__)

def backtest(
    df: pd.DataFrame, Xf: pd.DataFrame, cols, target_weeks, *,
    gap_hours: int, retrain_every_weeks: int, train_start: pd.Timestamp,
    model_params: dict, keep=False,
) -> tuple[np.ndarray, dict]:
    """Refit at each block's cutoff and return predictions and any retained models."""
    y = df.nat_demand
    models = {}
    pred = np.full(len(df), np.nan)
    tw = list(target_weeks)
    for i in range(0, len(tw), retrain_every_weeks):
        cut = tw[i] - pd.Timedelta(hours=gap_hours + 1)
        tr = (df.index >= train_start) & (df.index <= cut) & y.notna().values & ~df.anomaly.values
        m = lgb.LGBMRegressor(**model_params).fit(Xf.loc[tr, cols], y[tr] / Xf.loc[tr, "level_7d"])   # target: load ÷ last week's level
        if keep:
            models[tw[i]] = m
        sel = df.week.isin(tw[i:i + retrain_every_weeks]).values
        pred[sel] = m.predict(Xf.loc[sel, cols]) * Xf.loc[sel, "level_7d"].values
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "Cutoff %s: fitted on %d hourly rows and backtested %d target hours",
                cut, tr.sum(), sel.sum(),
            )
    return pred, models


def save_model(model: lgb.LGBMRegressor, path: Path) -> None:
    """Write a fitted forecaster to a joblib file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".joblib", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        joblib.dump(model, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
