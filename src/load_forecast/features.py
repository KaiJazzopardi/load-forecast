"""Build cutoff-safe lag, weather and calendar features."""

import numpy as np
import pandas as pd

from .data import WEATHER
from .protocol import WEEK_HOURS


TIME = ["hour", "dow", "how", "doy", "horizon"]
RECENT = ["lag_week_avail", "lag_336", "lag_504", "lag_672", "level_7d", "level_28d", "trend", "prof_hod_7d"]
FLAGS = ["holiday", "Holiday_ID", "school"]
KBCTX = ["bridge", "period", "days_to_hol", "days_since_hol"]
MAIN = TIME + RECENT + WEATHER + FLAGS + KBCTX


def attach_calendar_features(df: pd.DataFrame, day_features: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with the daily calendar features aligned to each hour."""
    out = df.copy()
    aligned = day_features.reindex(out.index.normalize())
    for column in KBCTX + ["special"]:
        out[column] = aligned[column].values
    return out


def at(values, positions):
    values = np.asarray(values, dtype=float)
    out = np.full(len(positions), np.nan)
    valid = (positions >= 0) & (positions < len(values))
    out[valid] = values[positions[valid]]
    return out


def build_features(df: pd.DataFrame, *, gap_hours: int, weather="proxy", clean_lags=True) -> pd.DataFrame:
    """One row per target hour, every input as of its week's cutoff. weather: 'proxy' (last 7 days before the
    cutoff, same hour of day), 'actual' (the hour's own weather: Trap 1) or None. clean_lags: holiday hygiene (Trap 4)."""
    y = df.nat_demand
    pos = np.arange(len(df))
    cut = df.week - pd.Timedelta(hours=gap_hours + 1)
    h = ((df.index - cut) / pd.Timedelta(hours=1)).astype(int).values
    cp = pos - h                                                       # row position of the cutoff hour
    yv, special = y.values.astype(float), df.special.values
    X = pd.DataFrame(index=df.index)
    X["hour"], X["dow"] = df.index.hour, df.index.day_of_week
    X["how"], X["doy"], X["horizon"] = X.dow * 24 + X.hour, df.index.day_of_year, h

    def lag(k):
        k = np.broadcast_to(k, len(df)).copy()
        if clean_lags:   # a holiday or bridge in the lag week is not information about an ordinary target day: go back a week
            for _ in range(2):
                k = np.where((at(special, pos - k) == 1) & (special == 0), k + WEEK_HOURS, k)
        assert (pos - k <= cp).all(), "a lag reaches past the cutoff"
        return at(yv, pos - k)
    X["lag_week_avail"] = lag(np.where(h <= WEEK_HOURS, WEEK_HOURS, 2 * WEEK_HOURS))   # the newest same hour the rule allows
    X["lag_336"], X["lag_504"], X["lag_672"] = lag(336), lag(504), lag(672)
    X["level_7d"] = at(y.rolling(168, min_periods=150).mean(), cp)
    X["level_28d"] = at(y.rolling(672, min_periods=600).mean(), cp)
    X["trend"] = X.level_7d / X.level_28d
    cut_hour = (df.index - pd.to_timedelta(h, unit="h")).hour.values
    pday = cp - (cut_hour - df.index.hour.values) % 24                # the same hour of day, on the cutoff's day
    assert (pday <= cp).all()
    def hod_mean(v):
        stack = np.vstack([at(v, pday - 24 * d) for d in range(7)])
        n = (~np.isnan(stack)).sum(axis=0)
        return np.where(n > 0, np.nansum(stack, axis=0) / np.maximum(n, 1), np.nan)
    X["prof_hod_7d"] = hod_mean(yv)
    if weather == "proxy":
        for c in WEATHER:
            X[c] = hod_mean(df[c].values)
    elif weather == "actual":
        for c in WEATHER:
            X[c] = df[c].values
    for c in FLAGS + KBCTX:
        X[c] = df[c].values
    return X


def seasonal_naive(df: pd.DataFrame, *, gap_hours: int, clean_lags=True) -> np.ndarray:
    pos = np.arange(len(df))
    cutoff = df.week - pd.Timedelta(hours=gap_hours + 1)
    h = ((df.index - cutoff) / pd.Timedelta(hours=1)).values
    k = np.where(h <= WEEK_HOURS, WEEK_HOURS, 2 * WEEK_HOURS)
    if clean_lags:
        for _ in range(2):
            k = np.where((at(df.special.values, pos - k) == 1) & (df.special.values == 0), k + WEEK_HOURS, k)
    return at(df.nat_demand.values, pos - k)
