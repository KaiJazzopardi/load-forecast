import numpy as np
import pandas as pd

from load_forecast.data import WEATHER
from load_forecast.features import (
    FLAGS,
    KBCTX,
    attach_calendar_features,
    build_features,
)
from load_forecast.protocol import WEEK_HOURS, apply_protocol


def test_week_crosses_to_two_week_lag_after_tuesday():
    week = pd.Timestamp("2019-02-09")
    index = pd.date_range(end=week + pd.Timedelta(hours=WEEK_HOURS - 1), periods=6 * WEEK_HOURS, freq="h")
    raw = pd.DataFrame(0.0, index=index, columns=FLAGS + WEATHER)
    raw["nat_demand"] = np.arange(len(raw), dtype=float)
    df = apply_protocol(raw, data_end=index[-1], gap_hours=72)
    days = pd.DataFrame(0, index=index.normalize().unique(), columns=KBCTX + ["special"])
    df = attach_calendar_features(df, days)

    features = build_features(df, gap_hours=72, weather=None)
    tuesday = week + pd.Timedelta(hours=95)
    wednesday = tuesday + pd.Timedelta(hours=1)

    assert df.loc[week, "cutoff"] == tuesday - pd.Timedelta(weeks=1)
    assert df.loc[week, "horizon"] == 73
    assert df.loc[index[-1], "horizon"] == 240
    assert features.loc[tuesday, "lag_week_avail"] == raw.loc[tuesday - pd.Timedelta(weeks=1), "nat_demand"]
    assert features.loc[wednesday, "lag_week_avail"] == raw.loc[wednesday - pd.Timedelta(weeks=2), "nat_demand"]
