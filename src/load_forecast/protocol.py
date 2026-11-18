"""Weekly forecast windows and the operator's information cutoff."""

import pandas as pd


WEEK_HOURS = 168


def apply_protocol(frame: pd.DataFrame, *, data_end: pd.Timestamp, gap_hours: int) -> pd.DataFrame:
    """Return the forecast period with Saturday week starts and per-hour cutoffs."""
    df = frame.loc[:data_end].copy()
    t = df.index
    df["week"] = (t - pd.to_timedelta((t.day_of_week - 5) % 7, unit="D")).normalize()
    df["cutoff"] = df.week - pd.Timedelta(hours=gap_hours + 1)
    df["horizon"] = ((t - df.cutoff) / pd.Timedelta(hours=1)).astype(int)
    return df


def split_weeks(
    df: pd.DataFrame, *, valid_start: pd.Timestamp, test_start: pd.Timestamp, stream_start: pd.Timestamp
):
    """Return the validation, holdout and monitoring weeks in chronological order."""
    weeks = sorted(df.week.unique())
    validation = [w for w in weeks if valid_start <= w < test_start]
    test = [w for w in weeks if test_start <= w < stream_start]
    stream = [w for w in weeks if w >= stream_start]
    assert df.groupby("week").size().loc[validation + test + stream].eq(WEEK_HOURS).all(), (
        "every evaluated week has 168 hours"
    )
    return validation, test, stream
