import pandas as pd

from load_forecast.calendar_ablation import known_calendar


def test_calendar_projection_uses_only_two_or_more_past_observations():
    index = pd.to_datetime(["2017-11-03", "2018-11-03", "2018-11-04", "2019-10-28", "2019-11-04"])
    days = pd.DataFrame({"holiday": 1, "hid": [14, 14, 15, 2, 15]}, index=index)
    week = pd.Timestamp("2019-11-02")
    cutoff = pd.Timestamp("2019-10-29 23:00")
    calendar = known_calendar(days, week, cutoff)

    assert calendar.loc["2019-10-28", "hid"] == 2  # Observed before the cutoff.
    assert calendar.loc["2019-11-03", "hid"] == 14  # Projected from two preceding years.
    assert calendar.loc["2019-11-04", "hid"] == 0  # Second observation was after the cutoff.
    pd.testing.assert_frame_equal(calendar, known_calendar(days.loc[:cutoff], week, cutoff))
