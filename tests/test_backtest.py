import numpy as np
import pandas as pd

from load_forecast.backtest import backtest
from load_forecast.features import KBCTX, MAIN, attach_calendar_features, build_features
from load_forecast.protocol import WEEK_HOURS


def test_backtest_predicts_finite_values_and_repeats_with_same_seed(hourly_protocol):
    days = pd.DataFrame(0, index=hourly_protocol.index.normalize().unique(), columns=KBCTX + ["special"])
    frame = attach_calendar_features(hourly_protocol, days)
    frame["anomaly"] = False
    features = build_features(frame, gap_hours=72)
    week = pd.Timestamp("2019-02-16")
    settings = {
        "gap_hours": 72,
        "retrain_every_weeks": 1,
        "train_start": pd.Timestamp("2019-01-19"),
        "model_params": {"random_state": 3217, "n_estimators": 10, "n_jobs": 1, "verbose": -1},
        "keep": True,
    }

    first, models = backtest(frame, features, MAIN, [week], **settings)
    second, _ = backtest(frame, features, MAIN, [week], **settings)

    evaluated = frame.week.eq(week).to_numpy()
    assert list(models) == [week]
    assert evaluated.sum() == WEEK_HOURS
    assert np.isfinite(first[evaluated]).all()
    assert (first[evaluated] > 0).all()
    assert np.isnan(first[~evaluated]).all()
    np.testing.assert_array_equal(first, second)