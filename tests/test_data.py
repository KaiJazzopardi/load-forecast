import numpy as np
import pandas as pd
import pytest

from load_forecast.data import FILES, load_panama, prepare_load
from load_forecast.evaluation import scoring_mask
from load_forecast.protocol import WEEK_HOURS


def test_scoring_excludes_zero_forecasts_and_collapsed_load():
    index = pd.date_range("2019-01-05", periods=4 * WEEK_HOURS + 4, freq="h")
    raw = pd.DataFrame(
        {"nat_demand": 100.0, "official_raw": 105.0, "holiday": 0}, index=index
    )
    collapse, zero, holiday, ordinary = index[-4:]
    raw.loc[[collapse, holiday], "nat_demand"] = 40.0
    raw.loc[zero, "official_raw"] = 0.0
    raw.loc[holiday, "holiday"] = 1
    original = raw.copy()

    prepared, previous = prepare_load(raw, anomaly_ratio=0.5)

    pd.testing.assert_frame_equal(raw, original)
    assert previous.loc[collapse] == 100.0
    assert prepared.loc[collapse, "anomaly"]
    assert not prepared.loc[holiday, "anomaly"]
    assert np.isnan(prepared.loc[zero, "official"])
    eligible = pd.Series(scoring_mask(prepared), index=index)
    assert eligible.loc[[collapse, zero, holiday, ordinary]].tolist() == [False, False, True, True]


@pytest.mark.parametrize(
    ("file_key", "column"),
    [("load", "T2M_toc"), ("official", "load_forecast")],
)
def test_missing_column_identifies_source(raw_data_dir, tmp_path, file_key, column):
    path = raw_data_dir / FILES[file_key]
    pd.read_csv(path).drop(columns=column).to_csv(path, index=False)
    processed = tmp_path / "processed"

    with pytest.raises(ValueError, match="Missing columns") as error:
        load_panama(raw_data_dir, processed, "unused/local-fixture")

    assert path.name in str(error.value)
    assert column in str(error.value)
    assert not processed.exists()
