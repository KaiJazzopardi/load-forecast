import numpy as np
import pandas as pd
import pytest

from load_forecast.data import FILES, WEATHER
from load_forecast.protocol import WEEK_HOURS, apply_protocol


@pytest.fixture
def hourly_load():
    """Eight complete Saturday–Friday weeks with hourly variation."""
    index = pd.date_range("2019-01-05", periods=8 * WEEK_HOURS, freq="h")
    rng = np.random.default_rng(3217)
    load = pd.DataFrame({"nat_demand": 1000 + 150 * np.sin(index.hour * np.pi / 12)}, index=index)
    for column in WEATHER:
        load[column] = rng.uniform(20, 25, len(index))
    load["Holiday_ID"] = 0
    load["holiday"] = 0
    load["school"] = 1
    load.loc["2019-01-09", ["Holiday_ID", "holiday"]] = [2, 1]
    load.index.name = "datetime"
    return load


@pytest.fixture
def raw_data_dir(tmp_path, hourly_load):
    raw_dir = tmp_path / "data" / "raw" / "panama_load"
    raw_dir.mkdir(parents=True)
    hourly_load.to_csv(raw_dir / FILES["load"])
    pd.DataFrame({
        "datetime": hourly_load.index.strftime("%m/%d/%Y %H:%M"),
        "load_forecast": hourly_load.nat_demand.to_numpy() * 1.02,
    }).to_csv(raw_dir / FILES["official"], index=False, encoding="utf-8-sig")
    return raw_dir


@pytest.fixture
def hourly_protocol(hourly_load):
    return apply_protocol(hourly_load, data_end=hourly_load.index[-1], gap_hours=72)
