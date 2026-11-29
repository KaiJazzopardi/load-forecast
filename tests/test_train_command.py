import json
import os
import subprocess
import sys

import joblib
import yaml
from fastapi.testclient import TestClient

from load_forecast.api import app


def test_training_command_publishes_forecasts_served_by_api(tmp_path, raw_data_dir, monkeypatch):
    config_path = tmp_path / "test.yaml"
    data_dir = raw_data_dir.parents[1]
    config_path.write_text(yaml.safe_dump({
        "data_dir": str(data_dir),
        "model_path": "models/model.joblib",
        "kaggle_handle": "unused/local-fixture",
        "gap_hours": 72,
        "train_start": "2019-01-19",
        "valid_start": "2019-02-02",
        "test_start": "2019-02-09",
        "stream_start": "2019-02-23",
        "data_end": "2019-03-01 23:00",
        "retrain_every_weeks": 2,
        "anomaly_ratio": 0.5,
        "seed": 3217,
        "lightgbm": {"n_estimators": 10, "n_jobs": 1, "verbose": -1},
    }), encoding="utf-8")
    env = {
        **os.environ,
        "CONFIG_PATH": str(config_path),
        "DATASETS_TASKS_DATA": str(data_dir),
        "MODEL_PATH": "models/model.joblib",
        "LOG_LEVEL": "INFO",
        "MLFLOW_TRACKING_URI": "none",
    }

    result = subprocess.run(
        [sys.executable, "-m", "load_forecast.train"], check=False, cwd=tmp_path,
        env=env, capture_output=True, text=True, timeout=30,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 validation, 2 test, 1 stream" in result.stdout
    assert (data_dir / "processed" / "23_panama_hourly.parquet").is_file()
    model = joblib.load(tmp_path / "models" / "model.joblib")
    assert model.booster_.num_trees() > 0

    snapshot = json.loads((tmp_path / "models" / "model.joblib.forecasts.json").read_text())
    assert len(snapshot) == 4
    week = "2019-02-09"
    with monkeypatch.context() as local:
        local.chdir(tmp_path)
        for key in ("CONFIG_PATH", "DATASETS_TASKS_DATA", "MODEL_PATH", "LOG_LEVEL"):
            local.setenv(key, env[key])
        with TestClient(app) as client:
            assert client.get("/health").json() == {"status": "ok"}
            response = client.get("/forecast", params={"week": week})
            assert response.status_code == 200
            stored = snapshot[week]
            assert response.json() == {key: value for key, value in stored.items() if key != "level_7d_mw"}
            metrics = client.get("/metrics").text
            assert "predictions_total 1.0" in metrics
            assert "prediction_latency_seconds_count 1.0" in metrics
            assert "prediction_input_count 1.0" in metrics
            result = response.json()
            assert result["forecast_cutoff"] == "2019-02-05T23:00:00"
            assert len(result["hours"]) == 168
            assert result["hours"][0]["timestamp"] == "2019-02-09T00:00:00"
            assert result["hours"][-1]["timestamp"] == "2019-02-15T23:00:00"
            assert client.get("/forecast", params={"week": "2019-02-10"}).status_code == 422
            assert client.get("/forecast", params={"week": "invalid"}).status_code == 422
            assert client.get("/forecast", params={"week": "2020-02-29"}).status_code == 404
