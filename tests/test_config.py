from pathlib import Path

import pandas as pd

from load_forecast.config import load_config


def test_paths_and_seed_follow_config_precedence(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for variable in ("CONFIG_PATH", "DATASETS_TASKS_DATA", "MODEL_PATH", "LOG_LEVEL"):
        monkeypatch.delenv(variable, raising=False)
    config = tmp_path / "shared.yaml"
    config.write_text(
        """data_dir: shared-data
model_path: models/model.joblib
log_level: INFO
train_start: "2015-02-07"
valid_start: "2017-01-01"
test_start: "2019-01-01"
stream_start: "2020-01-01"
data_end: "2020-06-26 23:00"
seed: 42
lightgbm: {n_jobs: 1}
""",
        encoding="utf-8",
    )
    assert load_config(config)["model_path"] == Path("models/model.joblib")
    assert load_config(config)["log_level"] == "INFO"
    (tmp_path / ".env").write_text(
        "CONFIG_PATH=shared.yaml\nDATASETS_TASKS_DATA=local-data\nMODEL_PATH=local.joblib\nLOG_LEVEL=DEBUG\n",
        encoding="utf-8",
    )
    assert load_config()["model_path"] == Path("local.joblib")
    assert load_config()["log_level"] == "DEBUG"
    monkeypatch.setenv("MODEL_PATH", "shell.joblib")
    monkeypatch.setenv("LOG_LEVEL", "WARNING")

    settings = load_config()

    assert settings["data_dir"] == Path("local-data")
    assert settings["model_path"] == Path("shell.joblib")
    assert settings["log_level"] == "WARNING"
    assert settings["test_start"] == pd.Timestamp("2019-01-01")
    assert settings["lightgbm"] == {"n_jobs": 1, "random_state": 42}
