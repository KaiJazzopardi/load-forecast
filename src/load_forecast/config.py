"""Load shared settings with local path overrides."""

import os
from pathlib import Path

import pandas as pd
import yaml
from dotenv import dotenv_values


def load_config(path: Path | None = None) -> dict:
    """Resolve run settings in order: shell, local .env, shared YAML."""
    overrides = {**dotenv_values(".env"), **os.environ}
    config_path = Path(path or overrides.get("CONFIG_PATH") or "config/config.yaml")
    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {config_path}")

    config["data_dir"] = Path(overrides.get("DATASETS_TASKS_DATA") or config["data_dir"])
    config["model_path"] = Path(overrides.get("MODEL_PATH") or config["model_path"])
    config["log_level"] = overrides.get("LOG_LEVEL") or config.get("log_level", "INFO")
    for field in ("train_start", "valid_start", "test_start", "stream_start", "data_end"):
        config[field] = pd.Timestamp(config[field])
    config["lightgbm"]["random_state"] = config["seed"]
    return config
