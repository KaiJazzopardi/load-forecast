"""Load the Panama data and prepare the hourly inputs."""

import hashlib
import logging
import shutil
import zipfile
from pathlib import Path

import pandas as pd

from .protocol import WEEK_HOURS


logger = logging.getLogger(__name__)

FILES = {"load": "continuous dataset.csv", "official": "weekly pre-dispatch forecast.csv", "test_frames": "test_dataframes.xlsx"}
WEATHER = [f"{v}_{city}" for city in ["toc", "san", "dav"] for v in ["T2M", "QV2M", "TQL", "W2M"]]


def get_raw(filename: str, raw_dir: Path, kaggle_handle: str) -> Path:
    """Return a real data file, extracting ZIP-wrapped CSV downloads if needed."""
    local = raw_dir / filename
    is_csv = filename.lower().endswith(".csv")
    if local.exists() and not (is_csv and zipfile.is_zipfile(local)):
        return local

    if local.exists():
        downloaded = local
    else:
        import kagglehub
        downloaded = Path(kagglehub.dataset_download(kaggle_handle, path=filename))

    # KaggleHub can sometimes cache ZIP bytes under a .csv filename.
    # Only do this for CSVs: .xlsx files are ZIP containers by design.
    if is_csv and zipfile.is_zipfile(downloaded):
        raw_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(downloaded) as archive:
            matches = [name for name in archive.namelist()
                       if Path(name).name == filename and not name.endswith("/")]
            if len(matches) != 1:
                raise ValueError(f"Expected {filename!r} in {downloaded}, found {archive.namelist()}")
            temporary = local.with_name(local.name + ".tmp")
            with archive.open(matches[0]) as source, temporary.open("wb") as destination:
                shutil.copyfileobj(source, destination)
        temporary.replace(local)
        return local

    return downloaded


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_panama(raw_dir: Path, processed_dir: Path, kaggle_handle: str) -> pd.DataFrame:
    """Load and official forecast on one complete hourly index (the files start and end on different hours)."""
    cache = processed_dir / "23_panama_hourly.parquet"
    if cache.exists():
        frame = pd.read_parquet(cache)
        logger.info("Loaded %d hourly rows from cache %s", len(frame), cache)
        return frame
    load_path = get_raw(FILES["load"], raw_dir, kaggle_handle)
    load = pd.read_csv(load_path)
    expected = ["nat_demand", *WEATHER, "Holiday_ID", "holiday", "school"]
    missing = sorted({"datetime", *expected} - set(load.columns))
    if missing:
        raise ValueError(f"Missing columns in {load_path}: {missing}")
    load["datetime"] = pd.to_datetime(load["datetime"])
    load = load.set_index("datetime")
    if list(load.columns) != expected:
        raise ValueError(f"Unexpected load schema in {load_path}: expected data columns in order {expected}")

    official_path = get_raw(FILES["official"], raw_dir, kaggle_handle)
    off = pd.read_csv(official_path, encoding="utf-8-sig")
    missing = sorted({"datetime", "load_forecast"} - set(off.columns))
    if missing:
        raise ValueError(f"Missing columns in {official_path}: {missing}")
    off["datetime"] = pd.to_datetime(off.datetime, format="%m/%d/%Y %H:%M")
    off = off.set_index("datetime").load_forecast
    if not load.index.is_unique:
        raise ValueError(f"Duplicate hours in {load_path}")
    if not off.index.is_unique:
        raise ValueError(f"Duplicate hours in {official_path}")
    idx = pd.date_range(load.index.min().normalize(), off.index.max(), freq="h", name="datetime")
    frame = load.reindex(idx).astype("float32")
    frame["official_raw"] = off.reindex(idx).astype("float32")
    processed_dir.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    logger.info("Loaded %d hourly rows from raw inputs and cached them at %s", len(frame), cache)
    return frame


def prepare_load(frame: pd.DataFrame, *, anomaly_ratio: float):
    """Flag collapsed load and mask zero-coded operator forecasts on a copy."""
    prepared = frame.copy()
    previous = pd.concat(
        [prepared.nat_demand.shift(k * WEEK_HOURS) for k in range(1, 5)], axis=1
    ).median(axis=1)
    prepared["anomaly"] = (prepared.nat_demand < anomaly_ratio * previous) & (prepared.holiday == 0)
    prepared["official"] = prepared.official_raw.where(prepared.official_raw > 0)
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug(
            "Flagged %d collapsed-load hours and masked %d nonpositive official forecasts",
            prepared.anomaly.sum(),
            prepared.official_raw.le(0).sum(),
        )
    return prepared, previous
