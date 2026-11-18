"""Serve stored weekly electricity load forecasts over HTTP."""

import json
import logging
from contextlib import asynccontextmanager
from datetime import date

from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel

from .config import load_config
from .db import save_prediction
from .forecast_store import forecast_path
from .logging_setup import setup_logging
from .metrics import INPUTS, LATENCY, PREDICTIONS


logger = logging.getLogger(__name__)


class HourForecast(BaseModel):
    timestamp: str
    load_mw: float


class WeekForecast(BaseModel):
    week: date
    forecast_cutoff: str
    training_cutoff: str
    model_version: str
    hours: list[HourForecast]


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = load_config()
    setup_logging(config["log_level"])
    path = forecast_path(config["model_path"])
    try:
        with path.open(encoding="utf-8") as file:
            app.state.forecasts = json.load(file)
    except FileNotFoundError as error:
        raise RuntimeError(f"Missing forecast snapshot at {path}. Run load-forecast-train first.") from error
    logger.info("Loaded %d stored forecast weeks from %s", len(app.state.forecasts), path)
    yield


app = FastAPI(title="Panama weekly load forecast", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/forecast", response_model=WeekForecast)
def forecast(week: date, request: Request):
    if week.weekday() != 5:
        raise HTTPException(status_code=422, detail="week must be a Saturday (YYYY-MM-DD)")
    result = request.app.state.forecasts.get(week.isoformat())
    if result is None:
        raise HTTPException(status_code=404, detail=f"No stored forecast for {week.isoformat()}")
    with LATENCY.time():
        save_prediction(result)
        logger.info("Served week %s using model %s", week, result["model_version"])
        PREDICTIONS.inc()
        if "level_7d_mw" in result:
            INPUTS.observe(result["level_7d_mw"])
    return result


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
