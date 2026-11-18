"""Record the weekly forecasts returned by the API."""

import logging
import os

import psycopg
from psycopg.types.json import Jsonb


logger = logging.getLogger(__name__)

INSERT_PREDICTION = """
    INSERT INTO predictions (week, forecast_cutoff, training_cutoff, model_version, hours)
    VALUES (%s, %s, %s, %s, %s)
"""


def save_prediction(forecast: dict) -> None:
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        return

    password = os.environ.get("DB_PASSWORD")
    connection_options = {"password": password} if password else {}
    try:
        with psycopg.connect(database_url, connect_timeout=2, **connection_options) as connection:
            connection.execute(
                INSERT_PREDICTION,
                (
                    forecast["week"],
                    forecast["forecast_cutoff"],
                    forecast["training_cutoff"],
                    forecast["model_version"],
                    Jsonb(forecast["hours"]),
                ),
            )
    except psycopg.Error:
        logger.exception("Could not store the forecast for week %s", forecast["week"])
