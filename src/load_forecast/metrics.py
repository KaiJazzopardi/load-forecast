"""Prometheus metrics for serving weekly forecasts."""

from prometheus_client import Counter, Histogram


PREDICTIONS = Counter("predictions", "Weekly forecasts served")
LATENCY = Histogram("prediction_latency_seconds", "Forecast handler duration including database logging")
INPUTS = Histogram(
    "prediction_input",
    "Mean metered load over the seven days ending at the forecast cutoff, in MW",
    buckets=(700, 800, 900, 1000, 1050, 1100, 1150, 1200, 1250, 1300, 1400, 1500, 1700),
)
