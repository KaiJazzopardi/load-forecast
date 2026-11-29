FROM python:3.14.5-slim-trixie

WORKDIR /app

# LightGBM needs the OpenMP runtime on Linux.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml ./
COPY src/ ./src/
COPY config/ ./config/
RUN python -m pip install --no-cache-dir --no-deps . \
    && python -m pip check

COPY ["data/raw/panama_load/continuous dataset.csv", "data/raw/panama_load/weekly pre-dispatch forecast.csv", "./data/raw/panama_load/"]
RUN MLFLOW_TRACKING_URI=none load-forecast-train

EXPOSE 8888
CMD ["uvicorn", "load_forecast.api:app", "--host", "0.0.0.0", "--port", "8888"]
