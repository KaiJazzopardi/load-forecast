# Panama weekly load forecast

This project backtests a weekly LightGBM electricity-demand forecast against Panama's official pre-dispatch forecast. Each forecast covers 168 hours from Saturday 00:00 to Friday 23:00. The latest observations available to the model are from Tuesday at 23:00.

## Reflective diary work

Diary-specific files are grouped under [`entries/`](entries/):

- [`entries/entry-01/`](entries/entry-01/) contains Entry 1's written deliverables, slides, video, audio, evidence and Grafana capture.
- [`entries/entry-02/`](entries/entry-02/) contains Entry 2's written draft and exports, task evidence, gate ADR, monitoring results, model card and peer-review records.
- [Entry 3 evidence](entries/entry-03/evidence/) covers the calendar knowledge layer, competency questions, CI validation, release and rollback, and the frozen-holdout comparison.
- Shared application code, configuration, tests and CI remain at the project root.

The `deliverables/` subfolder inside each entry is local-only and excluded from Git. The evidence subfolder is tracked with the project.

## Set up the project

The pinned environment was verified with Python 3.14.5 on Apple Silicon macOS. LightGBM also needs the OpenMP runtime. On macOS with Homebrew, install `libomp` using `brew install libomp`.

Run from the project folder containing `pyproject.toml`.

```sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -c requirements.txt -e '.[dev,notebook]'
```

Shared settings live in `config/config.yaml`. If you need local overrides, copy `env.example` to `.env` and edit it. Shell variables take precedence.

## Prepare the data

Place `continuous dataset.csv` and `weekly pre-dispatch forecast.csv` under `data/raw/panama_load/`. Add `test_dataframes.xlsx` to run the notebook's workbook checks. The loader can also fetch missing files via KaggleHub. The raw CSVs used for the baseline have SHA-256 prefixes `ef52f68fc898` (load) and `002a40a01b7d` (official forecast).

Data source: Eduardo Aguilar Madrid, *Short-term electricity load forecasting (Panama case study)*, Mendeley Data, 2021, version 1, DOI `10.17632/byx7sztj59.1`, distributed under CC BY 4.0 and mirrored on Kaggle as `saurabhshahane/electricity-load-forecasting`.

## Test and train

```sh
pytest
load-forecast-train
```

In an activated environment, `command -v pytest` should point to `.venv/bin/pytest`. The tests use local synthetic data. Training builds the hourly cache and saves the latest fitted model to `models/model.joblib` by default. On the 52-week 2019 holdout, the reference LightGBM result is **4.21% MAPE** and **4.07% daily-peak MAPE**.

## Serve a weekly forecast

From the project folder, activate the virtual environment in the terminal where you plan to run Uvicorn. In zsh, `rehash` refreshes the shell's command lookup.

```sh
source .venv/bin/activate
rehash
command -v uvicorn
```

The path should end in `load-forecast/.venv/bin/uvicorn`. Run `load-forecast-train` if you still need to generate the forecast snapshot, then start the API.

```sh
uvicorn load_forecast.api:app --host 127.0.0.1 --port 8888
```

In a second terminal, try the health check and request a Saturday from the historical backtest.

```sh
curl -fsS http://127.0.0.1:8888/health
curl -fsS 'http://127.0.0.1:8888/forecast?week=2019-02-09'
```

The response includes 168 hourly MW values in Panama local time, the forecast cutoff, the training cutoff, and a fingerprint of the fitted model. The default snapshot covers Saturdays from 7 January 2017 through 20 June 2020. An invalid date or a weekday returns HTTP 422. A Saturday outside the snapshot returns HTTP 404. Interactive API documentation is available at `http://127.0.0.1:8888/docs`.

The training command writes `models/model.joblib.forecasts.json` by default. If you set `MODEL_PATH`, use the same value for training and serving so the API finds the corresponding snapshot. Restart Uvicorn to load an updated snapshot.

## Build and run with Docker

Run these commands from the project folder on a machine with a running Docker engine. For the course Linux VM, copy the project and the two raw CSVs there, then run the commands inside the VM. Stop the Stage 8 server first if it is using port 8888 on the same machine.

```sh
docker run --rm hello-world
docker build --progress=plain -t load-forecast:0.1 .
docker run -d --name load-forecast-api -p 127.0.0.1:8888:8888 load-forecast:0.1
docker logs load-forecast-api
docker image inspect --format '{{.Os}}/{{.Architecture}} {{.Size}} bytes' load-forecast:0.1
```

The image installs the pinned requirements, runs the backtest against the two raw CSVs, and includes the resulting model and weekly forecast snapshot. The build log reports the holdout scores. Once the server reports that startup is complete, compare the API response with the snapshot produced inside the image.

```sh
curl -fsS http://127.0.0.1:8888/health
curl -fsS 'http://127.0.0.1:8888/forecast?week=2019-02-09' |
    docker exec -i load-forecast-api python -c '
import json
import sys

with open("/app/models/model.joblib.forecasts.json", encoding="utf-8") as file:
    stored = json.load(file)["2019-02-09"]
served = json.load(sys.stdin)
assert len(served["hours"]) == 168
assert served == stored
print("All 168 hourly forecasts and metadata match the snapshot.")
'
```

For a runtime override, add `-e LOG_LEVEL=WARNING` to the `docker run` command. To serve a snapshot generated on the host, run `load-forecast-train` on the Docker host and add `--mount "type=bind,source=$(pwd)/models,target=/app/models,readonly"` when creating the container. Restart the container to load a newly published snapshot.

## Track and register training runs

Install the optional MLflow client tools in the project environment:

```sh
python -m pip install -e '.[dev,mlops]'
```

The MLflow tracking server runs as a Compose service on host port 5001 (container port 5000). The first-time database initialization creates an `mlflow` database. If the existing Postgres volume was created before this service was added, create that database once before starting MLflow:

```sh
docker compose up -d db
docker compose exec db createdb -U load_forecast mlflow
docker compose up -d --build mlflow
```

Open `http://localhost:5001` to view the experiment. `MLFLOW_TRACKING_URI` can override the default `http://localhost:5001` in `config/config.yaml`.

Each training command records its parameters, weekly holdout metrics, Git commit, source data SHA-256 fingerprints, frozen holdout fingerprint, and fitted model. It also saves the run ID in the ignored `models/last_run_id` file. For example, these three pre-holdout training windows create three separately tracked runs while keeping the seed and model settings fixed:

```sh
python -m load_forecast.train --train-start 2015-02-07
python -m load_forecast.train --train-start 2016-02-07
python -m load_forecast.train --train-start 2017-02-07
```

Register only a run that passed the frozen-holdout gate and came from committed tracked files. Copy its run ID from MLflow and run:

```sh
python -m load_forecast.registry register --run-id RUN_ID
python -m load_forecast.registry show
python -m load_forecast.registry alias champion VERSION
```

Move `champion` to an earlier passing version to demonstrate rollback, then inspect the registry again with `python -m load_forecast.registry show`. A Docker image build sets `MLFLOW_TRACKING_URI=none` for its build-time snapshot generation because no tracking server is available during the image build; normal training commands use MLflow by default.

Use these commands to stop the service, check its exit code, and remove the stopped container.

```sh
docker stop load-forecast-api
docker inspect --format '{{.State.ExitCode}}' load-forecast-api
docker rm load-forecast-api
```

## Store served forecasts with Docker Compose

Start Docker Desktop. For a fresh setup, copy `env.example` to `.env` and replace the `DB_PASSWORD` placeholder. If you already have a local `.env`, add the password there. If port 8888 is busy, set `API_PORT=8889` in `.env` and use that port in the curl commands.

```sh
docker compose up -d --build --wait
docker compose ps
curl -fsS http://127.0.0.1:8888/health
curl -fsS 'http://127.0.0.1:8888/forecast?week=2019-02-09' -o /tmp/load-forecast-week.json
docker compose exec db psql -U load_forecast -d load_forecast -c '
SELECT id, created_at, week, left(model_version, 12) AS model,
       jsonb_array_length(hours) AS hourly_values
FROM predictions ORDER BY id;'
```

Each successful forecast request writes one row with the requested week, both cutoffs, the fitted model fingerprint and all 168 hourly values. Repeated requests create separate rows. If PostgreSQL is unavailable, the API logs the storage error and still returns the forecast. Bare Uvicorn can still serve locally with no database when `DATABASE_URL` is unset.

```sh
docker compose down
docker compose up -d --wait
docker compose exec db psql -U load_forecast -d load_forecast -c 'SELECT count(*) FROM predictions;'
```

The named volume retains the rows across this restart. Run `docker compose down` to stop the stack when finished.

## Monitor the forecast service

Start the four Compose services. This example maps the API to port 8889. Use the same port in the replay commands.

```sh
API_PORT=8889 docker compose up -d --build --wait
docker compose ps
curl -fsS http://127.0.0.1:8889/metrics
```

Open the [Model Service dashboard](http://127.0.0.1:3000/d/adzvx28) and replay two groups of historical weeks at the same request rate.

```sh
python3 monitoring/traffic.py before --url http://127.0.0.1:8889
python3 monitoring/traffic.py after --url http://127.0.0.1:8889
```

The dashboard shows weekly requests per second, handler latency, and the distribution of the model's seven-day mean load feature at the forecast cutoff. The replay also prints client p95, which includes HTTP and response decoding. Both groups use stored historical forecasts. Use metered outcomes to check forecast accuracy.

[Prometheus target health](http://127.0.0.1:9090/targets) shows whether each scrape is succeeding. For local Uvicorn, rerun `load-forecast-train` to publish the seven-day load feature in the local snapshot.
