"""Register passing MLflow runs and move model aliases."""

import argparse
from pathlib import Path

from .config import load_config

LAST_RUN = Path("models/last_run_id")


def _client(config: dict):
    try:
        import mlflow
        from mlflow import MlflowClient
    except ImportError as error:
        raise RuntimeError("Install the MLOps dependencies with `python -m pip install -e '.[mlops]'`") from error
    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    return mlflow, MlflowClient()


def _register(config: dict, run_id: str | None) -> None:
    mlflow, client = _client(config)
    run_id = run_id or LAST_RUN.read_text(encoding="utf-8").strip()
    run = client.get_run(run_id)
    tags = run.data.tags
    if tags.get("gate_passed") != "true":
        raise ValueError(f"Run {run_id} did not pass the configured quality gate")
    if tags.get("git_code_dirty") != "false" or tags.get("git_commit") in {None, "unknown"}:
        raise ValueError(f"Run {run_id} came from uncommitted model code or configuration; commit those changes first")
    model_uri = tags.get("model_uri")
    if not model_uri:
        raise ValueError(f"Run {run_id} has no logged model")
    version = mlflow.register_model(model_uri, config["mlflow"]["model_name"])
    print(f"Registered {config['mlflow']['model_name']} version {version.version} from run {run_id}")


def _alias(config: dict, alias: str, version: str) -> None:
    _, client = _client(config)
    client.set_registered_model_alias(config["mlflow"]["model_name"], alias, version)
    print(f"{config['mlflow']['model_name']}@{alias} now points to version {version}")


def _show(config: dict) -> None:
    _, client = _client(config)
    from mlflow.exceptions import MlflowException

    name = config["mlflow"]["model_name"]
    try:
        champion_version = client.get_model_version_by_alias(name, "champion").version
    except MlflowException:
        champion_version = None
    versions = sorted(client.search_model_versions(f"name='{name}'"), key=lambda item: int(item.version))
    if not versions:
        print(f"No registered versions for {name}")
        return
    for version in versions:
        run = client.get_run(version.run_id)
        metric = run.data.metrics.get("holdout_mape", float("nan"))
        train_start = run.data.params.get("train_start", "unknown")
        aliases = "champion" if version.version == champion_version else ", ".join(version.aliases) or "-"
        print(f"version {version.version:>3} holdout_mape {metric:.4%} train_start {train_start:<10} {aliases}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    register = commands.add_parser("register", help="register the latest or selected passing run")
    register.add_argument("--run-id", help="MLflow run ID; defaults to models/last_run_id")
    alias = commands.add_parser("alias", help="point a model alias at a registered version")
    alias.add_argument("name", help="alias name, such as champion")
    alias.add_argument("version", help="registered model version")
    commands.add_parser("show", help="list registered versions and their aliases")
    args = parser.parse_args(argv)
    config = load_config()
    if args.command == "register":
        _register(config, args.run_id)
    elif args.command == "alias":
        _alias(config, args.name, args.version)
    else:
        _show(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
