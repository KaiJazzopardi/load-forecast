"""Compare splits and enforce the frozen holdout quality gate."""

import argparse
import hashlib
import subprocess

import numpy as np
import pandas as pd

from .backtest import backtest, fit_forecaster, predict_load
from .config import load_config
from .data import WEATHER
from .evaluation import scoring_mask, summary, weekly
from .features import FLAGS, MAIN, seasonal_naive
from .train import prepare_backtest


def holdout_fingerprint(df, weeks) -> str:
    """Hash the hourly holdout inputs, outcomes and scoring eligibility."""
    columns = ["week", "cutoff", "nat_demand", "official_raw", *WEATHER, *FLAGS]
    rows = df.loc[df.week.isin(weeks), columns].sort_index()
    rows["scored"] = scoring_mask(df.loc[rows.index]).astype(int)
    csv = rows.to_csv(
        index_label="datetime", date_format="%Y-%m-%dT%H:%M:%S",
        float_format="%.9g", na_rep="NA", lineterminator="\n",
    )
    return hashlib.sha256(csv.encode("utf-8")).hexdigest()


def verify_holdout(config, df, weeks) -> str:
    """Reject changes to the configured holdout start or data."""
    frozen = config["holdout"]
    if not weeks or weeks[0] != pd.Timestamp(frozen["start"]):
        raise ValueError(f"Holdout must start on {frozen['start']}")
    fingerprint = holdout_fingerprint(df, weeks)
    if fingerprint != frozen["sha256"]:
        raise ValueError(f"Holdout fingerprint mismatch: found {fingerprint}")
    return fingerprint


def compare_splits(config, df, features, validation_weeks, holdout_weeks):
    """Evaluate the same model specification with two different split protocols."""
    candidate_weeks = validation_weeks + holdout_weeks
    rng = np.random.default_rng(config["seed"])
    random_weeks = [candidate_weeks[i] for i in sorted(
        rng.choice(len(candidate_weeks), size=len(holdout_weeks), replace=False)
    )]
    random_test = df.week.isin(random_weeks)
    random_train = (
        (df.index >= config["train_start"]) & (df.week <= holdout_weeks[-1])
        & ~random_test & df.nat_demand.notna() & ~df.anomaly
    )
    model = fit_forecaster(df, features, MAIN, random_train, config["lightgbm"])
    random_pred = np.full(len(df), np.nan)
    random_pred[random_test] = predict_load(model, features, MAIN, random_test)

    # Include validation weeks to preserve the task card's rolling refit schedule.
    forward_pred, _ = backtest(
        df, features, MAIN, candidate_weeks, gap_hours=config["gap_hours"],
        retrain_every_weeks=config["retrain_every_weeks"],
        train_start=config["train_start"], model_params=config["lightgbm"],
    )
    return [
        ("Random", random_weeks, random_pred),
        ("Forward", holdout_weeks, forward_pred),
    ]


def compare_gate_metrics(df, predictions, weeks, seed, draws=5000):
    """Compare candidate and baseline metrics with paired weekly bootstrap intervals."""
    model = weekly(df, predictions, weeks)
    baselines = {
        "official": weekly(df, df.official.to_numpy(), weeks),
        "seasonal naive": weekly(
            df, seasonal_naive(df, gap_hours=72), weeks
        ),
    }
    rng = np.random.default_rng(seed)
    results = []
    for metric, label in (("mape", "MAPE"), ("peak_ape", "Daily peak MAPE")):
        candidate = model[metric].to_numpy()
        for baseline_name, baseline in baselines.items():
            difference = candidate - baseline[metric].to_numpy()
            samples = rng.integers(0, len(difference), size=(draws, len(difference)))
            bootstrap = difference[samples].mean(axis=1)
            results.append({
                "metric": label,
                "baseline": baseline_name,
                "model_mean": candidate.mean(),
                "baseline_mean": baseline[metric].mean(),
                "difference": difference.mean(),
                "lower": np.percentile(bootstrap, 2.5),
                "upper": np.percentile(bootstrap, 97.5),
            })
    return results


def log_split_evaluations(config, df, results, frozen_fingerprint: str) -> None:
    """Log the already-scored random and forward comparisons as MLflow evaluation runs."""
    try:
        import mlflow
    except ImportError as error:
        raise RuntimeError(
            "Install MLflow with `python -m pip install -e '.[mlops]'` to log split evaluations"
        ) from error

    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(config["mlflow"]["experiment"])
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    code_dirty = bool(subprocess.run(
        ["git", "status", "--porcelain", "--", "src/load_forecast", "config", "pyproject.toml"],
        capture_output=True, text=True, check=True,
    ).stdout.strip())
    if code_dirty:
        raise ValueError(
            "Commit source, configuration and dependency changes before logging split evaluations"
        )

    for name, weeks, predictions in results:
        scores = weekly(df, predictions, weeks)
        baseline = weekly(df, df.official.to_numpy(), weeks)
        split_fingerprint = holdout_fingerprint(df, weeks)
        run_name = f"split-evaluation-{name.lower()}-seed-{config['seed']}"
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params({
                "evaluation_kind": "split_comparison",
                "split_protocol": name.lower(),
                "seed": config["seed"],
                "n_weeks": len(weeks),
                "train_start": config["train_start"].date().isoformat(),
                "gap_hours": config["gap_hours"],
                "retrain_every_weeks": config["retrain_every_weeks"],
                "evaluation_start": pd.Timestamp(weeks[0]).date().isoformat(),
                "evaluation_end": (pd.Timestamp(weeks[-1]) + pd.Timedelta(days=6)).date().isoformat(),
                "evaluation_sha256": split_fingerprint,
                "frozen_holdout_sha256": frozen_fingerprint,
                **{f"lightgbm.{key}": value for key, value in config["lightgbm"].items()},
            })
            mlflow.log_metrics({
                "weekly_mape": float(scores["mape"].mean()),
                "daily_peak_mape": float(scores["peak_ape"].mean()),
                "official_weekly_mape": float(baseline["mape"].mean()),
                "official_daily_peak_mape": float(baseline["peak_ape"].mean()),
            })
            mlflow.set_tags({
                "evaluation_kind": "split_comparison",
                "split_protocol": name.lower(),
                "git_commit": commit,
                "git_code_dirty": str(code_dirty).lower(),
                "evaluation_sha256": split_fingerprint,
                "frozen_holdout_sha256": frozen_fingerprint,
            })
        print(f"MLflow {name.lower()} evaluation run: {run.info.run_id}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gate",
        action="store_true",
        help="enforce the configured quality threshold on the frozen holdout",
    )
    parser.add_argument(
        "--metrics",
        action="store_true",
        help="compare holdout metrics against baselines with bootstrap intervals",
    )
    parser.add_argument(
        "--log-mlflow",
        action="store_true",
        help="log the random and forward split scores as MLflow evaluation runs",
    )
    args = parser.parse_args()
    config = load_config()
    df, features, validation, holdout, _ = prepare_backtest(config)
    fingerprint = verify_holdout(config, df, holdout)
    print(f"Frozen holdout: {holdout[0]:%Y-%m-%d} to {holdout[-1]:%Y-%m-%d} (week starts)")
    print(f"SHA-256: {fingerprint}")
    results = compare_splits(config, df, features, validation, holdout)
    if args.log_mlflow:
        log_split_evaluations(config, df, results, fingerprint)
        return
    if args.metrics:
        print(f"Paired weekly bootstrap, seed {config['seed']}, 5000 resamples")
        print("Metric | Baseline | Model | Baseline | Model - baseline [95% interval]")
        for result in compare_gate_metrics(
            df, results[1][2], holdout, config["seed"]
        ):
            print(
                f"{result['metric']} | {result['baseline']} | "
                f"{result['model_mean']:.4%} | {result['baseline_mean']:.4%} | "
                f"{result['difference']:+.4%} "
                f"[{result['lower']:+.4%}, {result['upper']:+.4%}]"
            )
        return
    if args.gate:
        policy = config.get("gate")
        if not policy:
            raise ValueError("Gate policy is missing. Select its metric and threshold in Task 3.")
        forward_predictions = results[1][2]
        metric_name = policy["metric"]
        metric_column = {"mape": "mape", "daily_peak_mape": "peak_ape"}.get(metric_name)
        if metric_column is None:
            raise ValueError(f"Unsupported gate metric: {metric_name}")
        measured = float(weekly(df, forward_predictions, holdout)[metric_column].mean())
        threshold = float(policy["threshold"])
        print(f"Gate: {metric_name} {measured:.4%}; threshold {threshold:.4%}")
        if measured > threshold:
            raise SystemExit(1)
        print("Gate passed.")
        return
    for name, weeks, predictions in results:
        metrics = summary(df, predictions, weeks, "LightGBM")
        official = summary(df, df.official.values, weeks, "Official")
        print(
            f"{name}: {len(weeks)} weeks, LightGBM MAPE {metrics['MAPE']:.4%}, "
            f"LightGBM daily peak MAPE {metrics['MAPE at daily peak']:.4%}, "
            f"official MAPE {official['MAPE']:.4%}"
        )


if __name__ == "__main__":
    main()
