"""Measure the added value of RDF calendar features on the frozen holdout."""

import json
from hashlib import sha256

import numpy as np
import pandas as pd

from .backtest import backtest
from .calendar_kb import build_kb, calendar_days, graph_fingerprint, kb_day_features
from .config import load_config
from .data import WEATHER
from .evaluation import scoring_mask, weekly
from .features import KBCTX, RECENT, TIME, build_features
from .holdout import verify_holdout
from .train import _data_fingerprints, _git_provenance, prepare_evaluation_frame

HISTORY_YEARS = 2
CALENDAR_COLUMNS = ["holiday", "Holiday_ID"]
BASELINE_COLUMNS = TIME + RECENT + WEATHER + CALENDAR_COLUMNS
MODELS = {
    "holiday-flags": BASELINE_COLUMNS,
    "graph-context": BASELINE_COLUMNS + KBCTX,
}


def known_calendar(days, week, cutoff):
    """Project recurring holidays from dates observed by this forecast's cutoff."""
    history = days.loc[:cutoff.normalize()]
    holidays = history.loc[history.holiday.eq(1)]
    observed = holidays.assign(
        month=holidays.index.month, day=holidays.index.day, year=holidays.index.year,
    )
    counts = observed.groupby(["month", "day", "hid"]).year.nunique()
    repeated = counts[counts >= HISTORY_YEARS].reset_index()
    # Ambiguous dates stay unflagged rather than picking a holiday code arbitrarily.
    known = repeated.loc[~repeated.duplicated(["month", "day"], keep=False)]
    recurring = known.set_index(["month", "day"]).hid.to_dict()

    # Each forecast day can look 14 days either side for a holiday.
    index = pd.date_range(week - pd.Timedelta(days=14), week + pd.Timedelta(days=20))
    ids = history.hid.reindex(index, fill_value=0)
    future = index[index > cutoff.normalize()]
    ids.loc[future] = [recurring.get((date.month, date.day), 0) for date in future]
    return pd.DataFrame(
        {"holiday": ids.ne(0).astype(int), "hid": ids, "school": 0, "weekday": index.day_of_week},
        index=index,
    )


def as_of_calendar(df):
    """Build the calendar features used by each training and scoring week."""
    days = calendar_days(df)
    pieces = []
    fingerprints = {}
    for week, cutoff in df[["week", "cutoff"]].drop_duplicates().itertuples(index=False, name=None):
        calendar = known_calendar(days, week, cutoff)
        graph = build_kb(calendar)
        target_days = pd.date_range(week, periods=7)
        context = kb_day_features(graph, target_days)[KBCTX]
        pieces.append(calendar.loc[target_days, ["holiday", "hid"]].join(context))
        fingerprints[week] = graph_fingerprint(graph)

    features = pd.concat(pieces).rename(columns={"hid": "Holiday_ID"})
    return features.reindex(df.index.normalize()).set_axis(df.index), fingerprints


def run_ablation(config, df, features, validation, holdout):
    """Keep the original rolling refit schedule and score identical eligible hours."""
    eligible = df.week.isin(holdout).to_numpy() & scoring_mask(df)
    scores = {}
    for name, columns in MODELS.items():
        prediction, _ = backtest(
            df, features, columns, validation + holdout, gap_hours=config["gap_hours"],
            retrain_every_weeks=config["retrain_every_weeks"], train_start=config["train_start"],
            model_params=config["lightgbm"],
        )
        if not np.isfinite(prediction[eligible]).all():
            raise ValueError(f"{name} has missing predictions on eligible holdout hours")
        scores[name] = weekly(df, prediction, holdout)
    return scores, int(eligible.sum())


def main():
    import mlflow

    config = load_config()
    commit, _, dirty = _git_provenance()
    if commit == "unknown" or dirty:
        raise ValueError("Commit the experiment code before logging the comparison")
    df, validation, holdout, _ = prepare_evaluation_frame(config)
    holdout_sha = verify_holdout(config, df, holdout)

    calendar, graph_fingerprints = as_of_calendar(df.loc[df.week <= holdout[-1]])
    manifest = "\n".join(f"{week.date()} {graph_fingerprints[week]}" for week in holdout)
    snapshot_sha = sha256(manifest.encode("utf-8")).hexdigest()

    # Both variants use the original lag and weather proxy with identical settings.
    # Calendar-specific lag replacement would change those inputs as well.
    feature_inputs = df.assign(school=0, special=0)
    feature_inputs[calendar.columns] = calendar
    features = build_features(feature_inputs, gap_hours=config["gap_hours"], clean_lags=False)
    scores, n_hours = run_ablation(config, df, features, validation, holdout)
    paired = scores["graph-context"].mape - scores["holiday-flags"].mape
    rng = np.random.default_rng(config["seed"])
    samples = rng.choice(paired.to_numpy(), size=(2000, len(paired)), replace=True)
    lo, hi = np.percentile(samples.mean(axis=1), [2.5, 97.5])

    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(config["mlflow"]["experiment"])
    data_hashes = _data_fingerprints(config)
    summary = {}
    for name, result in scores.items():
        metrics = {
            "holdout_mape": float(result.mape.mean()),
            "holdout_daily_peak_mape": float(result.peak_ape.mean()),
        }
        with mlflow.start_run(run_name=f"entry-03-calendar-{name}-seed-{config['seed']}") as run:
            mlflow.log_params({
                "variant": name,
                "date_projection_min_years": HISTORY_YEARS,
                "calendar_inputs": "observed-before-cutoff-plus-projected-recurring-holidays",
                "school_feature": False,
                "clean_lags": False,
                "seed": config["seed"],
                "gap_hours": config["gap_hours"],
                "retrain_every_weeks": config["retrain_every_weeks"],
                "train_start": config["train_start"].date().isoformat(),
                "holdout_first_week": holdout[0].date().isoformat(),
                "holdout_last_week": holdout[-1].date().isoformat(),
                "holdout_weeks": len(holdout),
                "holdout_hours": n_hours,
                "features": ",".join(MODELS[name]),
                **{f"lightgbm.{key}": value for key, value in config["lightgbm"].items()},
            })
            mlflow.set_tags({
                "git_commit": commit,
                "holdout_sha256": holdout_sha,
                "raw_data_sha256": data_hashes["combined"],
                "calendar_snapshot_manifest_sha256": snapshot_sha,
            })
            mlflow.log_metrics(metrics)
            mlflow.log_text(result.to_csv(index_label="week"), "weekly-scores.csv")
            mlflow.log_text(manifest + "\n", "calendar-holdout-snapshots.txt")
            if name == "graph-context":
                mlflow.log_metrics({
                    "mape_delta_graph_minus_baseline": float(paired.mean()),
                    "paired_ci_low": float(lo),
                    "paired_ci_high": float(hi),
                })
            summary[name] = {"run_id": run.info.run_id, **metrics}

    print(json.dumps({
        "commit": commit,
        "holdout_sha256": holdout_sha,
        "calendar_snapshot_manifest_sha256": snapshot_sha,
        "holdout_weeks": len(holdout),
        "holdout_hours": n_hours,
        "runs": summary,
        "mape_delta_percentage_points": float(100 * paired.mean()),
        "paired_95_ci_percentage_points": [float(100 * lo), float(100 * hi)],
    }, indent=2))


if __name__ == "__main__":
    main()
