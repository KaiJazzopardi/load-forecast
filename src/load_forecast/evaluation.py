"""Score forecast accuracy, cost and the cutoff monitoring signal."""

import numpy as np
import pandas as pd

from .calendar_kb import CQ, NS
from .data import WEATHER
from .features import FLAGS, KBCTX, MAIN, RECENT


def scoring_mask(df: pd.DataFrame) -> np.ndarray:
    """Use the same eligible hours for the model and the official forecast."""
    return (df.nat_demand.notna() & df.official.notna() & ~df.anomaly).values


def weekly(df: pd.DataFrame, pred, target_weeks) -> pd.DataFrame:
    y = df.nat_demand
    m = df.week.isin(target_weeks).values & scoring_mask(df) & ~np.isnan(pred)
    e = pd.DataFrame({"week": df.week.values[m], "date": df.index.normalize()[m], "y": y.values[m], "p": pred[m]})
    e["ape"] = (e.p - e.y).abs() / e.y
    peak = e.loc[e.groupby("date").y.idxmax()]                       # each day's metered peak hour
    g = e.groupby("week")
    return pd.DataFrame({"mape": g.ape.mean(), "peak_ape": peak.groupby("week").ape.mean(),
                         "bias": g.p.sum() / g.y.sum() - 1, "weekly_peak_err_mw": g.p.max() - g.y.max()})


def summary(df: pd.DataFrame, pred, target_weeks, name) -> dict:
    w = weekly(df, pred, target_weeks)
    return {"forecaster": name, "MAPE": w.mape.mean(), "MAPE at daily peak": w.peak_ape.mean(), "bias": w.bias.mean(),
            "weekly peak error (MW)": w.weekly_peak_err_mw.mean(), "|weekly peak error| (MW)": w.weekly_peak_err_mw.abs().mean()}


def gap_ci(df: pd.DataFrame, predictions, target_weeks, rng):
    dd = (weekly(df, predictions["LightGBM"], target_weeks).mape - weekly(df, predictions["official"], target_weeks).mape).values
    bb = np.array([rng.choice(dd, len(dd)).mean() for _ in range(2000)])
    return dd.mean(), np.percentile(bb, 2.5), np.percentile(bb, 97.5), (dd < 0).sum(), len(dd)


def week_drivers(week, df, features, predictions, models, kb, days, *, gap_hours: int) -> dict:
    """Facts for a dispatch briefing: this week's forecast against last week's, split into the model's own drivers."""
    prev = week - pd.Timedelta(days=7)
    m = models[max(k for k in models if k <= week)]
    out = {}
    for lab_, w in [("this", week), ("last", prev)]:
        sel = (df.week == w).values
        contrib = m.predict(features.loc[sel, MAIN], pred_contrib=True)         # SHAP values on the ratio scale
        lvl = features.loc[sel, "level_7d"].values
        out[lab_] = {"mean_mw": float(np.mean(predictions[sel])), "level": float(lvl.mean()),
                     "contrib": pd.DataFrame(contrib[:, :-1], columns=MAIN).mean(), "ratio": float(contrib.sum(1).mean()),
                     "peak_mw": float(np.max(predictions[sel])), "peak_at": df.index[sel][np.argmax(predictions[sel])]}
    a, b = out["this"], out["last"]
    group = {"calendar and season": FLAGS + KBCTX + ["doy"], "recent load": RECENT,
             "weather proxy": WEATHER, "time of week": ["hour", "dow", "how", "horizon"]}
    drivers = {g: float((a["contrib"][cols] - b["contrib"][cols]).sum() * a["level"]) for g, cols in group.items()}
    drivers["level of the last 7 days"] = float((a["level"] - b["level"]) * b["ratio"])
    kb_days = [f"{str(r[0])} {r[1]}" for r in kb.query(CQ["CQ1 · non-working days in the week of 2 Nov 2019"]
               .replace("2019-11-02", f"{week:%Y-%m-%d}").replace("2019-11-08", f"{week + pd.Timedelta(days=6):%Y-%m-%d}"), initNs=NS)]
    return {"week_start": f"{week:%Y-%m-%d}", "cutoff": f"{week - pd.Timedelta(hours=gap_hours + 1):%Y-%m-%d %H:%M}",
            "forecast_mean_mw": round(a["mean_mw"]), "last_week_forecast_mean_mw": round(b["mean_mw"]),
            "change_pct": round(100 * (a["mean_mw"] / b["mean_mw"] - 1), 1), "forecast_peak_mw": round(a["peak_mw"]),
            "forecast_peak_at": f"{a['peak_at']:%a %H:%M}", "drivers_mw": {k: round(v) for k, v in drivers.items()},
            "non_working_days": kb_days, "school_in_session": bool(days.loc[week, "school"]),
            "model": f"LightGBM, trained to {max(k for k in models if k <= week) - pd.Timedelta(hours=gap_hours + 1):%Y-%m-%d %H:%M}"}


def cost_per_week(
    df: pd.DataFrame, p, target_weeks, uplift=0.0, *,
    cost_short: float, cost_long: float,
) -> float:
    m = df.week.isin(target_weeks).values & scoring_mask(df) & ~np.isnan(p)
    err = df.nat_demand.values[m] - p[m] * (1 + uplift)                        # > 0: short (load above plan); < 0: long
    return float((cost_short * err.clip(min=0) + cost_long * (-err).clip(min=0)).sum() / len(target_weeks))


def seen_residual(df: pd.DataFrame, p, target_weeks, *, gap_hours: int) -> pd.Series:
    """Measure forecast bias on the 96 already metered hours at each cutoff."""
    ok = scoring_mask(df)
    y = df.nat_demand
    out = {}
    for w in target_weeks:
        cut = w - pd.Timedelta(hours=gap_hours + 1)
        m = (df.index > cut - pd.Timedelta(hours=96)) & (df.index <= cut) & ok & ~np.isnan(p)
        out[w] = float((p[m].sum() / y.values[m].sum()) - 1) if m.sum() else np.nan
    return pd.Series(out)
