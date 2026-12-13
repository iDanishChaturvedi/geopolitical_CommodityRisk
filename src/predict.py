"""
src/predict.py — live inference used by the Streamlit app (Phase 13).

Live flow (every step reuses the TRAINING code, so there is no training-serving skew):
  1. prices : last ~300 trading days from Yahoo -> src.data.standard_clean
              (same calendar, short-gap fill and glitch rules as training)
  2. tension: saved GDELT history + missing recent days rebuilt from GDELT's
              public 15-minute files (identical to BigQuery, checked) + fresh
              GPR -> src.tension.tension_daily_from (same flags as training)
  3. features: src.features.build_panel   (the same function as training)
  4. model  : models/pipeline.joblib      (refit on all labelled data)

Every function takes `as_of`, so the whole flow can be replayed for a past
date and compared with data/processed/panel.csv (consistency_check below).
"""
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from src.config import CFG, assets_table, path
from src.data import CleaningLog, download_one, standard_clean
from src.features import build_panel
from src.tension import gdelt_day_from_files, parse_gpr, tension_daily_from, GPR_URL

MARKET_CLOSE_UTC_HOUR = 22    # after ~22:00 UTC US futures/equity sessions have closed


def load_artifacts():
    """Production model, evaluation model and metadata."""
    mdir = path("models_dir")
    meta = json.loads((mdir / "metadata.json").read_text())
    return joblib.load(mdir / "pipeline.joblib"), joblib.load(mdir / "pipeline_eval.joblib"), meta


def last_complete_day(now: datetime | None = None) -> pd.Timestamp:
    """Today if markets have closed (UTC), else yesterday: never use a partial bar."""
    now = now or datetime.now(timezone.utc)
    d = pd.Timestamp(now.date())
    return d if now.hour >= MARKET_CLOSE_UTC_HOUR else d - pd.Timedelta(days=1)


# ---------------------------------------------------------------------
# 1. prices
# ---------------------------------------------------------------------
def live_prices(as_of: pd.Timestamp, n_days: int = CFG["live_lookback_trading_days"]) -> pd.DataFrame:
    """Download and clean the last `n_days` trading days up to `as_of` (inclusive)."""
    start = (as_of - pd.Timedelta(days=int(n_days * 7 / 5) + 40)).strftime("%Y-%m-%d")
    end = (as_of + pd.Timedelta(days=1)).strftime("%Y-%m-%d")      # yfinance end is exclusive
    frames = []
    for a in assets_table().itertuples():
        df = download_one(a.ticker, start, end).reset_index()
        df["asset"], df["ticker"], df["category"] = a.name, a.ticker, a.category
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True)
    raw = raw[raw["Date"] <= as_of]
    raw = raw[["Date", "asset", "ticker", "category", "Open", "High", "Low", "Close", "Volume"]].assign(
        source="yahoo", Tension_Level=np.nan, Conflict_Phase=np.nan, War_Event=np.nan)
    clean, _, _ = standard_clean(raw, CleaningLog())
    return clean


# ---------------------------------------------------------------------
# 2. tension
# ---------------------------------------------------------------------
def live_tension(as_of: pd.Timestamp, refresh_gpr: bool = True) -> pd.DataFrame:
    """Daily tension up to `as_of`: saved history + recent days from GDELT files."""
    interim = path("interim_dir")
    dyads = pd.read_csv(interim / "gdelt_daily_dyads.csv", parse_dates=["date"])
    # The BigQuery history was downloaded DURING its last UTC day, so that day is
    # incomplete (2026-12-10: 1,252 conflict-dyad mentions vs ~3,000-4,500 on full
    # days). Trust the history only up to the day before; later days are rebuilt
    # below from GDELT's 15-minute files (verified identical to BigQuery).
    hist_end = dyads["date"].max() - pd.Timedelta(days=1)
    dyads = dyads[dyads["date"] <= min(hist_end, as_of)]

    # Add the days after the saved history (cached on disk: each day is fetched once)
    cache = interim / "gdelt_live_cache.csv"
    # empty cache = same columns AND dtypes as the history (an untyped empty frame
    # would turn every numeric column into 'object' when concatenated)
    cached = pd.read_csv(cache, parse_dates=["date"]) if cache.exists() else dyads.iloc[0:0]
    have = set(dyads["date"]) | set(cached["date"])
    # The current UTC day is still being published: only complete days are used
    newest_complete = min(as_of, pd.Timestamp(datetime.now(timezone.utc).date()) - pd.Timedelta(days=1))
    missing = [d for d in pd.date_range(hist_end + pd.Timedelta(days=1), newest_complete) if d not in have]
    new = [gdelt_day_from_files(d) for d in missing]
    new = [n.drop(columns="n_files") for n in new if len(n)]
    if new:
        cached = pd.concat([cached] + new, ignore_index=True)
        cached.to_csv(cache, index=False)
    extra = cached[(cached["date"] > hist_end) & (cached["date"] <= as_of)]
    dyads = pd.concat([dyads, extra], ignore_index=True)

    gpr = pd.read_csv(interim / "gpr_daily.csv", parse_dates=["date"]).set_index("date")
    if refresh_gpr:
        try:
            import io, requests
            r = requests.get(GPR_URL, timeout=60)
            r.raise_for_status()
            gpr = parse_gpr(pd.read_excel(io.BytesIO(r.content), engine="xlrd"))
        except Exception:
            pass                                    # keep the saved copy; GPR is a backup measure
    gpr = gpr[gpr.index <= as_of]
    return tension_daily_from(dyads, gpr).reset_index()


# ---------------------------------------------------------------------
# 3-4. features and predictions
# ---------------------------------------------------------------------
def live_panel(as_of: pd.Timestamp | None = None, refresh_gpr: bool = True):
    as_of = as_of or last_complete_day()
    prices = live_prices(as_of)
    tension = live_tension(as_of, refresh_gpr=refresh_gpr)
    panel = build_panel(prices, tension, with_target=False)
    return panel, prices, tension


def predict_latest(panel: pd.DataFrame, pipe, meta: dict) -> pd.DataFrame:
    """Probability of a big move in the next 5 trading days, for the latest date."""
    latest = panel["Date"].max()
    rows = panel[panel["Date"] == latest].copy()
    rows["p"] = pipe.predict_proba(rows[meta["input_columns"]])[:, 1]
    rows["base_rate"] = rows["asset"].map(meta["base_rates"])
    rows["relative_risk"] = rows["p"] / rows["base_rate"]
    rows["alert"] = rows["p"] >= meta["threshold"]
    # stricter second level (src/high_alert.py); absent in old metadata -> never fires
    rows["high_alert"] = rows["p"] >= meta.get("high_threshold", float("inf"))
    rows["level"] = np.where(rows["high_alert"], "HIGH ALERT", np.where(rows["alert"], "alert", "calm"))
    return rows.sort_values("p", ascending=False).reset_index(drop=True)


def explain_row(pipe, row: pd.DataFrame, meta: dict, top: int = 12) -> pd.DataFrame:
    """SHAP contributions (log-odds) of the model inputs for ONE prediction."""
    import shap
    from src.train import transform_inputs

    X = transform_inputs(pipe, row[meta["input_columns"]])
    model = pipe.named_steps["model"]
    if hasattr(model, "coef_"):                       # linear model: exact contribution = coef * scaled value
        sv = (np.asarray(X) * model.coef_[0])[0]
    else:
        sv = np.asarray(shap.TreeExplainer(model).shap_values(X))
        sv = sv[1][0] if sv.ndim == 3 and sv.shape[0] == 2 else (sv[0, :, 1] if sv.ndim == 3 else sv[0])
    out = pd.DataFrame({"input": X.columns, "value": np.asarray(X)[0], "shap": sv})
    return out.reindex(out["shap"].abs().sort_values(ascending=False).index).head(top)


# ---------------------------------------------------------------------
# News (GDELT DOC API): headlines only, never a model input
# ---------------------------------------------------------------------
def headlines(n: int = 20, timespan: str = "48h") -> pd.DataFrame:
    """Latest Iran/Israel/USA conflict headlines. Raises on failure (the app
    catches it and shows a message instead of crashing)."""
    import requests

    import time
    q = '(iran OR israel OR hezbollah OR houthi) (strike OR missile OR attack OR sanctions OR military)'
    params = {"query": q, "mode": "artlist", "maxrecords": n, "format": "json",
              "sort": "datedesc", "timespan": timespan, "sourcelang": "english"}
    # The DOC API allows one request every 5 seconds and answers 429 otherwise
    # (e.g. right after another query from the same IP): wait 6 s and retry once.
    for attempt in range(2):
        r = requests.get("https://api.gdeltproject.org/api/v2/doc/doc", params=params, timeout=25)
        if r.status_code != 429:
            break
        time.sleep(6)
    r.raise_for_status()
    arts = r.json().get("articles", [])
    df = pd.DataFrame(arts)
    if df.empty:
        return df
    df["seendate"] = pd.to_datetime(df["seendate"], format="%Y%m%dT%H%M%SZ", errors="coerce")
    return df[["seendate", "title", "domain", "url"]]


# ---------------------------------------------------------------------
# Phase 13 done-check: live features for a past date == training features
# ---------------------------------------------------------------------
def consistency_check(as_of: str) -> pd.DataFrame:
    from src.features import OWN_FEATURES, TENSION_FEATURES, market_feature_names

    as_of = pd.Timestamp(as_of)
    feats = OWN_FEATURES + market_feature_names(None) + TENSION_FEATURES
    live, _, _ = live_panel(as_of, refresh_gpr=False)
    live = live[live["Date"] == as_of].set_index("asset")[feats]
    ref = pd.read_csv(path("processed_dir") / "panel.csv", parse_dates=["Date"])
    ref = ref[ref["Date"] == as_of].set_index("asset")[feats]
    live = live.loc[ref.index]
    diff = (live - ref).abs()
    bad = diff.gt(1e-6 * (1 + ref.abs())) | (live.isna() != ref.isna())
    return pd.DataFrame({"feature": feats, "n_assets": len(ref), "mismatches": bad.sum().values,
                         "max_abs_diff": diff.max().values})
