"""
src/tension.py — geopolitical tension data (Phase 3 acquisition).

Source: GDELT event data on Google BigQuery (PLAN.md Phase 3, option 1).
The SQL in src/sql/ aggregates events INSIDE BigQuery to one row per
(publication date, actor pair), so only a few thousand rows come back.

  * gdelt_v2_daily.sql : GDELT 2.0, 2015-02-18 -> today (~37.6 GB scanned)
  * gdelt_v1_daily.sql : GDELT 1.0, 2015-01-01 -> 2015-02-17 (~0.3 GB)
    (GDELT 2.0 starts on 2015-02-18; v1 fills the first seven weeks)

Cost safety: the project runs in the BigQuery SANDBOX (no billing account
linked, checked 2026-12-10), so queries cannot be charged. On top of that,
--maximum_bytes_billed caps each query at 40 GB: BigQuery refuses to run a
query that would scan more.

Requires the Google Cloud SDK (`bq` command) and a logged-in account.
If `bq` complains about Python, set CLOUDSDK_PYTHON to a Python executable.

Run:  python -m src.tension fetch
Output: data/raw/gdelt_daily_dyads.csv
"""
import io
import os
import shutil
import subprocess
import sys
from datetime import date

import numpy as np
import pandas as pd

from src.config import CFG, ROOT, path

GCP_PROJECT = CFG.get("gcp_project", "fleet-unison-431404-n2")
MAX_BYTES = 40 * 10**9          # hard cap per query (40 GB)
SQL_DIR = ROOT / "src" / "sql"


def run_bq(sql_file: str) -> pd.DataFrame:
    """Run one SQL file with the `bq` CLI and return the result as a DataFrame."""
    # Remove "--" comments (a leading "--" would be read as a CLI flag), then join
    # everything into ONE line: on Windows `bq` is a .cmd batch file, and batch
    # files cut an argument at the first newline. (No "--" appears inside the
    # SQL strings, so cutting each line at "--" is safe.)
    lines = [l.split("--")[0].strip() for l in (SQL_DIR / sql_file).read_text().splitlines()]
    sql = " ".join(l for l in lines if l)
    bq = shutil.which("bq") or shutil.which("bq.cmd")
    if bq is None:
        raise RuntimeError("Google Cloud SDK `bq` command not found")
    cmd = [bq, f"--project_id={GCP_PROJECT}", "query", "--use_legacy_sql=false",
           f"--maximum_bytes_billed={MAX_BYTES}", "--format=csv",
           "--max_rows=1000000", sql]
    res = subprocess.run(cmd, capture_output=True, text=True, env=os.environ)
    if res.returncode != 0:
        raise RuntimeError(f"bq failed for {sql_file}:\n{res.stderr}\n{res.stdout}")
    # bq may print a status line before the CSV; the CSV starts at the header.
    text = res.stdout[res.stdout.index("date,dyad"):]
    return pd.read_csv(io.StringIO(text), parse_dates=["date"])


def fetch_gdelt() -> pd.DataFrame:
    """Both GDELT versions -> one table, saved to data/raw/gdelt_daily_dyads.csv."""
    v1 = run_bq("gdelt_v1_daily.sql").assign(gdelt_version=1)
    v2 = run_bq("gdelt_v2_daily.sql").assign(gdelt_version=2)
    # The v1 query is limited by partition date; keep its rows strictly before v2 starts.
    v1 = v1[v1["date"] < "2015-02-18"]
    df = pd.concat([v1, v2], ignore_index=True).sort_values(["date", "dyad"])

    out = path("raw_dir") / "gdelt_daily_dyads.csv"
    df.to_csv(out, index=False)
    log_path = path("raw_dir") / "download_log.csv"
    pd.DataFrame([{"run_date": date.today().isoformat(), "asset": "GDELT dyads",
                   "ticker": "gdelt-bq", "rows": len(df),
                   "first": df["date"].min().date(), "last": df["date"].max().date()}]
                 ).to_csv(log_path, mode="a", header=not log_path.exists(), index=False)
    print(f"saved {out}: {len(df):,} rows (v1 {len(v1)}, v2 {len(v2)}), "
          f"{df['date'].min().date()} -> {df['date'].max().date()}")
    return df


GPR_URL = "https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls"


def fetch_gpr() -> pd.DataFrame:
    """Caldara & Iacoviello daily Geopolitical Risk index (PLAN.md backup source).

    Why also download it: GDELT has a genuine upstream outage on
    2025-06-15 .. 2025-07-01 (the Iran-Israel "12-day war"), plus a few thin days.
    GPR covers those days, so Phase 4 can use it to fill/flag the gap with
    measured data instead of guesses. The raw .xls is kept untouched.
    """
    import requests

    raw = path("raw_dir") / "gpr_daily.xls"
    r = requests.get(GPR_URL, timeout=120)
    r.raise_for_status()
    raw.write_bytes(r.content)
    df = pd.read_excel(raw)        # needs the xlrd package for .xls files
    log_path = path("raw_dir") / "download_log.csv"
    pd.DataFrame([{"run_date": date.today().isoformat(), "asset": "GPR daily",
                   "ticker": "gpr", "rows": len(df), "first": "", "last": ""}]
                 ).to_csv(log_path, mode="a", header=not log_path.exists(), index=False)
    print(f"saved {raw}: {len(df):,} rows; columns: {list(df.columns)}")
    return df


# ---------------------------------------------------------------------
# Live update without BigQuery: GDELT 2.0 15-minute event files
# ---------------------------------------------------------------------
# The BigQuery table gdeltv2.events is built from these public files, so
# aggregating them with the SAME rules as src/sql/gdelt_v2_daily.sql gives
# the same daily numbers (checked against BigQuery for 2026-12-01). The app
# uses this to extend the history to today without any cloud account.
# Two streams per 15 minutes: English news and machine-translated news. The
# BigQuery table holds BOTH, so both are read (English alone gives ~60%).
GDELT_FILE_URLS = ["http://data.gdeltproject.org/gdeltv2/{stamp}.export.CSV.zip",
                   "http://data.gdeltproject.org/gdeltv2/{stamp}.translation.export.CSV.zip"]
# 0-based column positions in the 61-column GDELT 2.0 event export
GDELT_COLS = {7: "a1", 17: "a2", 28: "root", 30: "goldstein", 31: "mentions",
              34: "tone", 59: "dateadded"}
ACTORS = ["IRN", "ISR", "USA", "LBN", "YEM"]
DYADS = ["IRN-ISR", "IRN-USA", "IRN-LBN", "IRN-YEM", "ISR-LBN", "ISR-YEM", "USA-YEM"]


def _read_gdelt_file(url: str) -> pd.DataFrame | None:
    """One 15-minute export file -> rows between our actors (None if missing)."""
    import requests

    r = requests.get(url, timeout=60)
    if r.status_code != 200:
        return None
    df = pd.read_csv(io.BytesIO(r.content), compression="zip", sep="\t", header=None,
                     usecols=list(GDELT_COLS), dtype={7: str, 17: str, 28: str},
                     quoting=3, low_memory=False).rename(columns=GDELT_COLS)
    return df[df["a1"].isin(ACTORS) & df["a2"].isin(ACTORS) & (df["a1"] != df["a2"])]


def gdelt_day_from_files(day: pd.Timestamp, max_workers: int = 8) -> pd.DataFrame:
    """All 2 x 96 files of one UTC day -> (date, dyad) rows like the BigQuery query."""
    from concurrent.futures import ThreadPoolExecutor

    stamps = [(day + pd.Timedelta(minutes=15 * i)).strftime("%Y%m%d%H%M%S") for i in range(96)]
    urls = [u.format(stamp=s) for s in stamps for u in GDELT_FILE_URLS]
    with ThreadPoolExecutor(max_workers) as ex:
        parts = [p for p in ex.map(_read_gdelt_file, urls) if p is not None]
    if not parts:
        return pd.DataFrame()
    ev = pd.concat(parts, ignore_index=True)
    # same rules as the SQL: date = DATEADDED day; dyad = sorted actor pair
    ev["date"] = pd.to_datetime(ev["dateadded"].astype(str).str[:8], format="%Y%m%d")
    ev = ev[ev["date"] == day]
    pair = np.sort(ev[["a1", "a2"]].to_numpy(), axis=1)
    ev["dyad"] = pd.Series(pair[:, 0], index=ev.index) + "-" + pd.Series(pair[:, 1], index=ev.index)
    ev = ev[ev["dyad"].isin(DYADS)]
    ev["root"] = pd.to_numeric(ev["root"], errors="coerce")
    ev["conflict"] = ev["root"].between(18, 20)
    ev["cm"] = ev["mentions"].where(ev["conflict"], 0)
    ev["gx"] = ev["goldstein"] * ev["mentions"]
    out = ev.groupby(["date", "dyad"]).agg(
        n_events=("root", "size"), n_conflict=("conflict", "sum"), sum_mentions=("mentions", "sum"),
        conflict_mentions=("cm", "sum"), mean_goldstein=("goldstein", "mean"),
        sum_goldstein_x_mentions=("gx", "sum"), mean_tone=("tone", "mean")).reset_index()
    out["n_files"] = len(parts)
    return out


# ---------------------------------------------------------------------
# Phase 4 — clean tension data -> data/interim/tension_daily.csv
# ---------------------------------------------------------------------
def aggregate_dyads(g: pd.DataFrame) -> pd.DataFrame:
    """(date, dyad) rows -> one row per date with combined tension measures.

    Shared by the historical cleaning and (later) the live app, so the daily
    measures are defined once.
    """
    g = g.copy()
    g["tone_x_events"] = g["mean_tone"] * g["n_events"]
    d = g.groupby("date").agg(
        n_events=("n_events", "sum"),
        n_conflict=("n_conflict", "sum"),              # CAMEO root 18-20 events
        sum_mentions=("sum_mentions", "sum"),
        conflict_mentions=("conflict_mentions", "sum"),  # mention-weighted conflict intensity
        gx=("sum_goldstein_x_mentions", "sum"),
        tx=("tone_x_events", "sum"),
    )
    d["goldstein_w"] = d["gx"] / d["sum_mentions"]     # mention-weighted mean Goldstein
    d["mean_tone"] = d["tx"] / d["n_events"]           # event-weighted mean tone
    d["conflict_share"] = d["n_conflict"] / d["n_events"]
    d = d.drop(columns=["gx", "tx"])
    # conflict mentions per actor pair (lets later analysis see WHO is in conflict)
    wide = g.pivot_table(index="date", columns="dyad", values="conflict_mentions",
                         aggfunc="sum", fill_value=0)
    wide.columns = [f"cm_{c.replace('-', '_')}" for c in wide.columns]
    return d.join(wide)


def parse_gpr(raw: pd.DataFrame) -> pd.DataFrame:
    """GPR .xls sheet -> daily table (date index; gprd, gprd_act, gprd_threat)."""
    return (raw.assign(date=pd.to_datetime(raw["DAY"].astype(str), format="%Y%m%d"))
            .set_index("date")[["GPRD", "GPRD_ACT", "GPRD_THREAT"]]
            .rename(columns=str.lower))


def tension_daily_from(dyads: pd.DataFrame, gpr: pd.DataFrame) -> pd.DataFrame:
    """(date, dyad) GDELT rows + parsed GPR -> daily tension table (calendar days).

    A pure function used by BOTH the historical cleaning (clean_tension) and the
    live app (src/predict.py), so live tension is processed exactly like training.

    Calendar days, not trading days: news happens at weekends too, and the
    Phase 6 features (7-day max, 30-day z-score) need the full timeline.

    Data-quality rules:
      * gdelt_missing: GDELT has no rows for the day (upstream outage, e.g.
        2025-06-15 .. 2025-07-01)
      * gdelt_thin: fewer than 25% of the median daily events of the PREVIOUS
        30 days (partial outage). Only past days are used, so the same rule
        works live.
      On flagged days the GDELT measures are set to NaN (unknown, not zero:
      "no data" must not look like "no conflict"). GPR stays available and
      is the fallback.
    """
    d = aggregate_dyads(dyads)
    days = pd.date_range(CFG["dates"]["history_start"], d.index.max(), freq="D")
    d = d.reindex(days)
    d.index.name = "date"

    d["gdelt_missing"] = d["n_events"].isna()
    trailing_median = d["n_events"].shift(1).rolling(30, min_periods=10).median()
    d["gdelt_thin"] = (d["n_events"] < 0.25 * trailing_median) & ~d["gdelt_missing"]
    gdelt_cols = [c for c in d.columns if c not in ("gdelt_missing", "gdelt_thin")]
    d.loc[d["gdelt_thin"], gdelt_cols] = float("nan")
    return d.join(gpr, how="left")


def clean_tension(log=None) -> pd.DataFrame:
    """Phase 4: raw GDELT dyads + GPR -> data/interim/tension_daily.csv.

    Also saves compact copies of the two inputs in data/interim/ (dyads and
    parsed GPR): the app starts from them and only adds the newest days.
    """
    g = pd.read_csv(path("raw_dir") / "gdelt_daily_dyads.csv", parse_dates=["date"])
    gpr = parse_gpr(pd.read_excel(path("raw_dir") / "gpr_daily.xls", engine="xlrd"))
    d = tension_daily_from(g, gpr)

    interim = path("interim_dir")
    g.to_csv(interim / "gdelt_daily_dyads.csv", index=False)
    gpr.reset_index().to_csv(interim / "gpr_daily.csv", index=False)
    out = interim / "tension_daily.csv"
    d.reset_index().to_csv(out, index=False)
    n_miss, n_thin = int(d["gdelt_missing"].sum()), int(d["gdelt_thin"].sum())
    if log is not None:
        log.add("T1", "GDELT dyads -> daily tension (calendar days)", len(g), len(d),
                "7 actor pairs summed per publication date; weighted Goldstein/tone")
        log.add("T2", "flag GDELT missing / thin days -> NaN", len(d), len(d) - n_miss - n_thin,
                f"{n_miss} missing days (incl. 2025-06-15..07-01 upstream outage), "
                f"{n_thin} thin days (< 25% of trailing 30-day median); NaN = unknown, not zero")
        log.add("T3", "join GPR daily index", len(d), int(d["gprd"].notna().sum()),
                "backup measure covering GDELT gaps; GPR ends " + str(gpr.index.max().date()))
    print(f"saved {out}: {len(d)} days; GDELT missing {n_miss}, thin {n_thin}")
    return d


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "fetch"
    if cmd in ("fetch", "gdelt"):
        fetch_gdelt()
    if cmd in ("fetch", "gpr"):
        fetch_gpr()
