"""
src/data.py — data acquisition (Phase 3) and cleaning (Phase 4).

Phase 3 part: download daily OHLCV prices for the 32 assets in config.yaml from
Yahoo Finance, 2015-01-01 -> today, into data/raw/prices_yf.csv (long format).

Design choices:
  * one ticker per request + retry with exponential backoff: Yahoo sometimes
    times out on single tickers (seen with PA=F in Phase 1); a failed ticker
    is retried instead of silently missing.
  * long format (one row per date x asset): the panel layout used everywhere else.
  * every run rewrites the file and appends row counts to a log, so the
    download is re-runnable and auditable.

Run:  python -m src.data download
"""
import sys
import time
from datetime import date

import numpy as np
import pandas as pd
import yfinance as yf

from src.config import CFG, path, assets_table


# ---------------------------------------------------------------------
# Phase 3 — prices
# ---------------------------------------------------------------------
def download_one(ticker: str, start: str, end: str | None = None,
                 retries: int = 4) -> pd.DataFrame:
    """Daily OHLCV for one ticker. Retries with backoff 2, 4, 8 ... seconds."""
    for attempt in range(retries):
        try:
            # auto_adjust=False: keep raw Close (same as the provided CSV) and
            # Adj Close separately. Futures have no dividends, so they are equal there.
            df = yf.download(ticker, start=start, end=end, auto_adjust=False,
                             progress=False, threads=False, multi_level_index=False)
            if len(df) > 0:
                return df
        except Exception as e:  # network errors: retry
            print(f"  {ticker}: attempt {attempt + 1} failed ({e})")
        time.sleep(2 ** (attempt + 1))
    raise RuntimeError(f"Download failed for {ticker} after {retries} attempts")


def download_prices(start: str = CFG["dates"]["history_start"]) -> pd.DataFrame:
    """All assets in config.yaml -> long DataFrame, saved to data/raw/prices_yf.csv."""
    frames = []
    for a in assets_table().itertuples():
        df = download_one(a.ticker, start)
        df = df.reset_index().rename(columns={"Adj Close": "Adj_Close"})
        df.insert(1, "asset", a.name)
        df.insert(2, "ticker", a.ticker)
        df.insert(3, "category", a.category)
        frames.append(df)
        print(f"  {a.name:20s} {a.ticker:9s} {len(df):5d} rows  "
              f"{df['Date'].min().date()} -> {df['Date'].max().date()}")
    prices = pd.concat(frames, ignore_index=True)
    prices = prices[["Date", "asset", "ticker", "category",
                     "Open", "High", "Low", "Close", "Adj_Close", "Volume"]]

    out = path("raw_dir") / "prices_yf.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(out, index=False)

    # Row-count log: one line per asset per run (appended, so history is kept)
    log = (prices.groupby(["asset", "ticker"])
           .agg(rows=("Date", "size"), first=("Date", "min"), last=("Date", "max"))
           .reset_index())
    log.insert(0, "run_date", date.today().isoformat())
    log_path = path("raw_dir") / "download_log.csv"
    log.to_csv(log_path, mode="a", header=not log_path.exists(), index=False)
    print(f"saved {out} : {len(prices):,} rows, {prices['asset'].nunique()} assets")
    return prices


# =====================================================================
# Phase 4 — cleaning
# Every change is recorded in a cleaning log: (step, action, rows before,
# rows after, reason). The log is saved to data/interim/cleaning_log.csv.
# =====================================================================
class CleaningLog:
    """Collects one entry per cleaning action, so every change has a reason."""

    def __init__(self):
        self.rows = []

    def add(self, step, action, before, after, reason):
        self.rows.append(dict(step=step, action=action, rows_before=before,
                              rows_after=after, reason=reason))
        print(f"  [{step}] {action}: {before:,} -> {after:,}")

    def save(self, p):
        pd.DataFrame(self.rows).to_csv(p, index=False)


# Columns of the provided CSV that are synthetic or corrupted (audit, Phase 2)
SYNTHETIC_COLS = {
    "Country": "25 countries are copies of one USD series (F1); one copy kept",
    "Local_Currency": "label only; local conversion is synthetic (F3)",
    "Price_Multiplier": "random noise, lag-1 autocorrelation ≈ 0 (F2)",
    "Local_Open_Price": "= Open × noise multiplier (F3)",
    "Local_Close_Price": "= Close × noise multiplier (F3)",
    "Avg_Tax_Percent": "constant per country, synthetic (F3)",
    "After_Tax_Price": "= Local_Close × (1 + tax), synthetic (F3)",
    "Daily_Change_Pct": "computed on the noisy local price, corr 0.07 with real change (F4)",
}


def reduce_provided(log: CleaningLog) -> pd.DataFrame:
    """Step A: provided CSV 494,325 rows -> its genuine USD rows (PLAN.md Phase 4 A)."""
    df = pd.read_csv(path("provided_csv"), encoding="utf-8-sig", parse_dates=["Date"])
    n0 = len(df)

    # A1. one copy per (Date, Commodity): the USA rows (multiplier ≈ 1, currency USD)
    df = df[df["Country"] == "USA"].copy()
    log.add("A1", "keep Country == 'USA' rows", n0, len(df),
            "all 25 countries share identical OHLCV per (Date, Commodity) (audit F1)")
    assert not df.duplicated(["Date", "Commodity"]).any()

    # A2 + A3. keep market data + hand labels; drop synthetic columns (reason per column)
    keep = ["Date", "Commodity", "Ticker", "Category", "Open", "High", "Low",
            "Close", "Volume", "Tension_Level", "Conflict_Phase", "War_Event"]
    for col, why in SYNTHETIC_COLS.items():
        log.add("A3", f"drop column {col}", len(df), len(df), why)
    df = df[keep]

    # A4. fix labels: drop the IRR proxy; map CSV names -> clean names (config.yaml)
    n = len(df)
    df = df[~df["Commodity"].isin(CFG["dropped_csv_assets"])]
    log.add("A4", "drop 'USD/IRR (proxy)'", n, len(df),
            "identical to EURUSD=X on all days; carries no Iran information (audit F5)")
    amap = assets_table().set_index("csv_name")
    df["asset"] = df["Commodity"].map(amap["name"])
    df["category"] = df["Commodity"].map(amap["category"])
    df["ticker"] = df["Commodity"].map(amap["ticker"])
    assert df["asset"].notna().all(), "unmapped commodity in provided CSV"
    for csv_name, new in [("Zinc", "S&P 500"), ("USD/EUR", "EUR/USD"), ("USD/GBP", "GBP/USD")]:
        log.add("A4", f"rename '{csv_name}' -> '{new}'", len(df), len(df),
                "wrong label for the ticker actually stored (audit F5)")

    # A5. Rice 2024-06-17: the only Rice price in USD/cwt among cents/cwt (×100 unit slip)
    m = (df["asset"] == "Rice") & (df["Date"] == "2024-06-17")
    df.loc[m, ["Open", "High", "Low", "Close"]] *= 100
    log.add("A5", "Rice 2024-06-17 OHLC × 100", int(m.sum()), int(m.sum()),
            "unit slip: 17.685 vs ≈1,800 on neighbouring days; Yahoo shows the CSV is in "
            "cents/cwt and this one day is in USD/cwt (audit F7)")

    df = df.drop(columns=["Commodity", "Ticker", "Category"])
    log.add("A6", "genuine provided rows", n0, len(df), "494,325 -> genuine USD observations")
    return df


def overlap_check(prov: pd.DataFrame, yf_df: pd.DataFrame) -> pd.DataFrame:
    """Step B1: per asset, how often does the provided Close equal Yahoo's Close?

    'match' = relative difference < 0.1%. An asset passes if >= 99% of its days
    match. Failing assets use Yahoo for the whole history (PLAN.md Phase 4 B2),
    because splicing two differently-adjusted series creates fake jumps.
    """
    m = prov[["Date", "asset", "Close"]].merge(
        yf_df[["Date", "asset", "Close"]], on=["Date", "asset"], how="left",
        suffixes=("_csv", "_yf"))
    m["rel_diff"] = (m["Close_csv"] / m["Close_yf"] - 1).abs()
    res = m.groupby("asset").agg(
        days=("Date", "size"),
        days_in_yahoo=("Close_yf", lambda s: int(s.notna().sum())),
        match_rate=("rel_diff", lambda s: float((s < 0.001).mean())),
        median_rel_diff=("rel_diff", "median"),
        median_ratio_csv_to_yahoo=("Close_csv", lambda s: float(
            (s / m.loc[s.index, "Close_yf"]).median())),
    ).reset_index()
    res["passes"] = res["match_rate"] >= 0.99
    # Diagnosis written after inspecting each failing asset (see cleaning notes)
    notes = {
        "Rice": "CSV in cents/cwt, Yahoo in USD/cwt (ratio exactly 100); Yahoo units consistent 2015-2026",
        "Defense ETF": "CSV unadjusted; Yahoo back-adjusted for a 3:1 split and distributions (ratio 2.95 -> 3.00 in steps)",
        "Lithium ETF": "CSV unadjusted; Yahoo back-adjusted for distributions (ratio steps 0.985 -> 1.000)",
        "Gold": "ratio wanders 0.989-0.998 without steps: different futures contract month captured",
    }
    res["diagnosis"] = res["asset"].map(notes).fillna("")
    return res


def combine_sources(prov: pd.DataFrame, yf_df: pd.DataFrame,
                    overlap: pd.DataFrame, log: CleaningLog) -> pd.DataFrame:
    """Step B2-B3: Yahoo before 2024 + provided 2024-01..2026-05-11 + Yahoo after.

    Assets failing the overlap check use Yahoo throughout. Hand labels from the
    provided CSV are attached by date for 2024-01 .. 2026-05 (Phase 12 ablation).
    """
    d0, d1 = CFG["dates"]["provided_start"], CFG["dates"]["provided_end"]
    ok = set(overlap.loc[overlap["passes"], "asset"])
    cols = ["Date", "asset", "ticker", "category", "Open", "High", "Low", "Close", "Volume"]

    y = yf_df[cols].copy()
    in_window = (y["Date"] >= d0) & (y["Date"] <= d1)
    # Yahoo rows inside the provided window are replaced by the CSV for passing assets
    y = y[~(in_window & y["asset"].isin(ok))].assign(source="yahoo")
    p = prov[prov["asset"].isin(ok)][cols].assign(source="provided_csv")
    combined = pd.concat([y, p], ignore_index=True).sort_values(["asset", "Date"])
    log.add("B2", "combine Yahoo + provided CSV", len(yf_df), len(combined),
            f"provided CSV used for {len(ok)} assets in {d0}..{d1}; Yahoo elsewhere; "
            f"Yahoo throughout for {sorted(set(overlap['asset']) - ok)} (overlap check failed)")

    labels = (prov.drop_duplicates("Date")
              .set_index("Date")[["Tension_Level", "Conflict_Phase", "War_Event"]])
    combined = combined.merge(labels, left_on="Date", right_index=True, how="left")
    return combined.reset_index(drop=True)


def detect_spike_glitch(close: pd.Series, jump=0.25, back=0.05) -> pd.Series:
    """True where a price jumps > `jump` and the NEXT day returns to within
    `back` of the day before: a one-day spike that reverses = data error.
    A real move (e.g. WTI going negative in April 2020) does not reverse in
    one day to its previous level, so it is not flagged."""
    prev, nxt = close.shift(1), close.shift(-1)
    jumped = (close / prev - 1).abs() > jump
    reverted = (nxt / prev - 1).abs() < back
    return jumped & reverted


def standard_clean(df: pd.DataFrame, log: CleaningLog):
    """Step C: calendar, short-gap fill, missing report, duplicates, outliers."""
    # C1. duplicates on (date, asset)
    n = len(df)
    df = df.drop_duplicates(["Date", "asset"], keep="first")
    log.add("C1", "drop duplicate (Date, asset)", n, len(df), "one price per asset per day")

    # C2. master calendar = futures trading days: dates on which at least half of
    # the futures contracts have a price. Forex-only days (e.g. US holidays) are
    # dropped; the model predicts on days the main markets trade.
    fut = df[df["ticker"].str.endswith("=F")]
    n_fut = fut["asset"].nunique()
    per_day = fut.groupby("Date")["asset"].nunique()
    calendar = per_day.index[per_day >= n_fut / 2].sort_values()
    calendar = calendar[calendar >= CFG["dates"]["history_start"]]
    n = len(df)
    df = df[df["Date"].isin(calendar)]
    log.add("C2", "align to futures trading calendar", n, len(df),
            f"{len(calendar)} days where >= {n_fut // 2 + n_fut % 2} of {n_fut} futures trade; "
            "forex-only holiday rows dropped")

    # C3. full (date x asset) grid; forward-fill gaps of <= 2 days only
    assets = df["asset"].unique()
    grid = pd.MultiIndex.from_product([calendar, assets], names=["Date", "asset"])
    meta = df.drop_duplicates("asset").set_index("asset")[["ticker", "category"]]
    g = df.set_index(["Date", "asset"]).reindex(grid).reset_index()
    g["ticker"] = g["asset"].map(meta["ticker"])
    g["category"] = g["asset"].map(meta["category"])
    g = g.sort_values(["asset", "Date"])
    g["filled"] = g["Close"].isna()
    price_cols = ["Open", "High", "Low", "Close"]
    g[price_cols] = g.groupby("asset")[price_cols].ffill(limit=2)
    g["filled"] &= g["Close"].notna()               # True only where ffill supplied a value
    g.loc[g["filled"], "Volume"] = 0                 # no trading on a filled day
    g.loc[g["filled"], "source"] = "ffill"
    log.add("C3", "forward-fill gaps <= 2 days", len(df), int(g["Close"].notna().sum()),
            f"{int(g['filled'].sum())} rows filled (holiday/missing quotes); longer gaps stay NaN")
    # hand labels depend only on the date -> fill them for the whole grid
    lab = df.drop_duplicates("Date").set_index("Date")[["Tension_Level", "Conflict_Phase", "War_Event"]]
    g = g.drop(columns=["Tension_Level", "Conflict_Phase", "War_Event"]).merge(
        lab, left_on="Date", right_index=True, how="left")

    # C4. missing-value report per asset and per asset-year; drop if > 10% missing
    g["year"] = g["Date"].dt.year
    miss_year = g.groupby(["asset", "year"])["Close"].apply(lambda s: s.isna().mean()).rename("missing_share")
    miss_asset = g.groupby("asset")["Close"].apply(lambda s: s.isna().mean())
    report = miss_year.reset_index()
    report["asset_missing_share"] = report["asset"].map(miss_asset)
    drop_assets = miss_asset[miss_asset > 0.10].index.tolist()
    drop_years = miss_year[miss_year > 0.10].reset_index()
    n = int(g["Close"].notna().sum())
    g = g[~g["asset"].isin(drop_assets)]
    # Dropped asset-years keep their ROWS but lose their prices (NaN). Deleting the
    # rows would make the next return jump across the hole (e.g. 2015 -> 2017 as
    # if it were one day); with NaN, every return/rolling window across it is NaN.
    key = g.set_index(["asset", "year"]).index
    bad = pd.MultiIndex.from_frame(drop_years[["asset", "year"]])
    g.loc[key.isin(bad), price_cols + ["Volume"]] = np.nan
    g.loc[key.isin(bad), "source"] = "dropped_missing"
    log.add("C4", "drop assets / asset-years with > 10% missing", n, int(g["Close"].notna().sum()),
            f"assets dropped: {drop_assets or 'none'}; asset-years dropped: "
            f"{[tuple(x) for x in drop_years[['asset', 'year']].values] or 'none'}")

    # C5. outliers: flag |daily return| > 25%, fix only one-day spike glitches
    g["ret"] = g.groupby("asset")["Close"].pct_change(fill_method=None)
    flagged = g[g["ret"].abs() > 0.25][["Date", "asset", "Close", "ret", "source"]].copy()
    glitch = g.groupby("asset", group_keys=False)["Close"].apply(detect_spike_glitch)
    glitch = glitch.reindex(g.index).fillna(False).astype(bool)
    flagged["decision"] = "keep: real move (no one-day reversal)"
    flagged.loc[flagged.index.isin(g.index[glitch]), "decision"] = "fix: one-day spike that reverses -> set NaN, ffill"
    # the day AFTER a spike also has |ret| > 25% (the way back); it is fixed with the spike
    # (g is sorted by asset, Date, so shifting within each asset = "next day")
    after_spike = glitch.groupby(g["asset"]).shift(1, fill_value=False).astype(bool)
    flagged.loc[flagged.index.isin(g.index[after_spike]), "decision"] = "fixed with previous day's spike"
    # Notes written after inspecting the flagged rows by hand (2026-12-10)
    manual_notes = {
        ("Rice", "2020-07-15"): "keep: lasting level shift = Yahoo continuous contract rolls to new-crop month (not a data error)",
        ("USD/RUB", "2022-03-21"): "fix: Close 132.0887 is a copy of 2022-03-14's Close and lies above this day's High (107.71)",
        ("USD/RUB", "2022-06-13"): "fix: stale quote 110.674103 (same value reappears 2022-07-18)",
        ("Crude Oil (WTI)", "2020-04-20"): "keep: real event, WTI May contract settled at -37.63 USD",
    }
    for (a, d), note in manual_notes.items():
        flagged.loc[(flagged["asset"] == a) & (flagged["Date"] == d), "decision"] = note

    n_fix = int(glitch.sum())
    # Replace ONLY the glitch rows by the previous day's price (other gaps untouched)
    prev = g.groupby("asset")[price_cols].shift(1)
    g.loc[glitch, price_cols] = prev.loc[glitch].values
    g.loc[glitch, "source"] = "glitch_fixed_ffill"
    log.add("C5", "fix one-day spike glitches", n_fix, n_fix,
            f"{len(flagged)} rows with |ret| > 25% flagged and inspected; {n_fix} spike glitches fixed; "
            "real events kept (see outliers.csv)")

    g = g.drop(columns=["ret", "year"])
    g = g[["Date", "asset", "ticker", "category", "Open", "High", "Low", "Close", "Volume",
           "source", "filled", "Tension_Level", "Conflict_Phase", "War_Event"]]
    return g.reset_index(drop=True), report, flagged.reset_index(drop=True)


def clean_all():
    """Phase 4 end-to-end: writes prices_clean.csv, tension_daily.csv and logs."""
    from src.tension import clean_tension

    log = CleaningLog()
    interim, results = path("interim_dir"), path("results_dir")
    interim.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)

    print("Step A — reduce provided CSV")
    prov = reduce_provided(log)

    print("Step B — overlap check and combine with Yahoo")
    yf_df = pd.read_csv(path("raw_dir") / "prices_yf.csv", parse_dates=["Date"])
    overlap = overlap_check(prov, yf_df)
    overlap.to_csv(results / "overlap_check.csv", index=False)
    print(overlap[["asset", "match_rate", "median_ratio_csv_to_yahoo", "passes"]]
          .round(4).to_string(index=False))
    combined = combine_sources(prov, yf_df, overlap, log)

    print("Step C — standard cleaning")
    clean, missing, outliers = standard_clean(combined, log)
    missing.to_csv(results / "missing_report.csv", index=False)
    outliers.to_csv(results / "outliers.csv", index=False)
    clean.to_csv(interim / "prices_clean.csv", index=False)
    log.add("C6", "saved prices_clean.csv", len(clean), int(clean["Close"].notna().sum()),
            "rows = calendar × assets; second number = rows with a price")

    print("Tension — clean GDELT + GPR")
    clean_tension(log)
    log.save(interim / "cleaning_log.csv")
    print("saved cleaning log:", interim / "cleaning_log.csv")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "download"
    if cmd == "download":
        download_prices()
    elif cmd == "clean":
        clean_all()
