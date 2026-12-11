"""
src/features.py — ALL feature and target formulas live here.

Why one file: the training pipeline and the Streamlit app both import these
functions, so a feature is computed in exactly the same way in both places
(this prevents "training-serving skew").

Rule for every feature: it may only use data up to and including day t.
Only the TARGET looks forward (that is its job); it is never a model input.

Phase 1 adds the target. Phase 6 adds the features.
"""
import numpy as np
import pandas as pd

from src.config import CFG


# ---------------------------------------------------------------------
# Target (PLAN.md section 1)
# ---------------------------------------------------------------------
def make_target(close: pd.Series,
                horizon: int = CFG["target"]["horizon_days"],
                vol_window: int = CFG["target"]["vol_window"],
                multiplier: float = CFG["target"]["multiplier"]) -> pd.DataFrame:
    """Big-move target for ONE asset's closing prices (sorted by date).

    y_t = 1  if |log(C_{t+h} / C_t)| > multiplier * sigma_t * sqrt(h)
    where sigma_t = rolling std of daily log returns over the last
    `vol_window` days (known at day t).

    Why volatility-scaled: a 3% move is huge for gold or EUR/USD but normal
    for natural gas. Dividing by the asset's own recent volatility makes
    "big" mean the same thing for every asset. sqrt(h) converts daily
    volatility to h-day volatility (random-walk scaling).

    Returns a DataFrame with:
      fwd_ret   : the h-day forward log return (uses the FUTURE; target only)
      threshold : multiplier * sigma_t * sqrt(h)
      y         : 1 / 0, NaN where the future or the volatility is unknown
                  (the last h rows and the first vol_window rows)
    """
    log_close = np.log(close)
    daily_ret = log_close.diff()                                 # r_t = log C_t - log C_{t-1}
    sigma = daily_ret.rolling(vol_window, min_periods=vol_window).std()
    fwd_ret = log_close.shift(-horizon) - log_close               # FUTURE: target only
    threshold = multiplier * sigma * np.sqrt(horizon)

    y = (fwd_ret.abs() > threshold).astype(float)
    y[fwd_ret.isna() | threshold.isna()] = np.nan                 # unknown -> NaN, not 0
    return pd.DataFrame({"fwd_ret": fwd_ret, "threshold": threshold, "y": y})


def add_target(prices: pd.DataFrame) -> pd.DataFrame:
    """make_target() applied per asset on the long price table (sorted by asset, Date)."""
    prices = prices.sort_values(["asset", "Date"]).copy()
    t = prices.groupby("asset", group_keys=False)["Close"].apply(make_target)
    return prices.join(t)


# ---------------------------------------------------------------------
# Tension score (used by EDA and by the Phase 6 tension features)
# ---------------------------------------------------------------------
def tension_score_daily(tension: pd.DataFrame, window: int = 7) -> pd.Series:
    """Daily tension score on CALENDAR days (index = date).

    score = 7-day trailing mean of log(1 + conflict_mentions)

      * conflict_mentions = mentions of Iran/Israel/USA/Lebanon/Yemen events
        with CAMEO root codes 18-20 (assault, fight, mass violence): how much
        violent conflict is being reported.
      * log(1 + x): counts are heavily right-skewed; the log stops one huge
        day from dominating and makes "doubling" the unit of change.
      * 7-day mean: smooths day-of-week noise and survives short data gaps
        (min 4 valid days); the long June 2025 GDELT outage stays NaN.
    """
    s = np.log1p(tension.set_index("date")["conflict_mentions"])
    return s.rolling(window, min_periods=4).mean().rename("tension_score")


def to_trading_days(daily: pd.Series | pd.DataFrame, trading_dates) -> pd.Series | pd.DataFrame:
    """Map a calendar-day tension series onto trading days WITHOUT look-ahead.

    GDELT days are UTC calendar days; US markets close about 21:00 UTC, so news
    from calendar day t is not fully known at the close of trading day t.
    Rule: trading day t uses tension up to calendar day t-1 (shift by one
    calendar day). Monday therefore sees Friday-Sunday news.
    """
    lagged = daily.shift(1, freq="D")                 # value of day t-1 stamped on day t
    return lagged.reindex(pd.DatetimeIndex(trading_dates))


# =====================================================================
# Phase 6 — features. Every function uses data up to and including day t
# (rolling windows, .shift(+k) and .diff() only; never .shift(-k)).
# =====================================================================
DAYS_SINCE_CAP = 60          # cap for "days since last own big move" (trading days)
SPIKE_CAP = 90               # cap for "days since tension spike" (calendar days)
HAND_TENSION_ORDER = {"Low": 0, "Moderate": 1, "High": 2, "Critical": 3, "War-Level": 4}


def _slug(name: str) -> str:
    """'Crude Oil (Brent)' -> 'crude_oil_brent' (safe column names)."""
    return "".join(c if c.isalnum() else "_" for c in name.lower()).strip("_").replace("__", "_")


def _days_since(flag: pd.Series, cap: int) -> pd.Series:
    """Rows since the last True in `flag` (0 on a True row), capped at `cap`.

    The cap keeps the value identical whether the history starts 10 years
    or 6 months back (needed so live features equal training features).
    """
    flag = flag.fillna(False).astype(bool)
    group = flag.cumsum()                          # increases at every True
    count = flag.groupby(group).cumcount()         # rows since that True
    out = count.where(group > 0, cap).astype(float)  # before the first True -> cap
    return out.clip(upper=cap)


def _zscore(x: pd.Series, window: int, min_periods: int) -> pd.Series:
    """z-score of x_t against the PREVIOUS `window` values (t-window .. t-1)."""
    base = x.shift(1).rolling(window, min_periods=min_periods)
    sd = base.std()
    # A constant history (std = 0, e.g. unchanged volume) makes the z-score
    # undefined: NaN, not infinity.
    return (x - base.mean()) / sd.where(sd > 0)


# ---------------------------------------------------------------------
# Own-asset features (computed separately for every asset)
# ---------------------------------------------------------------------
def own_asset_features(g: pd.DataFrame) -> pd.DataFrame:
    """Features of ONE asset from its own OHLCV (rows sorted by date)."""
    c = g["Close"]
    logc = np.log(c.where(c > 0))     # log undefined for WTI's negative April 2020 prices -> NaN
    r = logc.diff()                   # daily log return
    f = pd.DataFrame(index=g.index)

    f["ret_1"] = r
    f["ret_5"] = logc - logc.shift(5)
    f["ret_20"] = logc - logc.shift(20)
    f["vol_20"] = r.rolling(20, min_periods=20).std()
    f["vol_60"] = r.rolling(60, min_periods=60).std()
    f["vol_ratio"] = f["vol_20"] / f["vol_60"]            # > 1: volatility rising
    # the past 5-day move in units of its expected size (same scale as the target)
    expected = f["vol_20"].shift(5) * np.sqrt(5)
    f["move_z_5"] = f["ret_5"] / expected.where(expected > 0)   # zero volatility (stale prices) -> NaN

    # RSI(14), simple-moving-average version. Wilder's exponential version
    # depends on how far back the data starts; the rolling one does not,
    # so the app (short history) and training (long history) agree exactly.
    d = c.diff()
    gain = d.clip(lower=0).rolling(14, min_periods=14).mean()
    loss = (-d.clip(upper=0)).rolling(14, min_periods=14).mean()
    f["rsi_14"] = 100 - 100 / (1 + gain / loss)

    f["dist_ma50"] = logc - np.log(c.rolling(50, min_periods=50).mean())
    f["hl_range_5"] = ((g["High"] - g["Low"]) / c.abs()).rolling(5, min_periods=5).mean()

    # volume z-score: not for FX (Yahoo FX volume is always 0, audit F8)
    if g["ticker"].iloc[0].endswith("=X"):
        f["volume_z"] = np.nan
    else:
        lv = np.log1p(g["Volume"])
        f["volume_z"] = _zscore(lv, 20, 15)

    # Days since this asset's last big move. The target of day s is only known
    # at s+5 (it uses C_{s+5}), so day t may only use targets up to t-5.
    y_known = make_target(c)["y"].shift(5)
    f["days_since_big"] = _days_since(y_known == 1, DAYS_SINCE_CAP)
    f["_past_big"] = y_known            # helper for the market-wide share (dropped later)
    return f


# ---------------------------------------------------------------------
# Market-context features (one value per date, shared by all assets)
# ---------------------------------------------------------------------
def market_features(prices: pd.DataFrame, past_big: pd.DataFrame) -> pd.DataFrame:
    """Cross-asset context per date. `prices` is the long table, `past_big`
    the per-row known-big-move flag (from own_asset_features)."""
    close = prices.pivot(index="Date", columns="asset", values="Close").sort_index()
    logc = np.log(close.where(close > 0))
    m = pd.DataFrame(index=close.index)

    # 5-day return of every asset (32 columns)
    ret5 = logc - logc.shift(5)
    for a in ret5.columns:
        m[f"mkt_ret5_{_slug(a)}"] = ret5[a]

    brent, wti = close["Crude Oil (Brent)"], close["Crude Oil (WTI)"]
    rbob, ho = close["Gasoline (RBOB)"], close["Heating Oil"]
    # Brent-WTI spread (USD/bbl): seaborne vs US-inland crude; widens on Middle-East supply risk
    spread = brent - wti
    # 3-2-1 crack spread (USD/bbl): refining margin; RBOB and HO are quoted in USD/gallon (42 gal/bbl)
    crack = (2 * rbob * 42 + ho * 42 - 3 * wti) / 3
    gold_oil = np.log(close["Gold"] / brent)
    gold_silver = np.log(close["Gold"] / close["Silver"])
    for name, s in [("brent_wti", spread), ("crack", crack),
                    ("gold_oil", gold_oil), ("gold_silver", gold_silver)]:
        m[f"mkt_{name}_z250"] = _zscore(s, 250, 120)        # unusual vs the past year?
        m[f"mkt_{name}_chg20"] = s - s.shift(20)            # direction of the last month

    spx_r = logc["S&P 500"].diff()
    m["mkt_spx_vol20"] = spx_r.rolling(20, min_periods=20).std() * np.sqrt(252)  # annualised

    # share of target assets whose last KNOWN 5-day move was big (market-wide stress)
    pb = past_big.assign(Date=prices["Date"].values, asset=prices["asset"].values)
    targets = [a["name"] for a in CFG["assets"] if a["target"]]
    m["mkt_bigmove_share"] = (pb[pb["asset"].isin(targets)]
                              .groupby("Date")["_past_big"].mean().reindex(m.index))
    return m


# ---------------------------------------------------------------------
# Tension features (calendar days -> lagged onto trading days)
# ---------------------------------------------------------------------
def tension_features_daily(tension: pd.DataFrame) -> pd.DataFrame:
    """Tension features on CALENDAR days (index = date), before the 1-day lag."""
    t = tension.set_index("date").sort_index()
    x = np.log1p(t["conflict_mentions"])          # daily conflict intensity (NaN on outage days)
    f = pd.DataFrame(index=t.index)
    f["t_level"] = tension_score_daily(tension)                    # 7-day mean
    f["t_chg7"] = f["t_level"] - f["t_level"].shift(7)             # rising or falling?
    f["t_z30"] = _zscore(x, 30, 20)                                # today vs the last 30 days
    f["t_max7"] = x.rolling(7, min_periods=4).max()                # worst day of the week
    spike = f["t_z30"] > 2
    f["t_days_since_spike"] = _days_since(spike, SPIKE_CAP)
    f["t_conflict_share7"] = t["conflict_share"].rolling(7, min_periods=4).mean()
    f["t_goldstein7"] = t["goldstein_w"].rolling(7, min_periods=4).mean()
    f["t_tone7"] = t["mean_tone"].rolling(7, min_periods=4).mean()
    f["t_iran_israel7"] = np.log1p(t["cm_IRN_ISR"]).rolling(7, min_periods=4).mean()
    f["t_iran_usa7"] = np.log1p(t["cm_IRN_USA"]).rolling(7, min_periods=4).mean()
    f["t_available"] = f["t_level"].notna().astype(float)          # 0 during GDELT outages
    # GPR (global geopolitical risk): backup measure, also covers GDELT gaps
    g = np.log1p(t["gprd"])            # log(1+x): the index is 0 on at least one day
    f["gpr_level7"] = g.rolling(7, min_periods=4).mean()
    f["gpr_z30"] = _zscore(g, 30, 20)
    f["gpr_act7"] = np.log1p(t["gprd_act"]).rolling(7, min_periods=4).mean()
    return f


# ---------------------------------------------------------------------
# Feature lists (used by the training pipeline and the app)
# ---------------------------------------------------------------------
OWN_FEATURES = ["ret_1", "ret_5", "ret_20", "vol_20", "vol_60", "vol_ratio", "move_z_5",
                "rsi_14", "dist_ma50", "hl_range_5", "volume_z", "days_since_big"]
TENSION_FEATURES = ["t_level", "t_chg7", "t_z30", "t_max7", "t_days_since_spike",
                    "t_conflict_share7", "t_goldstein7", "t_tone7", "t_iran_israel7",
                    "t_iran_usa7", "t_available", "gpr_level7", "gpr_z30", "gpr_act7"]
CAT_FEATURES = ["asset", "category", "dow"]       # one-hot in the pipeline
CYCLIC_FEATURES = ["month"]                      # sin/cos in the pipeline
TARGET_COLS = ["y", "fwd_ret", "threshold"]


def market_feature_names(prices_or_assets) -> list[str]:
    names = [f"mkt_ret5_{_slug(a['name'])}" for a in CFG["assets"]]
    for n in ["brent_wti", "crack", "gold_oil", "gold_silver"]:
        names += [f"mkt_{n}_z250", f"mkt_{n}_chg20"]
    return names + ["mkt_spx_vol20", "mkt_bigmove_share"]


def build_panel(prices: pd.DataFrame, tension: pd.DataFrame,
                with_target: bool = True) -> pd.DataFrame:
    """Long price table + daily tension -> modelling panel (one row per asset-day).

    Used by training (full history) AND by the app (recent window), so both
    compute identical features. Rows: target assets only (pegged currencies
    feed the market context but are not predicted).
    """
    prices = prices.sort_values(["asset", "Date"]).reset_index(drop=True)

    own = prices.groupby("asset", group_keys=False)[prices.columns.tolist()].apply(own_asset_features)
    own = own.reindex(prices.index)
    mkt = market_features(prices, own[["_past_big"]])
    ten = to_trading_days(tension_features_daily(tension), mkt.index)

    panel = pd.concat([prices[["Date", "asset", "ticker", "category"]], own.drop(columns="_past_big")], axis=1)
    panel = panel.merge(mkt, left_on="Date", right_index=True, how="left")
    panel = panel.merge(ten, left_on="Date", right_index=True, how="left")
    panel["dow"] = panel["Date"].dt.dayofweek.astype(str)
    panel["month"] = panel["Date"].dt.month

    # hand labels of the provided CSV (2024-01 .. 2026-05 only): Phase 12 ablation, not a default feature
    if "Tension_Level" in prices.columns:
        panel["hand_tension"] = prices["Tension_Level"].map(HAND_TENSION_ORDER)

    if with_target:
        tgt = prices.groupby("asset", group_keys=False)["Close"].apply(make_target).reindex(prices.index)
        panel = pd.concat([panel, tgt], axis=1)

    targets = [a["name"] for a in CFG["assets"] if a["target"]]
    panel = panel[panel["asset"].isin(targets)]
    # safety net: any remaining division by zero is "undefined" (NaN), never infinity
    num = panel.select_dtypes("number").columns
    panel[num] = panel[num].replace([np.inf, -np.inf], np.nan)
    return panel.reset_index(drop=True)


def make_panel_file():
    """Phase 6: data/interim -> data/processed/panel.csv (rows with a known label)."""
    from src.config import path

    prices = pd.read_csv(path("interim_dir") / "prices_clean.csv", parse_dates=["Date"])
    tension = pd.read_csv(path("interim_dir") / "tension_daily.csv", parse_dates=["date"])
    panel = build_panel(prices, tension)
    n_all = len(panel)
    # Rows without a label: the last 5 days per asset (future unknown), the first
    # 20 (no volatility yet) and price gaps. They cannot be used for training.
    panel = panel[panel["y"].notna()].reset_index(drop=True)
    out = path("processed_dir") / "panel.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(out, index=False)
    print(f"saved {out}: {len(panel):,} rows (of {n_all:,}) x {panel.shape[1]} columns; "
          f"positive rate {panel['y'].mean():.3f}")
    return panel


if __name__ == "__main__":
    make_panel_file()
