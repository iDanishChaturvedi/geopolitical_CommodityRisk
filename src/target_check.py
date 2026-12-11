"""
src/target_check.py — Phase 1: positive rate of the big-move target per asset.

PLAN.md Phase 1: "Compute the actual positive rate of the target per asset;
if outside 8-25%, adjust the 1.5x multiplier NOW, before any modelling."

Data: Yahoo daily closes 2015-01-01 -> today for the 32 assets in config.yaml.
(The official raw download is Phase 3; this is a quick pre-check only.)

Run:  python -m src.target_check [cache.csv]
Output: reports/results/target_positive_rate.csv
"""
import sys
from pathlib import Path

import pandas as pd
import yfinance as yf

from src.config import CFG, path, assets_table
from src.features import make_target


def load_closes(cache: Path | None) -> pd.DataFrame:
    """Wide table of closes (date x ticker), cached so reruns need no internet."""
    if cache is not None and cache.exists():
        return pd.read_csv(cache, index_col=0, parse_dates=True)
    tickers = assets_table()["ticker"].tolist()
    data = yf.download(tickers, start=CFG["dates"]["history_start"],
                       auto_adjust=False, progress=False, threads=True)
    closes = data["Close"]
    if cache is not None:
        closes.to_csv(cache)
    return closes


def main():
    cache = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    closes = load_closes(cache)
    assets = assets_table()
    lo, hi = CFG["target"]["positive_rate_range"]

    rows = []
    # Try the planned multiplier and neighbours, so a change (if needed) is evidence-based.
    for mult in [1.25, 1.5, 1.75]:
        for a in assets.itertuples():
            # dropna(): each asset is evaluated on its OWN trading days
            # (forex trades on days futures do not, and vice versa).
            c = closes[a.ticker].dropna()
            t = make_target(c, multiplier=mult)
            y = t["y"].dropna()
            rows.append({"multiplier": mult, "asset": a.name, "ticker": a.ticker,
                         "category": a.category, "is_target": a.target,
                         "n_labelled": len(y), "positive_rate": y.mean()})
    res = pd.DataFrame(rows)

    out = path("results_dir") / "target_positive_rate.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out, index=False)

    # Summary: pooled rate over target assets, and how many assets fall outside the range.
    tgt = res[res["is_target"]]
    summary = tgt.groupby("multiplier").agg(
        pooled_rate=("positive_rate", "mean"),
        min_rate=("positive_rate", "min"),
        max_rate=("positive_rate", "max"),
        n_outside=("positive_rate", lambda s: int(((s < lo) | (s > hi)).sum())),
    )
    print(summary.round(3).to_string())
    print()
    planned = res[res["multiplier"] == CFG["target"]["multiplier"]]
    print(planned[["asset", "is_target", "n_labelled", "positive_rate"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
