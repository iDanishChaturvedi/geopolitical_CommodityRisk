"""
src/high_alert.py — a second, stricter alert level ("HIGH ALERT") to cut false alarms (Phase 12 add-on).

The normal alert (p >= 0.124, max F1 on CV fold 5) is tuned to CATCH big moves: it fires on
about 65% of days and only ~22% of alerts are followed by a big move. The high alert keeps
the model and the normal alert unchanged and adds a higher cut-off for "this one is serious":
fewer alerts, each more likely to be right.

How the cut-off is chosen (fairly, never on the forward test):
  * refit the selected model on the fold-5 training rows (as run_phase12 step 3) and predict
    fold 5 (10 Nov 2025 -> 11 May 2026, the last 125 training days)
  * high threshold = the probability that maximises F0.5 on fold 5. F0.5 is the F-score that
    weighs precision (alerts that come true) twice as much as recall (moves caught), which
    is exactly "minimise fake alerts, but still raise some"
  * stored in models/metadata.json as "high_threshold", next to the normal "threshold",
    so the app and src/predict.py use it; the forward test then measures it once
    (src/alert_check.py)

Outputs: reports/results/cv_fold5_predictions.csv, models/metadata.json (high_threshold added)
Run:  python -m src.high_alert     (~3 min: one XGBoost refit)
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from src.config import path

BETA = 0.5   # F-beta with beta < 1 favours precision; 0.5 = precision counts twice as much


def fold5_predictions(meta) -> pd.DataFrame:
    """Refit the selected model on the fold-5 training rows (exactly as run_phase12 step 3)."""
    from src import train as T
    panel = T.load_panel()
    tr, _ = T.split_periods(panel)
    splits = T.date_cv_splits(tr["Date"])
    cols = T.feature_columns()
    y = tr["y"].astype(int)
    # same positive-class weight as Phase 12 (only used if the imbalance strategy is "weight")
    pos_w = float((y.iloc[splits[0][0]] == 0).sum() / (y.iloc[splits[0][0]] == 1).sum())
    row = {"model": meta["model"], "imbalance": meta["imbalance"], "params": meta["params"]}
    tr5, te5 = splits[-1]
    pipe = T.configured_pipeline(row, pos_w)
    pipe.fit(tr.iloc[tr5][cols], y.iloc[tr5])
    out = tr.iloc[te5][["Date", "asset", "category"]].copy()
    out["y"] = y.iloc[te5].to_numpy()
    out["p"] = pipe.predict_proba(tr.iloc[te5][cols])[:, 1]
    return out


def best_fbeta_threshold(y, p, beta: float = BETA):
    """Threshold maximising F-beta, plus the precision / recall / alert share it gives."""
    prec, rec, thr = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]                  # the last point has no threshold
    fb = (1 + beta ** 2) * prec * rec / np.clip(beta ** 2 * prec + rec, 1e-12, None)
    i = int(np.nanargmax(fb))
    return float(thr[i]), {"f_beta": float(fb[i]), "precision": float(prec[i]), "recall": float(rec[i]),
                           "alert_share": float((p >= thr[i]).mean())}


def main():
    from src.train import best_f1_threshold
    meta_file = path("models_dir") / "metadata.json"
    meta = json.loads(meta_file.read_text())
    f5 = fold5_predictions(meta)
    f5.to_csv(path("results_dir") / "cv_fold5_predictions.csv", index=False)

    # reproduction check: the normal alert threshold must come out the same as the saved one
    thr_f1, _ = best_f1_threshold(f5["y"], f5["p"])
    print(f"fold 5 {f5['Date'].min().date()} -> {f5['Date'].max().date()} ({len(f5):,} rows); "
          f"F1 threshold {thr_f1:.4f} (saved {meta['threshold']:.4f})")
    assert abs(thr_f1 - meta["threshold"]) < 1e-3, "fold-5 refit does not reproduce Phase 12"

    hi, stats = best_fbeta_threshold(f5["y"].to_numpy(), f5["p"].to_numpy())
    print(f"high alert threshold (max F{BETA} on fold 5): {hi:.4f}  "
          + "  ".join(f"{k} {v:.3f}" for k, v in stats.items()) + f"  base rate {f5['y'].mean():.3f}")
    meta.update({"high_threshold": hi, "high_threshold_source": f"max F{BETA} on CV fold 5",
                 "high_threshold_fold5": stats})
    meta_file.write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
