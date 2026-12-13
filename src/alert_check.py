"""
src/alert_check.py — how accurate were the alerts, asset by asset? (Phase 12 add-on, track record)

Question: on the forward test (Jun-Dec 2026, never used for training or tuning), when the app's
alert fired, did a big move (a "volatility jump") really follow, and when it stayed quiet, was
the week really calm?

  big move / volatility jump = the asset moved more than 1.5x its normal 5-day volatility in
  the next 5 trading days (the target y, computed from real prices: |fwd_ret| > move_threshold)
  alert = predicted probability >= the alert threshold saved with the model (0.124, chosen as
  max F1 on CV fold 5, BEFORE the forward test; nothing here is re-tuned)

Per asset (130 trading days each):
  alert hit rate     = alerts followed by a big move / alerts               (precision)
  big moves caught   = big moves that had an alert the day before / big moves (recall)
  calm calls right   = quiet days with no big move / quiet days               (NPV)
  accuracy           = all right calls / all days
  ranking (ROC-AUC)  = chance the model gives a random big-move day a higher probability than
                       a random calm day (0.5 = coin flip); needs no threshold

Fair comparison: a RANDOM alerter that fires on the same share of days. It would catch
big moves at a rate equal to its alert share, and its calm calls would be right at the
asset's no-move rate. The model's skill is the gap above that.

HIGH ALERT (src/high_alert.py): a stricter second level, p >= high_threshold (max F0.5 on
CV fold 5, also chosen before the forward test). Reported the same way: how many high alerts,
how many came true, how many big moves they caught.

Aggregate: the plain average over the 30 assets (each asset counts equally), and the
same without USD/TRY (77% big-move weeks in 2026 from steady lira depreciation; it would
otherwise flatter the averages).

Outputs: reports/results/alert_accuracy_by_asset.csv, alert_accuracy_summary.csv,
         reports/figures/P12_alert_accuracy.png
Run:  python -m src.alert_check     (seconds; reads saved predictions only)
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config import path

METRICS = ["alert_hit_rate", "big_moves_caught", "calm_calls_right", "accuracy", "ranking_auc"]


def _ratio(a, b):
    return a / b if b else np.nan


def asset_table(fp: pd.DataFrame, threshold: float, high: float = np.inf) -> pd.DataFrame:
    rows = []
    for asset, g in fp.groupby("asset"):
        y = g["y"].astype(int).to_numpy()
        alert = (g["p"].to_numpy() >= threshold).astype(int)
        tp = int(((y == 1) & (alert == 1)).sum()); fp_ = int(((y == 0) & (alert == 1)).sum())
        fn = int(((y == 1) & (alert == 0)).sum()); tn = int(((y == 0) & (alert == 0)).sum())
        alert_share, base = alert.mean(), y.mean()
        rows.append({
            "asset": asset, "category": g["category"].iloc[0], "days": len(g),
            "big_moves": int(y.sum()), "alerts": int(alert.sum()),
            "correct_alerts": tp, "false_alarms": fp_, "missed_moves": fn, "correct_calm": tn,
            "alert_hit_rate": _ratio(tp, tp + fp_),          # NaN if the asset never got an alert
            "big_moves_caught": _ratio(tp, tp + fn),
            "calm_calls_right": _ratio(tn, tn + fn),          # NaN if the alert fired every day
            "accuracy": (tp + tn) / len(y),
            "ranking_auc": roc_auc_score(y, g["p"]) if 0 < y.sum() < len(y) else np.nan,
            # what a random alerter firing on the same share of days would score
            "random_hit_rate": base, "random_caught": alert_share, "random_calm_right": 1 - base,
            "alert_share": alert_share,
            # stricter HIGH ALERT level (inf = not configured -> never fires)
            "high_alerts": int((g["p"] >= high).sum()),
            "high_correct": int(((g["p"] >= high) & (g["y"] == 1)).sum())})
    return pd.DataFrame(rows)


def summary(t: pd.DataFrame) -> pd.DataFrame:
    """Average over assets (each asset counts once; NaN entries are skipped)."""
    cols = METRICS + ["random_hit_rate", "random_caught", "random_calm_right", "alert_share"]
    out = []
    for name, d in {"all 30 assets": t, "without USD/TRY": t[t["asset"] != "USD/TRY"]}.items():
        hi_n, hi_ok, moves = d["high_alerts"].sum(), d["high_correct"].sum(), d["big_moves"].sum()
        out.append({"assets": name, "n_assets": len(d), **d[cols].mean().to_dict(),
                    "assets_beating_random_ranking": int((d["ranking_auc"] > 0.5).sum()),
                    # high alerts are rare per asset, so they are POOLED over assets (not averaged)
                    "normal_alerts_total": int(d["alerts"].sum()),
                    "normal_alert_hit_rate_pooled": d["correct_alerts"].sum() / d["alerts"].sum(),
                    "high_alerts_total": int(hi_n), "high_alert_share": hi_n / d["days"].sum(),
                    "high_alert_hit_rate_pooled": hi_ok / hi_n if hi_n else np.nan,
                    "high_alert_caught_pooled": hi_ok / moves,
                    "base_rate_pooled": moves / d["days"].sum(),
                    "assets_with_high_alerts": int((d["high_alerts"] > 0).sum())})
    return pd.DataFrame(out)


def figure(t: pd.DataFrame, out):
    """Per asset: big moves caught and calm calls right (model vs random alerter), ranking AUC."""
    import matplotlib.pyplot as plt
    from src import plotstyle as ps
    ps.apply()
    t = t.sort_values("ranking_auc")
    yy = np.arange(len(t))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 8.5), sharey=True)
    a1.barh(yy, t["ranking_auc"], color=ps.BLUE)
    a1.axvline(0.5, color=ps.INK2, linestyle="--", linewidth=1, label="coin flip (0.5)")
    a1.set_xlim(0.3, 1); a1.set_yticks(yy); a1.set_yticklabels(t["asset"])
    a1.set_title("Ranking: big-move day scored above a calm day"); a1.legend(fontsize=8, loc="lower right")
    a2.scatter(t["big_moves_caught"], yy, color=ps.ORANGE, label="big moves caught (model)", zorder=3)
    a2.scatter(t["random_caught"], yy, color=ps.ORANGE, marker="|", s=120, label="same, random alerter")
    a2.scatter(t["calm_calls_right"], yy, color=ps.BLUE, label="calm calls right (model)", zorder=3)
    a2.scatter(t["random_calm_right"], yy, color=ps.BLUE, marker="|", s=120, label="same, random alerter")
    a2.set_xlim(-0.02, 1.02); a2.set_title("Alerts at threshold 0.124 vs a random alerter")
    a2.legend(fontsize=8, loc="lower left")
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def main():
    res = path("results_dir")
    meta = json.loads((path("models_dir") / "metadata.json").read_text())
    fp = pd.read_csv(res / "forward_test_predictions.csv", parse_dates=["Date"])
    t = asset_table(fp, meta["threshold"], meta.get("high_threshold", np.inf))
    s = summary(t)
    t.round(4).to_csv(res / "alert_accuracy_by_asset.csv", index=False)
    s.round(4).to_csv(res / "alert_accuracy_summary.csv", index=False)
    figure(t, path("figures_dir") / "P12_alert_accuracy.png")
    pd.set_option("display.width", 220)
    print(t[["asset", "big_moves", "alerts", "alert_hit_rate", "big_moves_caught", "calm_calls_right",
             "accuracy", "ranking_auc", "high_alerts", "high_correct"]].round(3).to_string(index=False))
    print(s.round(3).T.to_string())


if __name__ == "__main__":
    main()
