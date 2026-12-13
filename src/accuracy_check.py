"""
src/accuracy_check.py — plain accuracy of the selected model, measured fairly (Phase 12 add-on).

Why this file exists: accuracy is easy to explain ("x% of calls were right") but on its own
it flatters an imbalanced problem: about 82% of forward-test rows are "no big move", so a
model that NEVER predicts a move is already 82% accurate. Accuracy is therefore always
reported here NEXT TO that always-0 baseline, plus balanced accuracy and recall.

Fairness rule: the accuracy threshold is chosen on CV fold 5 (the last 125 training days,
before the forward test), never on the forward test itself. Choosing it on the forward test
would be "peeking" and would overstate the result.

Steps:
  1. refit the selected model (models/metadata.json) on the fold-5 training rows and predict
     fold 5 -> check that the F1 threshold matches the saved one (proves we reproduce Phase 12)
  2. on fold 5, pick the threshold that maximises accuracy
  3. apply BOTH thresholds (the F1 "alert" threshold and the accuracy threshold) unchanged to
     the saved forward-test predictions; compare with always-0; all assets and without USD/TRY
  4. accuracy by confidence band (how often calm calls / high-risk calls were right)

Outputs:
  reports/results/cv_fold5_predictions.csv
  reports/results/accuracy_summary.csv        one row per (rule x data set)
  reports/results/accuracy_by_band.csv        big-move rate per probability band (forward test,
                                              all assets and without USD/TRY)
  reports/results/accuracy_threshold.json     the chosen thresholds and how they were chosen
  reports/figures/P12_accuracy.png

Run:  python -m src.accuracy_check      (~3 min: one XGBoost refit)
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from src.config import path

# Probability bands for "how often was the model right when it said ...?"
BANDS = [0, 0.10, 0.20, 0.30, 1.0]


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


def best_accuracy_threshold(y, p):
    """Threshold (grid 0.01-0.95) with the highest accuracy; ties -> the lowest threshold,
    so the model raises as many alerts as it can without losing accuracy."""
    grid = np.round(np.arange(0.01, 0.951, 0.005), 3)
    acc = np.array([((p >= t).astype(int) == y).mean() for t in grid])
    i = int(np.argmax(acc))
    return float(grid[i]), float(acc[i]), pd.DataFrame({"threshold": grid, "accuracy": acc})


def scores(y, yhat) -> dict:
    """Confusion-matrix based scores. NPV = how often a 'no big move' call was right."""
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    div = lambda a, b: a / b if b else np.nan
    rec, spec = div(tp, tp + fn), div(tn, tn + fp)
    return {"n": len(y), "accuracy": (tp + tn) / len(y), "balanced_accuracy": (rec + spec) / 2,
            "recall": rec, "specificity": spec, "precision": div(tp, tp + fp),
            "npv": div(tn, tn + fn), "alert_rate": (tp + fp) / len(y),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def summary_table(fold5, fwd, thr_f1, thr_acc) -> pd.DataFrame:
    rules = {"always 0 (never predict a move)": None,
             f"model, alert threshold {thr_f1:.3f} (max F1 on fold 5)": thr_f1,
             f"model, accuracy threshold {thr_acc:.3f} (max accuracy on fold 5)": thr_acc}
    sets = {"CV fold 5 (threshold chosen here)": fold5,
            "forward test, all assets": fwd,
            "forward test, without USD/TRY": fwd[fwd["asset"] != "USD/TRY"]}
    rows = []
    for sname, d in sets.items():
        y = d["y"].astype(int).to_numpy()
        for rname, t in rules.items():
            yhat = np.zeros(len(y), int) if t is None else (d["p"].to_numpy() >= t).astype(int)
            rows.append({"data": sname, "rule": rname, **scores(y, yhat)})
    return pd.DataFrame(rows)


def band_table(fwd) -> pd.DataFrame:
    """For each probability band: how many rows, the actual big-move rate, and how often the
    natural call for that band (calm below 0.10, alert otherwise) was right."""
    d = fwd.assign(band=pd.cut(fwd["p"], BANDS, right=False))
    t = d.groupby("band", observed=True).agg(n=("y", "size"), big_move_rate=("y", "mean")).reset_index()
    t["share_of_rows"] = t["n"] / len(d)
    t["band"] = t["band"].astype(str)
    # top 10% riskiest rows (ranking view, needs no threshold)
    top = fwd[fwd["p"] >= fwd["p"].quantile(0.9)]
    t = pd.concat([t, pd.DataFrame([{"band": "top 10% riskiest rows", "n": len(top),
                                     "big_move_rate": top["y"].mean(), "share_of_rows": len(top) / len(fwd)},
                                    {"band": "all rows", "n": len(fwd), "big_move_rate": fwd["y"].mean(),
                                     "share_of_rows": 1.0}])], ignore_index=True)
    t["no_move_rate"] = 1 - t["big_move_rate"]
    return t


def figure(curve5, fwd, thr_f1, thr_acc, out):
    """Left: accuracy vs threshold on fold 5 and on the forward test, with the always-0 levels.
    Right: forward-test confusion matrix at the accuracy threshold."""
    import matplotlib.pyplot as plt
    from src import plotstyle as ps
    ps.apply()
    y = fwd["y"].astype(int).to_numpy()
    p = fwd["p"].to_numpy()
    curve_f = [((p >= t).astype(int) == y).mean() for t in curve5["threshold"]]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1.6, 1]})
    a1.plot(curve5["threshold"], curve5["accuracy"], color=ps.BLUE, label="CV fold 5 (where the threshold is chosen)")
    a1.plot(curve5["threshold"], curve_f, color=ps.ORANGE, label="forward test (Jun-Dec 2026, unseen)")
    a1.axhline(1 - fwd["y"].mean(), color=ps.ORANGE, linestyle=":", linewidth=1, label="always 0, forward test")
    a1.axvline(thr_acc, color=ps.INK2, linestyle="--", linewidth=1, label=f"accuracy threshold {thr_acc:.3f}")
    a1.axvline(thr_f1, color=ps.INK2, linestyle="-.", linewidth=1, label=f"alert threshold {thr_f1:.3f}")
    a1.set_xlim(0, 0.6); a1.set_xlabel("decision threshold (predict 'big move' if p >= threshold)")
    a1.set_ylabel("accuracy"); a1.set_title("Accuracy vs decision threshold")
    a1.legend(fontsize=8, loc="lower right")
    cm = confusion_matrix(y, (p >= thr_acc).astype(int), labels=[0, 1])
    a2.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        a2.text(j, i, f"{v:,}", ha="center", va="center", color="white" if v > cm.max() / 2 else ps.INK, fontsize=12)
    a2.set_xticks([0, 1]); a2.set_xticklabels(["no big move", "big move"])
    a2.set_yticks([0, 1]); a2.set_yticklabels(["no big move", "big move"])
    a2.set_xlabel("predicted"); a2.set_ylabel("actual"); a2.grid(False)
    a2.set_title(f"Forward test at threshold {thr_acc:.3f}")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main():
    from src.train import best_f1_threshold
    res, figs = path("results_dir"), path("figures_dir")
    meta = json.loads((path("models_dir") / "metadata.json").read_text())
    fwd = pd.read_csv(res / "forward_test_predictions.csv", parse_dates=["Date"])

    # 1. fold-5 predictions + reproduction check of the saved F1 threshold
    fold5 = fold5_predictions(meta)
    fold5.to_csv(res / "cv_fold5_predictions.csv", index=False)
    thr_f1, _ = best_f1_threshold(fold5["y"], fold5["p"])
    print(f"fold 5: {fold5['Date'].min().date()} -> {fold5['Date'].max().date()}, {len(fold5):,} rows; "
          f"F1 threshold {thr_f1:.4f} (saved: {meta['threshold']:.4f})")
    thr_f1 = meta["threshold"]   # use the deployed alert threshold

    # 2. accuracy threshold chosen on fold 5 only
    thr_acc, acc5, curve5 = best_accuracy_threshold(fold5["y"].to_numpy(), fold5["p"].to_numpy())
    print(f"accuracy threshold (max accuracy on fold 5): {thr_acc:.3f}, fold-5 accuracy {acc5:.4f}")

    # 3. + 4. forward test
    s = summary_table(fold5, fwd, thr_f1, thr_acc)
    # bands for all assets and without USD/TRY (its 77% big-move rate dominates the top band)
    b = pd.concat([band_table(fwd).assign(data="forward test, all assets"),
                   band_table(fwd[fwd["asset"] != "USD/TRY"]).assign(data="forward test, without USD/TRY")],
                  ignore_index=True)
    s.round(4).to_csv(res / "accuracy_summary.csv", index=False)
    b.round(4).to_csv(res / "accuracy_by_band.csv", index=False)
    (res / "accuracy_threshold.json").write_text(json.dumps({
        "accuracy_threshold": thr_acc, "accuracy_threshold_source": "max accuracy on CV fold 5",
        "fold5_accuracy": acc5, "alert_threshold": thr_f1, "alert_threshold_source": meta["threshold_source"],
        "fold5_start": str(fold5["Date"].min().date()), "fold5_end": str(fold5["Date"].max().date())}, indent=2))
    figure(curve5, fwd, thr_f1, thr_acc, figs / "P12_accuracy.png")

    pd.set_option("display.width", 220)
    cols = ["data", "rule", "accuracy", "balanced_accuracy", "recall", "precision", "npv", "alert_rate"]
    print(s[cols].round(3).to_string(index=False))
    print(b.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
