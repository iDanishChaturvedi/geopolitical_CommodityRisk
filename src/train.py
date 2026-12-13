"""
src/train.py — modelling pipeline, cross-validation and evaluation (Phases 7-12).

Phases 7-11 are REPORTED in lifecycle order (encoding -> scaling -> selection
-> split -> imbalance) but IMPLEMENTED split-first: every step that learns
from data (imputer, scaler, correlation filter, mutual-information selector,
SMOTE) lives inside one imblearn Pipeline. cross-validation fits the whole
pipeline on the training fold only, so nothing is ever fitted on test rows.

Run:
  python -m src.train cv-check     # Phases 7-11: pipeline end-to-end + imbalance comparison
"""
import sys
import time

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, recall_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.config import CFG, path
from src.features import (CAT_FEATURES, CYCLIC_FEATURES, OWN_FEATURES, TENSION_FEATURES,
                          market_feature_names)

RS = CFG["random_state"]
NUMERIC_ALL = OWN_FEATURES + market_feature_names(None) + TENSION_FEATURES


# =====================================================================
# Data and the time design (PLAN.md section 3 / Phase 10)
# =====================================================================
def load_panel() -> pd.DataFrame:
    p = pd.read_csv(path("processed_dir") / "panel.csv", parse_dates=["Date"])
    p["dow"] = p["dow"].astype(str)
    return p.sort_values(["Date", "asset"]).reset_index(drop=True)


def split_periods(panel: pd.DataFrame):
    """Train+CV period and forward-test period.

    Train: up to provided_end (2026-05-11). Its last labels use prices up to
    2026-05-18 (5 days ahead), still before the forward test starts on
    2026-06-01, so no training label overlaps the forward-test period.
    """
    d = CFG["dates"]
    train = panel[panel["Date"] <= d["provided_end"]].reset_index(drop=True)
    test = panel[panel["Date"] >= d["forward_test_start"]].reset_index(drop=True)
    return train, test


def date_cv_splits(dates: pd.Series, n_splits: int = 5, test_days: int = 125,
                   gap: int = CFG["dates"]["purge_days"]):
    """TimeSeriesSplit on unique DATES, mapped back to row indices.

    * all assets of a date are in the same fold (no same-day leakage across assets)
    * test_days ≈ 6 months of trading days per fold: the 5 folds cover the
      last ~2.5 years and the last fold is ≈ Dec 2025 -> May 2026
    * gap = 5 trading dates between train and test, because a label looks
      5 days ahead (the last train labels would otherwise overlap test prices)
    """
    udates = np.sort(dates.unique())
    tss = TimeSeriesSplit(n_splits=n_splits, test_size=test_days, gap=gap)
    pos = pd.Series(np.arange(len(udates)), index=udates)
    row_pos = dates.map(pos).to_numpy()
    splits = []
    for tr_d, te_d in tss.split(udates):
        tr = np.where(np.isin(row_pos, tr_d))[0]
        te = np.where(np.isin(row_pos, te_d))[0]
        splits.append((tr, te))
    return splits


# =====================================================================
# Custom pipeline steps
# =====================================================================
def month_sin_cos(X):
    """Phase 7: month as a point on a circle, so December (12) is next to January (1)."""
    m = np.asarray(X, dtype=float).reshape(-1, 1)
    return np.hstack([np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)])


def month_names(transformer=None, input_features=None):
    """Output names of month_sin_cos (a named function, not a lambda, so the
    fitted pipeline can be saved with joblib)."""
    return np.array(["month_sin", "month_cos"])


class DropCorrelated(BaseEstimator, TransformerMixin):
    """Phase 9a: drop one column of every pair with |r| > threshold.

    Correlations are computed on the TRAINING data passed to fit(). Greedy:
    walk the columns in order and drop a column if it is highly correlated
    with one already kept (so the first-listed, more basic feature survives).
    """

    def __init__(self, threshold: float = 0.9):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        corr = X.corr().abs().fillna(0).to_numpy()
        keep = []
        for j in range(corr.shape[0]):
            if all(corr[j, k] <= self.threshold for k in keep):
                keep.append(j)
        self.keep_ = np.array(keep)
        self.columns_ = np.array(X.columns)
        self.dropped_ = [c for i, c in enumerate(self.columns_) if i not in set(keep)]
        return self

    def transform(self, X):
        return pd.DataFrame(X).iloc[:, self.keep_]

    def get_feature_names_out(self, input_features=None):
        return self.columns_[self.keep_]


def mi_subsample(X, y, n: int = 15000, random_state: int = RS):
    """Phase 9b scoring function: mutual information on a random subsample.

    Mutual information uses nearest neighbours and is slow on 70k rows; a
    15k-row sample of the TRAINING fold estimates it well and keeps CV fast.
    """
    X = np.asarray(X)
    y = np.asarray(y)
    rng = np.random.default_rng(random_state)
    idx = rng.choice(len(y), size=min(n, len(y)), replace=False)
    return mutual_info_classif(X[idx], y[idx], random_state=random_state)


# =====================================================================
# Pipeline builder (Phases 7, 8, 9, 11)
# =====================================================================
def make_model(name: str, imbalance: str, pos_weight: float = 1.0):
    """The classifier. imbalance='weight' -> class_weight / scale_pos_weight."""
    w = imbalance == "weight"
    if name == "logreg":
        # L1 = built-in feature selection (shrinks useless coefficients to 0)
        return LogisticRegression(penalty="l1", solver="liblinear", C=0.05, max_iter=2000,
                                  class_weight="balanced" if w else None, random_state=RS)
    if name == "rf":
        # Memory: a forest keeps every tree in RAM, and n_jobs=-1 builds one tree per CPU core
        # at the same time. Phase 12 tuning was killed twice for low memory on the 16 GB
        # laptop, so the forest uses 2 cores and each tree sees a 50% bootstrap sample of
        # rows (max_samples) -> smaller trees, little loss for a 300-tree average.
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=50, max_features="sqrt",
                                      max_samples=0.5,
                                      class_weight="balanced_subsample" if w else None,
                                      n_jobs=2, random_state=RS)
    if name == "xgb":
        return XGBClassifier(n_estimators=400, learning_rate=0.03, max_depth=4, subsample=0.8,
                             colsample_bytree=0.8, min_child_weight=20, tree_method="hist",
                             scale_pos_weight=pos_weight if w else 1.0, eval_metric="aucpr",
                             n_jobs=-1, random_state=RS)
    if name == "lgbm":
        return LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31,
                              min_child_samples=100, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, class_weight="balanced" if w else None,
                              verbose=-1, n_jobs=-1, random_state=RS)
    raise ValueError(name)


def build_pipeline(model: str = "lgbm", imbalance: str = "none",
                   numeric: list[str] | None = None, k_best="all",
                   pos_weight: float = 1.0) -> Pipeline:
    """Full pipeline: encode/scale -> drop correlated -> mutual info -> (SMOTE) -> model.

    numeric   : numeric feature list (the ablation removes the tension features)
    imbalance : 'none' | 'weight' | 'smote'   (Phase 11)
    k_best    : number of features kept by mutual information, or 'all'
    """
    numeric = numeric or NUMERIC_ALL
    pre = ColumnTransformer([
        # Phase 8: median imputation (NaN = outage / warm-up / FX volume) + standard scaling
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), numeric),
        # Phase 7: one-hot for nominal categories; unseen categories -> all zeros
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
        # Phase 7: cyclic month
        ("month", FunctionTransformer(month_sin_cos, feature_names_out=month_names), CYCLIC_FEATURES),
    ], verbose_feature_names_out=False)
    pre.set_output(transform="pandas")
    steps = [("pre", pre),
             ("drop_corr", DropCorrelated(0.9)),                          # Phase 9a
             ("select", SelectKBest(mi_subsample, k=k_best))]             # Phase 9b
    if imbalance == "smote":
        steps.append(("smote", SMOTE(random_state=RS)))                   # Phase 11, train folds only
    steps.append(("model", make_model(model, imbalance, pos_weight)))
    return Pipeline(steps)


def feature_columns(numeric=None):
    return (numeric or NUMERIC_ALL) + CAT_FEATURES + CYCLIC_FEATURES


# =====================================================================
# Cross-validation
# =====================================================================
def fold_metrics(y, p, threshold: float = 0.5) -> dict:
    yhat = (p >= threshold).astype(int)
    return {"pr_auc": average_precision_score(y, p), "brier": brier_score_loss(y, p),
            "f1": f1_score(y, yhat, zero_division=0), "recall": recall_score(y, yhat, zero_division=0),
            "pos_rate": float(np.mean(y))}


def cross_validate(pipe_fn, train: pd.DataFrame, splits, numeric=None) -> pd.DataFrame:
    """Fit a fresh pipeline on each training fold; score on its test fold."""
    cols = feature_columns(numeric)
    rows = []
    for i, (tr, te) in enumerate(splits):
        X_tr, y_tr = train.iloc[tr][cols], train.iloc[tr]["y"].astype(int)
        X_te, y_te = train.iloc[te][cols], train.iloc[te]["y"].astype(int)
        pipe = pipe_fn(y_tr)
        t0 = time.time()
        pipe.fit(X_tr, y_tr)
        p = pipe.predict_proba(X_te)[:, 1]
        m = fold_metrics(y_te, p)
        m.update(fold=i + 1, test_start=train.iloc[te]["Date"].min().date(),
                 test_end=train.iloc[te]["Date"].max().date(), n_train=len(tr), n_test=len(te),
                 fit_seconds=round(time.time() - t0, 1))
        rows.append(m)
    return pd.DataFrame(rows)


def cv_check():
    """Phases 7-11 done-check: pipeline runs end-to-end with CV on training data,
    and the three imbalance strategies are compared for every model."""
    panel = load_panel()
    train, test = split_periods(panel)
    splits = date_cv_splits(train["Date"])
    print(f"train rows {len(train):,} ({train['Date'].min().date()} -> {train['Date'].max().date()}), "
          f"forward-test rows {len(test):,} ({test['Date'].min().date()} -> {test['Date'].max().date()})")
    for i, (tr, te) in enumerate(splits):
        print(f"  fold {i + 1}: train -> {train.iloc[tr]['Date'].max().date()}  "
              f"test {train.iloc[te]['Date'].min().date()} -> {train.iloc[te]['Date'].max().date()}")

    # What the selection steps do on the first fold (reported for Phase 9)
    tr0 = splits[0][0]
    pipe = build_pipeline("logreg", "none")
    pipe.fit(train.iloc[tr0][feature_columns()], train.iloc[tr0]["y"].astype(int))
    dc = pipe.named_steps["drop_corr"]
    print(f"Phase 9 (fold 1): {len(dc.columns_)} encoded inputs; |r| > 0.9 filter dropped "
          f"{len(dc.dropped_)}: {dc.dropped_}")

    results = []
    for model in ["logreg", "rf", "xgb", "lgbm"]:
        for imb in ["none", "weight", "smote"]:
            def fn(y_tr, model=model, imb=imb):
                pw = float((y_tr == 0).sum() / (y_tr == 1).sum())
                return build_pipeline(model, imb, pos_weight=pw)
            t0 = time.time()
            cv = cross_validate(fn, train, splits)
            cv.insert(0, "imbalance", imb)
            cv.insert(0, "model", model)
            results.append(cv)
            print(f"  {model:7s} {imb:7s} PR-AUC {cv['pr_auc'].mean():.3f} ± {cv['pr_auc'].std():.3f}  "
                  f"Brier {cv['brier'].mean():.4f}  F1@0.5 {cv['f1'].mean():.3f}  "
                  f"({time.time() - t0:.0f}s)")
    res = pd.concat(results, ignore_index=True)
    out = path("results_dir") / "cv_imbalance_comparison.csv"
    res.to_csv(out, index=False)
    summary = (res.groupby(["model", "imbalance"])[["pr_auc", "brier", "f1", "recall"]]
               .mean().round(4).sort_values("pr_auc", ascending=False))
    print(summary.to_string())
    print("base rate per fold:", res.drop_duplicates("fold")[["fold", "pos_rate"]].round(3).values.tolist())
    print("saved", out)


# =====================================================================
# Phase 12 — model selection, evaluation, interpretation
# =====================================================================
from scipy.stats import loguniform, randint, uniform   # noqa: E402

# Tuning order: fastest / lightest first, random forest last. Every finished search is
# saved (tuning_<model>.csv) and reused on a re-run, so if the slow RF search is stopped
# the other models are not lost. The order does not affect which model is selected.
MODELS = ["logreg", "lgbm", "xgb", "rf"]
K_CHOICES = ["all", 80, 60, 40]
PARAM_SPACE = {
    "logreg": {"model__C": loguniform(0.003, 1.0), "select__k": K_CHOICES},
    # RF is the slowest model (~4 min per 5-fold fit): 200-300 trees keep the search affordable.
    # Unlimited depth (None) was removed: fully grown trees used too much memory on the laptop
    # (see make_model); depth 10/16 with min_samples_leaf >= 20 is already very flexible.
    "rf": {"model__n_estimators": [200, 300], "model__min_samples_leaf": [20, 50, 100, 200],
           "model__max_features": ["sqrt", 0.2, 0.35], "model__max_depth": [10, 16],
           "select__k": K_CHOICES},
    "xgb": {"model__n_estimators": randint(150, 800), "model__learning_rate": loguniform(0.01, 0.15),
            "model__max_depth": [2, 3, 4, 5, 6], "model__min_child_weight": [5, 20, 50, 100, 200],
            "model__subsample": uniform(0.6, 0.4), "model__colsample_bytree": uniform(0.4, 0.5),
            "model__reg_lambda": loguniform(0.1, 20), "select__k": K_CHOICES},
    "lgbm": {"model__n_estimators": randint(150, 800), "model__learning_rate": loguniform(0.01, 0.15),
             "model__num_leaves": [7, 15, 31, 63], "model__min_child_samples": [50, 100, 200, 400, 800],
             "model__subsample": uniform(0.6, 0.4), "model__colsample_bytree": uniform(0.4, 0.5),
             "model__reg_lambda": loguniform(0.1, 20), "select__k": K_CHOICES},
}


def chosen_imbalance() -> dict:
    """Per model, the imbalance strategy with the best mean CV PR-AUC (Phase 11
    results). Within 0.002 of the best, prefer 'none': reweighting and SMOTE
    distort predicted probabilities (worse Brier) for no ranking gain."""
    res = pd.read_csv(path("results_dir") / "cv_imbalance_comparison.csv")
    m = res.groupby(["model", "imbalance"])["pr_auc"].mean().reset_index()
    out = {}
    for model, g in m.groupby("model"):
        best = g["pr_auc"].max()
        near = g[g["pr_auc"] >= best - 0.002]
        out[model] = "none" if "none" in near["imbalance"].values else g.loc[g["pr_auc"].idxmax(), "imbalance"]
    return out


def baseline_scores(df: pd.DataFrame) -> dict:
    """Two baselines (PLAN.md Phase 12), scored like a model.

    always-0    : predicts probability 0 for every row (PR-AUC = positive rate)
    vol-regime  : rule 'big move if vol_20 / vol_60 > 1.2'; its continuous score
                  for PR-AUC is the vol ratio itself, the rule gives F1/recall
    """
    y = df["y"].astype(int).to_numpy()
    vr = df["vol_ratio"].fillna(df["vol_ratio"].median()).to_numpy()
    rule = (vr > 1.2).astype(int)
    return {
        "always_0": {"pr_auc": average_precision_score(y, np.zeros(len(y))), "brier": brier_score_loss(y, np.zeros(len(y))),
                     "f1": 0.0, "recall": 0.0},
        "vol_regime": {"pr_auc": average_precision_score(y, vr), "brier": np.nan,
                       "f1": f1_score(y, rule), "recall": recall_score(y, rule)},
    }


def _parse_param(v):
    """A tuned value read back from tuning_<model>.csv (CSV stores everything as
    text/number): 'all' stays text, '40' -> 40, '0.2' -> 0.2, 'sqrt' stays text,
    an empty cell (NaN) -> None, numpy numbers -> plain Python numbers."""
    if isinstance(v, str):
        for cast in (int, float):
            try:
                return cast(v)
            except ValueError:
                pass
        return v
    if pd.isna(v):
        return None
    return v.item() if hasattr(v, "item") else v


def data_fingerprint(train: pd.DataFrame, n_iter: int, model: str) -> dict:
    """What a saved search depends on: the training rows, the labels, the search size
    and the model's search space. A saved search is reused only if all of them match."""
    return {"rows": int(len(train)), "start": str(train["Date"].min().date()),
            "end": str(train["Date"].max().date()), "positives": int(train["y"].sum()),
            "feature_sum": round(float(train[OWN_FEATURES].sum().sum()), 3),
            "n_iter": int(n_iter), "space": str(sorted(PARAM_SPACE[model]))}


def tune(train, splits, n_iter: int, models=MODELS, resume: bool = True) -> pd.DataFrame:
    """RandomizedSearchCV per model on the date-based CV folds, scored on PR-AUC.

    resume=True: a model whose tuning_<model>.csv was saved for EXACTLY the same
    training data and search (fingerprint in tuning_<model>.json) is not searched
    again; its saved results are read back. The search is deterministic
    (random_state), so this gives the same result as re-running it, and a run
    stopped part-way (e.g. low memory) does not lose finished models. After new
    data is downloaded the fingerprint differs and the search runs again.
    """
    import json
    from sklearn.model_selection import RandomizedSearchCV

    imb = chosen_imbalance()
    y = train["y"].astype(int)
    first_tr = splits[0][0]                       # data before the first test fold
    pos_w = float((y.iloc[first_tr] == 0).sum() / (y.iloc[first_tr] == 1).sum())
    rows = []
    for model in models:
        t0 = time.time()
        out = path("results_dir") / f"tuning_{model}.csv"
        fp_file = out.with_suffix(".json")
        fp = data_fingerprint(train, n_iter, model)
        saved_fp = json.loads(fp_file.read_text()) if fp_file.exists() else None
        if resume and out.exists() and saved_fp == fp:
            cvr = pd.read_csv(out)
            print(f"  {model:7s} reusing saved search {out.name} (same data, {n_iter} candidates)")
        else:
            search = RandomizedSearchCV(build_pipeline(model, imb[model], pos_weight=pos_w),
                                        PARAM_SPACE[model], n_iter=n_iter, scoring="average_precision",
                                        cv=splits, refit=False, random_state=RS, n_jobs=1, error_score="raise",
                                        verbose=3)    # one log line per fit: progress + time per fit
            search.fit(train[feature_columns()], y)
            cvr = pd.DataFrame(search.cv_results_)
            cvr.to_csv(out, index=False)
            fp_file.write_text(json.dumps(fp, indent=2))
        best = cvr.loc[cvr["rank_test_score"].idxmin()]
        fold_scores = [best[f"split{i}_test_score"] for i in range(len(splits))]
        rows.append({"model": model, "imbalance": imb[model], "cv_pr_auc": best["mean_test_score"],
                     "cv_pr_auc_std": best["std_test_score"], "fold_scores": fold_scores,
                     "params": {k.replace("param_", ""): _parse_param(v)
                                for k, v in best.items() if k.startswith("param_")},
                     "minutes": round((time.time() - t0) / 60, 1)})
        print(f"  {model:7s} ({imb[model]}) best CV PR-AUC {best['mean_test_score']:.4f} ± "
              f"{best['std_test_score']:.4f}  [{rows[-1]['minutes']} min]  {rows[-1]['params']}")
    return pd.DataFrame(rows)


def configured_pipeline(row, pos_weight, numeric=None):
    """Pipeline with the tuned settings of `row` (used for refits and ablations).
    If k (features kept by mutual information) exceeds the inputs available,
    SelectKBest keeps them all."""
    pipe = build_pipeline(row["model"], row["imbalance"], numeric=numeric, pos_weight=pos_weight)
    pipe.set_params(**dict(row["params"]))
    return pipe


def transform_inputs(pipe, X):
    """X -> the exact matrix the final model sees (pre -> drop_corr -> select),
    with feature names. SMOTE is skipped: it only acts during fit."""
    steps = pipe.named_steps
    Xt = steps["select"].transform(steps["drop_corr"].transform(steps["pre"].transform(X)))
    names = steps["select"].get_feature_names_out()
    return pd.DataFrame(np.asarray(Xt), columns=list(names), index=X.index)


def best_f1_threshold(y, p):
    """Threshold maximising F1 (chosen on the last CV fold only)."""
    from sklearn.metrics import precision_recall_curve
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    i = int(np.nanargmax(f1[:-1]))
    return float(thr[i]), float(f1[i])


def evaluate_forward(test, p, threshold) -> dict:
    """All forward-test metrics: overall, per category, per asset."""
    y = test["y"].astype(int).to_numpy()
    overall = fold_metrics(y, p, threshold)
    overall["n"] = len(y)
    per = []
    for level in ["category", "asset"]:
        for key, g in test.assign(p=p).groupby(level):
            yy = g["y"].astype(int)
            if yy.nunique() < 2:
                continue
            m = fold_metrics(yy, g["p"].to_numpy(), threshold)
            m.update(level=level, group=key, n=len(g),
                     lift=m["pr_auc"] / max(m["pos_rate"], 1e-9))
            per.append(m)
    return overall, pd.DataFrame(per)


def evaluation_plots(test, p, threshold, base_p, fig_dir):
    """Confusion matrix, calibration, PR curves vs baselines, probability timeline."""
    import matplotlib.pyplot as plt
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import confusion_matrix, precision_recall_curve
    from src import plotstyle as ps
    ps.apply()
    y = test["y"].astype(int).to_numpy()

    # confusion matrix
    cm = confusion_matrix(y, (p >= threshold).astype(int))
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center", color="white" if v > cm.max() / 2 else ps.INK, fontsize=12)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["no big move", "big move"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["no big move", "big move"])
    ax.set_xlabel("predicted"); ax.set_ylabel("actual"); ax.grid(False)
    ax.set_title(f"Forward test confusion matrix (threshold {threshold:.2f})")
    fig.savefig(fig_dir / "P12_confusion_matrix.png"); plt.close(fig)

    # calibration (reliability) plot
    frac, mean_p = calibration_curve(y, p, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 0.6], [0, 0.6], color=ps.INK2, linewidth=1, linestyle="--", label="perfect calibration")
    ax.plot(mean_p, frac, marker="o", markersize=8, color=ps.BLUE, label="model (10 quantile bins)")
    ax.set_xlabel("mean predicted probability"); ax.set_ylabel("observed big-move rate")
    ax.set_title("Forward test calibration"); ax.legend(loc="upper left")
    fig.savefig(fig_dir / "P12_calibration.png"); plt.close(fig)

    # PR curves: model vs vol-regime baseline vs always-0 (horizontal line at base rate)
    fig, ax = plt.subplots(figsize=(6, 5))
    for score, color, lab in [(p, ps.BLUE, "model"), (base_p, ps.ORANGE, "vol-regime baseline (vol ratio)")]:
        pr, rc, _ = precision_recall_curve(y, score)
        ax.plot(rc, pr, color=color, label=f"{lab}: PR-AUC {average_precision_score(y, score):.3f}")
    ax.axhline(y.mean(), color=ps.INK2, linestyle="--", linewidth=1, label=f"always-0 / random: {y.mean():.3f}")
    ax.set_xlabel("recall"); ax.set_ylabel("precision"); ax.set_ylim(0, 1)
    ax.set_title("Forward test precision-recall"); ax.legend(loc="upper right", fontsize=8)
    fig.savefig(fig_dir / "P12_pr_curves.png"); plt.close(fig)

    # timeline: daily mean predicted probability vs daily share of actual big moves
    t = test.assign(p=p).groupby("Date").agg(p=("p", "mean"), y=("y", "mean"))
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar(t.index, t["y"], width=1.0, color=ps.SEQ[1], label="share of assets with an actual big move")
    ax.plot(t.index, t["p"], color=ps.BLUE, label="mean predicted probability")
    ax.set_ylabel("share / probability"); ax.set_title("Forward test: predicted risk vs what happened (all assets)")
    ax.legend(loc="upper left")
    fig.savefig(fig_dir / "P12_timeline_all_assets.png"); plt.close(fig)
    fig, axes = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True)
    for ax, a in zip(axes, ["Crude Oil (Brent)", "Gold", "USD/ILS"]):
        g = test.assign(p=p)[test["asset"] == a]
        hits = g[g["y"] == 1]
        ax.plot(g["Date"], g["p"], color=ps.BLUE, linewidth=1.5, label="predicted probability")
        ax.scatter(hits["Date"], np.full(len(hits), 0.02), marker="|", s=120, color=ps.ORANGE, label="actual big move")
        ax.axhline(threshold, color=ps.INK2, linestyle="--", linewidth=1, label="decision threshold")
        ax.set_title(a); ax.set_ylim(0, max(0.6, g["p"].max() + 0.05))
    axes[0].legend(loc="upper left", fontsize=8, ncol=3)
    fig.tight_layout(); fig.savefig(fig_dir / "P12_timeline_assets.png"); plt.close(fig)


def shap_analysis(pipe, X, meta_cols, fig_dir, res_dir, n=3000):
    """SHAP on the fitted tree model: summary plot + mean |SHAP| by feature group and category."""
    import matplotlib.pyplot as plt
    import shap
    from src import plotstyle as ps
    ps.apply()
    Xs = X.sample(min(n, len(X)), random_state=RS)
    meta = meta_cols.loc[Xs.index]
    Xt = transform_inputs(pipe, Xs)
    model = pipe.named_steps["model"]
    if isinstance(model, LogisticRegression):
        explainer = shap.LinearExplainer(model, Xt)
    else:
        explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(Xt)
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    shap.summary_plot(sv, Xt, show=False, max_display=20)
    plt.title("SHAP summary (forward test sample)"); plt.savefig(fig_dir / "P12_shap_summary.png"); plt.close()

    def group(f):
        if f.startswith(("t_", "gpr_")): return "tension"
        if f.startswith("mkt_"): return "market context"
        if f.startswith(("asset_", "category_", "dow_", "month_")): return "categorical"
        return "own asset"
    imp = pd.DataFrame(np.abs(sv), columns=Xt.columns, index=Xt.index)
    by_feat = imp.mean().sort_values(ascending=False).rename("mean_abs_shap").reset_index().rename(columns={"index": "feature"})
    by_feat["group"] = by_feat["feature"].map(group)
    by_feat.to_csv(res_dir / "shap_by_feature.csv", index=False)
    grp = imp.T.groupby(imp.columns.map(group)).sum().T            # per-row group totals
    grp["category"] = meta["category"].values
    by_cat = grp.groupby("category").mean()
    by_cat["tension_share"] = by_cat["tension"] / by_cat.sum(axis=1)   # share of total |SHAP|
    by_cat.to_csv(res_dir / "shap_by_category_group.csv")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    groups = ["own asset", "market context", "tension", "categorical"]
    colors = [ps.BLUE, ps.AQUA, ps.ORANGE, "#9c9c9c"]
    left = np.zeros(len(by_cat))
    for gname, c in zip(groups, colors):
        if gname not in by_cat: continue
        vals = by_cat[gname].to_numpy()
        ax.barh(by_cat.index, vals, left=left, color=c, label=gname, edgecolor="white", linewidth=2)
        left += vals
    ax.set_xlabel("mean |SHAP| per prediction (log-odds)"); ax.grid(axis="y", visible=False)
    ax.set_title("What drives the predictions, by asset category"); ax.legend(loc="lower right", fontsize=8)
    fig.savefig(fig_dir / "P12_shap_by_category.png"); plt.close(fig)
    return by_feat, by_cat


def group_permutation(pipe, test, cols, n_repeats=5):
    """Permutation importance by FEATURE GROUP on the forward test: shuffle all
    features of a group together (rows permuted jointly, so the group's internal
    structure is kept) and measure the PR-AUC drop."""
    y = test["y"].astype(int).to_numpy()
    base = average_precision_score(y, pipe.predict_proba(test[cols])[:, 1])
    groups = {"own asset": OWN_FEATURES, "market context": market_feature_names(None),
              "tension": TENSION_FEATURES, "categorical": CAT_FEATURES + CYCLIC_FEATURES}
    rng = np.random.default_rng(RS)
    rows = []
    for g, feats in groups.items():
        drops = []
        for _ in range(n_repeats):
            X = test[cols].copy()
            X[feats] = X[feats].iloc[rng.permutation(len(X))].to_numpy()
            drops.append(base - average_precision_score(y, pipe.predict_proba(X)[:, 1]))
        rows.append({"group": g, "pr_auc_drop_mean": np.mean(drops), "pr_auc_drop_std": np.std(drops)})
    return base, pd.DataFrame(rows)


def ablation_hand_labels(train, best_row, pos_w):
    """Ablation (b): Jan 2024 - May 2026 only, where the provided CSV's hand-made
    Tension_Level exists. Same model; three variants trained and tested by
    walk-forward inside that window: no tension / GDELT+GPR tension / hand label.
    Caveat: the hand labels were assigned in hindsight on calendar boundaries,
    so they have look-ahead built in; GDELT is measured in real time."""
    w = train[(train["Date"] >= CFG["dates"]["provided_start"])].reset_index(drop=True)
    w = w[w["hand_tension"].notna()].reset_index(drop=True)
    splits = date_cv_splits(w["Date"], n_splits=3, test_days=120)
    no_t = OWN_FEATURES + market_feature_names(None)
    variants = {"no tension": no_t, "GDELT + GPR tension": no_t + TENSION_FEATURES,
                "hand label (Tension_Level)": no_t + ["hand_tension"]}
    rows = []
    for name, num in variants.items():
        cv = cross_validate(lambda y_tr, num=num: configured_pipeline(best_row, pos_w, numeric=num),
                            w, splits, numeric=num)
        rows.append({"variant": name, "pr_auc_mean": cv["pr_auc"].mean(), "pr_auc_std": cv["pr_auc"].std(),
                     "brier_mean": cv["brier"].mean(), "folds": cv["pr_auc"].round(4).tolist(),
                     "pos_rate": cv["pos_rate"].mean()})
    return pd.DataFrame(rows), splits, w


def run_phase12(n_iter: int = 12):
    import json
    import joblib
    import sklearn

    res_dir, fig_dir, mdl_dir = path("results_dir"), path("figures_dir"), path("models_dir")
    mdl_dir.mkdir(parents=True, exist_ok=True)
    panel = load_panel()
    train, test = split_periods(panel)
    splits = date_cv_splits(train["Date"])
    cols = feature_columns()
    y_tr = train["y"].astype(int)
    pos_w = float((y_tr.iloc[splits[0][0]] == 0).sum() / (y_tr.iloc[splits[0][0]] == 1).sum())

    # 1. tuning (RandomizedSearchCV + date-based time-series CV)
    print(f"1. tuning ({n_iter} candidates x {len(splits)} folds per model)")
    tuned = tune(train, splits, n_iter)
    best_row = tuned.loc[tuned["cv_pr_auc"].idxmax()]
    print(f"   best model: {best_row['model']} ({best_row['imbalance']})")

    # 2. baselines on the same CV folds
    base_cv = []
    for i, (_, te) in enumerate(splits):
        for name, m in baseline_scores(train.iloc[te]).items():
            base_cv.append({"model": f"baseline: {name}", "fold": i + 1, **m})
    base_cv = pd.DataFrame(base_cv)
    cv_table = pd.concat([
        tuned[["model", "imbalance", "cv_pr_auc", "cv_pr_auc_std"]],
        base_cv.groupby("model")["pr_auc"].agg(cv_pr_auc="mean", cv_pr_auc_std="std").reset_index()
        .assign(imbalance="-")], ignore_index=True).sort_values("cv_pr_auc", ascending=False)
    cv_table.to_csv(res_dir / "cv_model_comparison.csv", index=False)
    tuned.to_json(res_dir / "tuning_best.json", orient="records", indent=2, default_handler=str)
    print(cv_table.round(4).to_string(index=False))

    # 3. decision threshold on the last CV fold
    tr5, te5 = splits[-1]
    pipe5 = configured_pipeline(best_row, pos_w)
    pipe5.fit(train.iloc[tr5][cols], y_tr.iloc[tr5])
    p5 = pipe5.predict_proba(train.iloc[te5][cols])[:, 1]
    threshold, f1_5 = best_f1_threshold(y_tr.iloc[te5], p5)
    print(f"3. threshold (max F1 on fold 5, {train.iloc[te5]['Date'].min().date()} -> "
          f"{train.iloc[te5]['Date'].max().date()}): {threshold:.3f}, F1 {f1_5:.3f}")

    # 4. refit on ALL training data, forward test ONCE
    pipe = configured_pipeline(best_row, pos_w)
    pipe.fit(train[cols], y_tr)
    p = pipe.predict_proba(test[cols])[:, 1]
    overall, per = evaluate_forward(test, p, threshold)
    base_fwd = baseline_scores(test)
    fwd_table = pd.DataFrame([{"model": f"{best_row['model']} ({best_row['imbalance']})", **overall}] +
                             [{"model": f"baseline: {k}", **v} for k, v in base_fwd.items()])
    # the other tuned models on the forward test too (reported, NOT used for selection)
    for _, r in tuned.iterrows():
        if r["model"] == best_row["model"]:
            continue
        pp = configured_pipeline(r, pos_w).fit(train[cols], y_tr).predict_proba(test[cols])[:, 1]
        m = fold_metrics(test["y"].astype(int), pp, threshold)
        # F1/recall depend on a threshold, and the threshold was chosen for the
        # SELECTED model only; for the others only threshold-free metrics are comparable.
        m["f1"] = m["recall"] = np.nan
        fwd_table.loc[len(fwd_table)] = {"model": f"{r['model']} ({r['imbalance']}) [not selected]",
                                         **m, "n": len(test)}
    fwd_table.to_csv(res_dir / "forward_test_metrics.csv", index=False)
    per.to_csv(res_dir / "forward_test_by_group.csv", index=False)
    test.assign(p=p, pred=(p >= threshold).astype(int))[
        ["Date", "asset", "category", "y", "fwd_ret", "threshold", "p", "pred"]].rename(
        columns={"threshold": "move_threshold"}).to_csv(res_dir / "forward_test_predictions.csv", index=False)
    print("4. forward test"); print(fwd_table.round(4).to_string(index=False))
    evaluation_plots(test, p, threshold, test["vol_ratio"].fillna(test["vol_ratio"].median()).to_numpy(), fig_dir)

    # 5. ablation (a): with vs without tension features (same model and settings)
    no_t = OWN_FEATURES + market_feature_names(None)
    cv_not = cross_validate(lambda y, num=no_t: configured_pipeline(best_row, pos_w, numeric=num), train, splits, numeric=no_t)
    cv_with = cross_validate(lambda y: configured_pipeline(best_row, pos_w), train, splits)
    pipe_not = configured_pipeline(best_row, pos_w, numeric=no_t).fit(train[feature_columns(no_t)], y_tr)
    p_not = pipe_not.predict_proba(test[feature_columns(no_t)])[:, 1]
    abl_a = pd.DataFrame([
        {"variant": "with tension", "cv_pr_auc": cv_with["pr_auc"].mean(), "cv_folds": cv_with["pr_auc"].round(4).tolist(),
         "fwd_pr_auc": overall["pr_auc"], "fwd_brier": overall["brier"]},
        {"variant": "without tension", "cv_pr_auc": cv_not["pr_auc"].mean(), "cv_folds": cv_not["pr_auc"].round(4).tolist(),
         "fwd_pr_auc": average_precision_score(test["y"].astype(int), p_not),
         "fwd_brier": brier_score_loss(test["y"].astype(int), p_not)}])
    # paired bootstrap on the forward test (resampling whole DATES, since assets of a day are correlated)
    rng = np.random.default_rng(RS)
    dates = test["Date"].to_numpy(); ud = np.unique(dates)
    by_date = {d: np.where(dates == d)[0] for d in ud}
    yv = test["y"].astype(int).to_numpy(); diffs = []
    for _ in range(1000):
        idx = np.concatenate([by_date[d] for d in rng.choice(ud, len(ud), replace=True)])
        diffs.append(average_precision_score(yv[idx], p[idx]) - average_precision_score(yv[idx], p_not[idx]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    abl_a["fwd_diff_ci95"] = [f"[{lo:.4f}, {hi:.4f}]", ""]
    abl_a.to_csv(res_dir / "ablation_tension.csv", index=False)
    print("5a. ablation tension"); print(abl_a.round(4).to_string(index=False))

    # ablation (b): GDELT tension vs the provided CSV's hand labels (2024-01 .. 2026-05)
    abl_b, _, _ = ablation_hand_labels(train, best_row, pos_w)
    abl_b.to_csv(res_dir / "ablation_hand_labels.csv", index=False)
    print("5b. ablation hand labels"); print(abl_b.round(4).to_string(index=False))

    # 6. interpretation: SHAP + group permutation importance (forward test)
    by_feat, by_cat = shap_analysis(pipe, test[cols], test[["category"]], fig_dir, res_dir)
    base_ap, perm = group_permutation(pipe, test, cols)
    perm.to_csv(res_dir / "permutation_importance_groups.csv", index=False)
    print("6. top SHAP features"); print(by_feat.head(15).round(4).to_string(index=False))
    print("   SHAP by category/group"); print(by_cat.round(4).to_string())
    print("   group permutation (PR-AUC drop)"); print(perm.round(4).to_string(index=False))

    # 7. save: evaluation model (train only) + production model (refit on ALL labelled data)
    joblib.dump(pipe, mdl_dir / "pipeline_eval.joblib")
    full = pd.concat([train, test], ignore_index=True)
    prod = configured_pipeline(best_row, pos_w).fit(full[cols], full["y"].astype(int))
    joblib.dump(prod, mdl_dir / "pipeline.joblib")
    sel = prod.named_steps["select"].get_feature_names_out().tolist()
    meta = {
        "created": pd.Timestamp.now().isoformat(timespec="seconds"),
        "model": best_row["model"], "imbalance": best_row["imbalance"], "params": best_row["params"],
        "threshold": threshold, "threshold_source": "max F1 on CV fold 5",
        "input_columns": cols, "selected_model_inputs": sel,
        "dropped_correlated": prod.named_steps["drop_corr"].dropped_,
        "dates": {"train_start": str(train["Date"].min().date()), "train_end": str(train["Date"].max().date()),
                  "forward_test_start": str(test["Date"].min().date()), "forward_test_end": str(test["Date"].max().date()),
                  "production_refit_end": str(full["Date"].max().date())},
        "scores": {"cv_pr_auc": best_row["cv_pr_auc"], "cv_pr_auc_std": best_row["cv_pr_auc_std"],
                   "forward_test": overall,
                   "baselines_forward_test": base_fwd},
        "base_rates": full.groupby("asset")["y"].mean().round(4).to_dict(),
        "versions": {"sklearn": sklearn.__version__, "python": sys.version.split()[0]},
        "files": {"eval_model": "models/pipeline_eval.joblib (train only; forward-test track record)",
                  "production_model": "models/pipeline.joblib (train + forward test; live predictions)"},
    }
    (mdl_dir / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))
    print("7. saved models/pipeline.joblib, models/pipeline_eval.joblib, models/metadata.json")


if __name__ == "__main__":
    # Call the functions through the IMPORTED module `src.train`, not this
    # `__main__` copy. Reason: joblib/pickle stores custom pipeline pieces
    # (month_sin_cos, DropCorrelated, mi_subsample...) by module name. Run as
    # `python -m src.train`, they would be saved as `__main__.month_sin_cos`,
    # and the app (whose __main__ is streamlit_app.py) could not load the model.
    from src import train as _train
    cmd = sys.argv[1] if len(sys.argv) > 1 else "cv-check"
    if cmd == "cv-check":
        _train.cv_check()
    elif cmd == "phase12":
        _train.run_phase12(int(sys.argv[2]) if len(sys.argv) > 2 else 12)
