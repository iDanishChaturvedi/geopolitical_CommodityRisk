# Geopolitical Tension → Commodity Big-Move Risk Predictor

MSc Data Science mini project. Full execution plan: [`PLAN.md`](PLAN.md).

## Problem statement

When Iran–USA–Israel tension escalates, commodity and currency markets can make
large, sudden moves: oil through Strait of Hormuz risk, gold as a safe haven,
defense stocks, and importer currencies such as INR and PKR. Importers, traders
and policy analysts need an **early-warning risk signal**.

**Goal:** for each of 30 commodities/currencies, predict the **probability of a
big move in the next 5 trading days**, using cross-asset market behaviour plus a
measured geopolitical-tension score, and show it live in a GUI.

## Target

One row = one asset on one trading day (panel / long format).

```
y_t = 1   if |log(C_{t+5} / C_t)| > 1.5 × σ_t × √5      else 0
σ_t = std of the last 20 daily log returns (known at day t)
```

The threshold is **volatility-scaled**, so a "big move" means the same thing for
gold, natural gas and EUR/USD. Formula: `make_target()` in `src/features.py`;
parameters in `config.yaml`.

**Positive rate check (Phase 1, Yahoo 2015 → Dec 2026, `src/target_check.py`):**

| Multiplier | Pooled positive rate | Target assets outside 8–25% |
|---|---|---|
| 1.25 | 21.8% | 2 (USD/TRY 31.7%) |
| **1.50 (chosen)** | **15.3%** | **1 (USD/PKR 6.4%)** |
| 1.75 | 10.7% | 1 |

The classes are imbalanced (about 15% positives). USD/PKR is a managed currency
with a naturally low rate; it stays a target and is reported separately. The
pegged USD/SAR and USD/AED (about 2%) are **features only**, not targets.
Per-asset rates: `reports/results/target_positive_rate.csv`.

## Metrics

- **PR-AUC**: primary metric, suited to imbalanced classes
- **F1 and recall on class 1**: at a threshold chosen on the last CV fold
- **Brier score**: quality of the predicted probabilities

Accuracy is **not** used: predicting "no big move" every day already scores about 85%.

**Success means** beating both baselines (always-0 and a volatility-regime rule)
on the **forward test (June 2026 → today)**. It also means answering, with an
ablation, whether the tension score adds predictive value.

## Data

The provided `data/iran_usa_commodity_prices.csv` (494,325 rows) contains only
**19,773 genuine observations**. The rest are 25 synthetic per-country copies;
see the audit in Phase 2. It is reduced to those rows and then extended with
Yahoo Finance history from 2015.

## Setup

Windows, Python 3.11. Anaconda was not usable on this machine, so the `mini`
environment is a standard venv in `.venv/`:

```
python -m venv .venv --prompt mini
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name mini --display-name "Python 3 (mini)"
```

## How to run

```
python run_pipeline.py                  # Phases 3-12: download, clean, features, CV, train, evaluate (~2.5 h)
python -m src.train phase12 10          # Phase 12 only (reuses a saved search only if the training data is unchanged)
python run_pipeline.py --skip-download  # same, reusing data/raw/
streamlit run app/streamlit_app.py      # the GUI
python -m nbconvert --to notebook --execute --inplace notebooks/0X_*.ipynb   # re-run a notebook
```

The GDELT download (Phase 3) uses the Google Cloud SDK (`bq`) in the BigQuery
**sandbox** (no billing). If `bq` complains about Python, set
`CLOUDSDK_PYTHON` to a Python executable. The app does **not** need BigQuery:
recent GDELT days are rebuilt from GDELT's public 15-minute event files, which
give the same numbers as BigQuery (checked for 2026-12-01).

## Project layout

| Path | What |
|---|---|
| `config.yaml`, `src/config.py` | dates, tickers, target: the single source of truth |
| `src/data.py` | Yahoo download (Phase 3), cleaning Steps A–C (Phase 4) |
| `src/tension.py`, `src/sql/` | GDELT BigQuery queries, GPR, live GDELT files, daily tension |
| `src/features.py` | **all** target and feature formulas (training and app) |
| `src/train.py` | pipeline, CV, imbalance comparison, tuning, forward test, ablations, SHAP |
| `src/predict.py` | live inference for the app (reuses the training code) |
| `app/streamlit_app.py` | GUI: Live risk, Why, Tension & news, Track record, About |
| `notebooks/01-05` | report notebooks, one per stage |
| `reports/figures`, `reports/results` | figures with insights, metric tables |

## Results (Phase 12, `notebooks/05_modelling.ipynb`)

**Cross-validation** (5 time-series folds on dates, 2015 → 2026-05-11, PR-AUC, mean ± std):

| Model (imbalance handling) | CV PR-AUC |
|---|---|
| **XGBoost (none) — selected** | **0.2500 ± 0.0375** |
| LightGBM (class weights) | 0.2486 ± 0.0392 |
| Logistic regression L1 (none) | 0.2480 ± 0.0374 |
| Random forest (class weights) | 0.2474 ± 0.0380 |
| Baseline: always-0 (= positive rate) | 0.1501 |
| Baseline: volatility-regime rule | 0.1152 |

**Forward test** (2026-06-01 → 2026-12-03, 3,900 rows, run once; threshold 0.124 chosen on CV fold 5):

| | PR-AUC | Brier | F1 | Recall |
|---|---|---|---|---|
| **XGBoost** | **0.420** | **0.131** | 0.356 | 0.830 |
| Always-0 | 0.178 | 0.178 | 0 | 0 |
| Volatility-regime rule | 0.127 | — | 0.056 | 0.049 |

**Caution — USD/TRY inflates the pooled 0.420.** In 2026 the lira depreciated steadily, so
USD/TRY had a big move in 77% of forward-test weeks (23% in training); the model ranks it
correctly, and one very-high-base-rate asset lifts a pooled PR-AUC. **Without USD/TRY: PR-AUC
0.244 vs base rate 0.157 (1.55× random)**, in line with CV (1.67×). The model beats random on
28 of 30 assets (median per-asset lift 1.55×): a modest but consistent edge.

Best categories: currencies (lift 3.2×; 1.65× without USD/TRY, still the best, helped by managed
currencies with flat spells then jumps) and agriculture (1.9×); weakest: industrial metals (1.2×;
only 2 assets and ≈30 big moves). Driven by the asset's own volatility (`vol_ratio`, `vol_20`).

**Research question — does the tension score add predictive value?** No detectable value.
Ablation (a): CV PR-AUC 0.2500 with tension vs 0.2523 without; forward test 0.4196 vs 0.4185,
95% bootstrap CI of the difference [−0.004, +0.006] includes 0; shuffling the tension
features does not lower PR-AUC. Ablation (b), Jan 2024 – May 2026: GDELT + GPR tension 0.240
vs no tension 0.230 vs the provided CSV's hand-made `Tension_Level` 0.227 (3 folds; suggestive,
not significant). Full tables: `reports/results/`, figures `reports/figures/P12_*.png`.

**Track record vs real news events** (`src/event_check.py`, events with sources in
`data/raw/events_forward_2026.csv`): around the June–December 2026 escalations, war-sensitive assets
(oil, heating oil, gold, USD/ILS, defense ETF) had a big move in 21.4% of windows containing an
escalation vs 16.5% otherwise, but the model did not anticipate them: for 9 of the 10 asset-event
big moves its prediction the day before was below the asset's base rate. Example: the truce collapse
on 8 July 2026 (Brent +14%, heating oil +22% in 5 days). The GDELT country-pair measure also missed
the late-November Hormuz shipping fighting. Figure: `reports/figures/P12_forward_events.png`.

**Alert accuracy per asset** (`src/alert_check.py`, forward test, alert = probability ≥ 0.124;
a big move = a 5-day "volatility jump" larger than 1.5× the asset's normal 5-day volatility, from real
prices). Average over the 30 assets, against a random alerter that fires on the same share of days:

| | Model | Random alerter |
|---|---|---|
| Big moves caught (an alert the day before) | **77%** | 65% |
| Calm calls right (no alert, no big move) | **93%** | 82% |
| Alerts followed by a big move | 22% | 18% |
| Ranking: big-move day scored above a calm day | **65%** | 50% |
| Accuracy (all calls) | 47% | — |

Without USD/TRY: 77%, 93%, 20%, 64%. The ranking beats a coin flip on 27 of 30 assets (not on
silver, USD/ILS, natural gas). The alert fires on 65% of days by design (it favours catching
moves), so plain accuracy is low; the calm calls are the reliable part. Per asset:
`reports/results/alert_accuracy_by_asset.csv`, figure `P12_alert_accuracy.png`.

**HIGH ALERT level** (`src/high_alert.py`): the model and the normal alert are unchanged; a second,
stricter level fires at probability ≥ 0.225, the threshold with the best F0.5 (precision counts twice
as much as recall) on CV fold 5, chosen before the forward test. Forward test, pooled over assets:

| | Alerts (share of days) | Followed by a big move | Big moves caught |
|---|---|---|---|
| Normal alert (≥ 0.124) | 2,536 (65%) | 23% | 83% |
| **HIGH ALERT (≥ 0.225)** | 643 (16%) | **36%** | 33% |
| Random | — | 18% | — |
| Without USD/TRY: normal / HIGH / random | 2,406 / 533 | 20% / 25% / 16% | 80% / 22% |

High alerts cut false alarms (64% of high alerts were false vs 77% of normal alerts), but the gain is
modest outside USD/TRY: a 5-day big move rarely becomes likely from market data alone.

## Key decisions (with evidence)

- **Provided CSV:** 494,325 rows → 19,773 genuine (25 country copies of one USD series) →
  19,162 after dropping the IRR proxy. 28 assets match Yahoo exactly; Rice (cents vs USD),
  Gold (different contract), Defense ETF and Lithium ETF (split/distribution adjustment)
  use Yahoo throughout (`reports/results/overlap_check.csv`).
- **Tension:** GDELT 2.0 base table `gdeltv2.events` (the partitioned table misses data in
  Jan 2020), grouped by publication date (`DATEADDED`) to avoid look-ahead. GDELT has an
  upstream outage on 15 Jun – 1 Jul 2025; those days are NaN, and the GPR index covers them.
- **No look-ahead:** trading day t uses news up to day t−1 (UTC days vs US close). Features
  recomputed from data truncated at a date match the full-history features exactly
  (`notebooks/04_features.ipynb`).
- **Live = training:** the app rebuilds features with the training code; for 2026-11-30
  all 68 features × 30 assets match the training table (0 mismatches). The app needs
  300 trading days of prices (the 250-day z-scores), not ~90.
- **Imbalance (Phase 11):** class weights / SMOTE barely change PR-AUC but worsen Brier
  (≈0.123 → 0.19–0.22); `none` is kept unless another option is > 0.002 PR-AUC better.
- **Laptop memory:** Phase 12 was stopped three times for low memory (16 GB laptop). Random
  forest therefore uses 2 cores, 50% row samples and depth ≤ 16; tuning is resumable
  (a finished search, `reports/results/tuning_<model>.csv`, is reused only when its data
  fingerprint `tuning_<model>.json` matches the current training data).
- **Live tension:** the last day of the BigQuery history was downloaded mid-day (incomplete),
  so the app trusts the history only up to the day before and rebuilds later days from
  GDELT's 15-minute files.

*This is a research signal, not financial advice.*
