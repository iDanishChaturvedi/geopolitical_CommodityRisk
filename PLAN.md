# Execution Plan — Geopolitical Tension → Commodity Big-Move Risk Predictor

**Project root:** `C:\Users\Dannyboi\Desktop\Mini-project`
**Runs on:** your Windows laptop (VS Code + Python). Built with Claude Code in VS Code so it has your internet access (Yahoo Finance, GDELT).
**Status:** plan agreed 10 Dec 2026; Phases 0–13 executed 10–12 Dec 2026 (results in README.md and notebooks/05_modelling.ipynb); Phase 14 = GitHub + Streamlit Community Cloud.

---

## 1. Problem statement

When Iran–USA–Israel tension escalates, commodity and currency markets can make large, sudden moves (oil via Strait of Hormuz risk, gold as a safe haven, defense stocks, importer currencies such as INR/PKR). Importers, traders and policy analysts need an **early-warning risk signal**.

**Goal:** for each of ~30 commodities/currencies, predict the **probability of a big move in the next 5 trading days**, using cross-asset market behaviour plus a measured geopolitical-tension score, and show it live in a GUI driven by current prices and news.

- **Target (binary, per asset per day):** `y = 1` if `|5-day forward log return| > 1.5 × (20-day rolling daily volatility × √5)`, else `0`.
  Volatility-scaled so gold, gas and currencies are comparable. Expected positive rate ≈ 10–18% → imbalanced (confirmed in Phase 1).
- **Unit of analysis:** one row = one asset on one trading day (panel / long format).
- **Metrics:** PR-AUC (primary), F1 and recall on class 1, Brier score (probability quality). Not accuracy.
- **Success:** beat both baselines on the **forward test (June 2026 → today)**, and answer the research question with an ablation: *does the tension score add predictive value?* An honest "only a little" is an acceptable finding.

## 2. About the provided dataset (why it is audited, not trained on)

`data/iran_usa_commodity_prices.csv` — 494,325 rows × 20 columns, 2024-01-01 → 2026-05-11.

| Finding | Evidence |
|---|---|
| 25 "countries" are copies of one USD price series | 1 unique `Close` per (Date, Commodity) → only 19,773 real observations |
| `Price_Multiplier` is random noise (±3% around a fixed per-country value) | lag-1 autocorrelation ≈ −0.04 |
| `Local_*` and `After_Tax_Price` are synthetic; currency labels wrong | Iran (IRR) multiplier ≈ 1.05 |
| `Daily_Change_Pct` corrupted by the noise | USD/SAR (pegged): real daily std 0.21% vs column 2.45%, corr 0.07 |
| Wrong tickers | Zinc = `^GSPC` (S&P 500); `USD/IRR (proxy)` identical to `USD/EUR` (`EURUSD=X`, inverted quote) |
| `Tension_Level` / `Conflict_Phase` are hand labels that depend only on the date, on calendar boundaries | 1 label per date; Apr 2024 Iran strike on Israel missing |
| Data glitch | Rice 2024-06-17 Close 17.69 (≈1,800 actual) → −99% / +10,168% |
| Forex volume always 0 | normal for Yahoo FX |

Training on the 5 lakh rows as they are would mean training on 25 noisy copies of each observation; a random split would place copies of the same day in train and test and produce fake ~99% scores.

**How the provided dataset is used:** it is the **base of the modelling data**. Cleaning (Phase 4) reduces it to its **19,773 genuine rows** (USD prices, 2024-01-01 → 2026-05-11) and then extends it with real Yahoo Finance history from 2015 and new data from June 2026 → today, giving **~90,000–100,000 genuine rows**. Its hand labels (`Tension_Level`, `Conflict_Phase`, `War_Event`) are kept for 2024–May 2026 as a comparison feature in the ablation (Phase 12). Data story for the report: **494,325 rows → 19,773 genuine → ~1 lakh after extension.**

## 3. Time design

```
2015-01-01 ─────────── Train + TimeSeriesSplit CV ─────────── 2026-05-11 │ 5-day purge │ 2026-06-01 ── Forward test ── today−5d │ Refit on all → live predictions
```

- **Train + CV:** 2015-01-01 → 2026-05-11 (end of the provided dataset). `TimeSeriesSplit` on unique **dates** (all assets of a date stay in the same fold), with a 5-day gap between folds because the target looks 5 days ahead.
- **Threshold selection:** last CV fold (approx. Dec 2025 → May 2026).
- **Forward test:** 2026-06-01 → latest date with a known label. Run once, never tuned on.
- **Production model:** refit on all labelled data → predictions for the next 5 days in the GUI.

## 4. Where things run

| What | Where |
|---|---|
| Code, notebooks, training | Laptop, VS Code, Python 3.11 conda env `mini` (you have Anaconda) |
| Prices | Yahoo Finance via `yfinance`, 2015-01-01 → today |
| Historical tension | GDELT Event data (Iran/Israel/USA actors) — see Phase 3 for the access order; backup: Caldara–Iacoviello daily Geopolitical Risk (GPR) index |
| Live news (GUI) | GDELT DOC API (no key) |
| GUI | Streamlit, local first, then Streamlit Community Cloud from GitHub |
| Version control | Git + GitHub |

Runtime estimate: ~100k rows × ~150 features — seconds to a few minutes per model on a laptop CPU. No GPU needed.

## 5. Folder structure

```
Mini-project/
├── PLAN.md                      # this file
├── CLAUDE.md                    # instructions for Claude Code in VS Code
├── README.md
├── requirements.txt
├── config.yaml                  # dates, tickers, thresholds — single source of truth
├── data/
│   ├── iran_usa_commodity_prices.csv   # provided file (audit only, never modified)
│   ├── raw/                     # untouched downloads
│   ├── interim/                 # cleaned
│   └── processed/               # modelling table (panel)
├── notebooks/
│   ├── 01_audit_original.ipynb
│   ├── 02_acquire_clean.ipynb
│   ├── 03_eda.ipynb
│   ├── 04_features.ipynb
│   └── 05_modelling.ipynb
├── src/
│   ├── config.py
│   ├── data.py                  # download + clean
│   ├── tension.py               # GDELT / GPR → daily tension features
│   ├── features.py              # ALL feature formulas (shared by training and app)
│   ├── train.py                 # pipeline, CV, tuning, evaluation
│   └── predict.py               # live inference used by the app
├── models/                      # pipeline.joblib + metadata.json
├── app/streamlit_app.py
├── reports/
│   ├── figures/
│   └── results/                 # metrics tables, forward-test predictions
└── run_pipeline.py              # one command: download → clean → features → train → evaluate
```

Rule: feature code exists **once**, in `src/features.py`, imported by both training and the app (prevents training–serving skew).

## 6. Lifecycle phases

Each phase ends with a **done-when** check.

### Phase 0 — Setup
- `conda create -n mini python=3.11`, install pinned `requirements.txt`: pandas, numpy, matplotlib, seaborn, scikit-learn, imbalanced-learn, xgboost, lightgbm, shap, yfinance, requests, pyyaml, joblib, streamlit, plotly, nbformat/jupyter.
- `git init`, `.gitignore` (data/raw, models large files).
- Check that Yahoo and the GDELT endpoints respond from the laptop.
- **Done when:** imports succeed and one test download of `BZ=F` works.

### Phase 1 — Problem definition
- Write problem statement, target and metrics into README.
- Compute the actual positive rate of the target per asset; if outside 8–25%, adjust the 1.5× multiplier **now**, before any modelling.
- **Done when:** target definition and positive rate are fixed in `config.yaml`.

### Phase 2 — Dataset audit (provided CSV)
- `01_audit_original.ipynb`: reproduce every finding in section 2 with code + one-line conclusion each.
- **Done when:** findings table exported to `reports/results/audit_findings.csv`.

### Phase 3 — Data acquisition
- **Prices:** 32 tickers (33 originals − IRR proxy; `^GSPC` renamed "S&P 500"; EURUSD/GBPUSD named correctly), 2015-01-01 → today → `data/raw/prices_yf.csv` (long format, OHLCV). The full range is downloaded so the overlap with the provided CSV (2024-01 → 2026-05) can be checked in Phase 4.
- **Tension — try in this order, use the first that works:**
  1. GDELT on Google BigQuery (you have Google Cloud SDK): query only date, actor country codes, event root code, Goldstein, tone, mentions for IRN/ISR/USA (+ Hezbollah/Houthi actor codes); estimate scan size with a dry run before running.
  2. GDELT daily event export files, downloaded and filtered one day at a time (keep only aggregated daily rows, delete raw files).
  3. Caldara–Iacoviello daily GPR index (download file) as the tension measure.
  Daily features: event count, conflict-event count (CAMEO root 18–20), mean Goldstein, mean tone, mention-weighted conflict intensity.
- **Event list:** ~20 documented escalation dates since 2015 with source links (`data/raw/events.csv`) — for EDA annotation only.
- **Done when:** raw files saved, row counts logged, download is re-runnable.

### Phase 4 — Cleaning (preprocessing)
**Step A — reduce the provided dataset to its genuine rows (494,325 → 19,773):**
1. Keep one copy per (Date, Commodity) — the `Country == 'USA'` rows.
2. Keep only `Date, Commodity, Ticker, Category, Open, High, Low, Close, Volume` + the hand labels (`Tension_Level, Conflict_Phase, War_Event`).
3. Drop synthetic/derived columns: `Country, Local_Currency, Price_Multiplier, Local_Open_Price, Local_Close_Price, Avg_Tax_Percent, After_Tax_Price, Daily_Change_Pct` (record why for each).
4. Fix labels: drop `USD/IRR (proxy)`; rename Zinc (`^GSPC`) → "S&P 500"; name EURUSD/GBPUSD correctly.
5. Fix the Rice 2024-06-17 glitch (and any other found by the outlier rule below).
6. Log row counts after every step.

**Step B — extend with real history:**
1. Overlap check: compare CSV `Close` vs Yahoo `Close` for 2024-01 → 2026-05 per asset; report match rate (expected ≈ identical, both are Yahoo). Investigate any asset that differs.
2. Combine: Yahoo 2015-01-01 → 2023-12-31 + cleaned CSV 2024-01-01 → 2026-05-11 + Yahoo 2026-05-12 → today. If the overlap check fails for an asset, use Yahoo for that asset throughout and note it.
3. Add a `source` column (`yahoo` / `provided_csv`) for traceability.

**Step C — standard cleaning on the combined data:**
- Master calendar = futures trading days; forward-fill gaps ≤ 2 days; longer gaps stay NaN.
- Missing-value report per asset; drop assets/periods with > 10% missing.
- Duplicate check on (date, asset).
- Outliers: flag |daily return| > 25%; inspect each; fix data glitches (e.g. Rice-type errors), **keep real events** (e.g. April 2020 negative WTI).
- **Done when:** `data/interim/prices_clean.csv`, `tension_daily.csv` and a cleaning log (every change + reason) exist.

### Phase 5 — EDA (2 univariate, 3 bivariate, 1 multivariate)
| # | Plot | Question |
|---|---|---|
| U1 | Histogram + QQ plot of daily returns (Brent, gold) | Fat tails? (justifies a "big move" target) |
| U2 | Tension score over time with event markers | Does the measure spike at known escalations? |
| B1 | Big-move rate by tension quintile, per category | Do big moves cluster after high tension? |
| B2 | Rolling 60-day correlation gold vs Brent | Do safe-haven links strengthen in crises? |
| B3 | Defense ETF vs Brent returns, high-tension vs normal days | Do war-sensitive assets co-move? |
| M1 | Correlation heatmap of all asset returns, calm vs crisis | How does market structure change? |
- **Done when:** each figure saved to `reports/figures/` with a 2–3 line written insight.

### Phase 6 — Feature engineering (all computed from data up to day t)
- **Own-asset:** returns 1/5/20d, volatility 20/60d, vol ratio, RSI14, distance from 50d MA, high-low range (5d mean), volume z-score (non-FX), days since last own big move.
- **Market context (same for all assets on a date):** 5-day returns of all 32 assets, Brent–WTI spread, crack spread, gold/oil ratio, gold/silver ratio, S&P 500 20d vol.
- **Tension:** level, 7-day change, 30-day z-score, 7-day max, days since spike.
- **Categorical:** asset, category, day of week, month.
- **Target** as defined in section 1; drop last 5 rows per asset.
- Leakage checks: no `.shift(-k)` in features; shifting features by +1 day must not raise scores.
- **Done when:** `data/processed/panel.csv` ≈ 90–100k rows × ~120–150 features.

### Phases 7–11 — Encoding → Scaling → Feature selection → Split → Imbalance
Report in lifecycle order; **implemented split-first** inside an `imblearn.Pipeline` so nothing is fitted on test data:
- **7 Encoding:** one-hot asset, category, day of week; month as sin/cos.
- **8 Scaling:** `StandardScaler` (needed for logistic regression; kept for fair comparison).
- **9 Feature selection:** drop |r| > 0.9 pairs → mutual information (in pipeline) → permutation importance / SHAP after training.
- **10 Split:** section 3 time design.
- **11 Imbalance:** compare none vs `class_weight`/`scale_pos_weight` vs SMOTE (training folds only).
- **Done when:** pipeline runs end-to-end with CV on training data.

### Phase 12 — Model selection, evaluation, interpretation
- Baselines: always-0; volatility-regime rule (predict 1 if 20d/60d vol ratio > 1.2).
- Models: logistic regression (L1), random forest, XGBoost, LightGBM. `RandomizedSearchCV` + time-series CV, scored on PR-AUC.
- Decision threshold chosen on the last CV fold.
- **Forward test (June 2026 → today), once:** overall + per-category + per-asset metrics, confusion matrix, calibration plot, timeline of predicted probability vs actual big moves.
- **Ablations:** (a) with vs without tension features; (b) on Jan 2024–May 2026, GDELT tension vs the provided CSV's hand-made `Tension_Level`.
- SHAP summary + per-category SHAP.
- **Done when:** `reports/results/` holds metric tables, forward-test predictions and plots; `models/pipeline.joblib` + `metadata.json` (features, dates, threshold, scores) saved.

### Phase 13 — GUI (Streamlit)
Pages:
1. **Live risk:** asset picker → probability of a big move in next 5 days vs that asset's base rate; table ranking all assets by risk.
2. **Why:** SHAP explanation for the selected asset today.
3. **Tension & news:** live tension gauge (GDELT DOC API), latest Iran/Israel/USA headlines, tension history chart with events.
4. **Forward-test track record:** June 2026 → today predictions vs what actually happened.
5. **About:** data audit, method, limitations, "research signal, not financial advice".
Live flow: last ~90 trading days from yfinance + today's tension → `features.py` → `predict_proba`. Cached with `st.cache_data(ttl=3600)`; API failures show a message, not a crash.
- **Done when:** app runs locally, and features for a past date match the training table exactly.

### Phase 14 — Deploy & report
- GitHub push, deploy to Streamlit Community Cloud, README with screenshots.
- Report chapters: Audit → Problem → Data → EDA → Features → Modelling → Forward-test results & ablations → App → Limitations → Future work.

## 7. Risks and fallbacks

| Risk | Fallback |
|---|---|
| GDELT history too large/slow | BigQuery dry-run first; else per-day filtered download; else GPR daily index |
| GDELT DOC API lookback limited | Only used for live data; history from event data |
| Model barely beats baselines | Valid finding; ablation + audit carry the report |
| Pegged currencies (USD/SAR, USD/AED) have near-zero volatility | Use as features only, exclude from targets |
| yfinance rate limits / ticker gaps | Cache raw downloads; retry with backoff |

## 8. Execution order

`run_pipeline.py` runs Phases 3 → 12 in order; notebooks present each phase for the report; `streamlit run app/streamlit_app.py` starts the GUI.
