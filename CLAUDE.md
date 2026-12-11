# Mini-project — instructions for Claude Code

MSc Data Science mini project: predict the probability of a big 5-day move for ~30 commodities/currencies using market data plus a geopolitical (Iran–USA–Israel) tension score, with a Streamlit GUI.

- **The full plan is in `PLAN.md`. Follow it phase by phase, in order.** Each phase has a "done when" check — verify it before moving on.
- `data/iran_usa_commodity_prices.csv` is the provided dataset: **never modify the file**. Audit it (Phase 2), then reduce it to its 19,773 genuine rows and extend it with Yahoo data from 2015 (Phase 4). Never train on the 494k raw rows (see PLAN.md section 2).
- Platform: Windows, Anaconda available. Use a conda env named `mini` (Python 3.11).
- All feature formulas live in `src/features.py` and are imported by both training and the app.
- Splits are chronological by date; never random. Fit encoders, scalers, selectors and SMOTE inside the pipeline on training folds only.
- Comment code clearly (what and why) — the student will study it after the project is complete.
- Never report a result that was not actually produced by running the code.
