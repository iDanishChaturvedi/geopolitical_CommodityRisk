"""
run_pipeline.py — one command for Phases 3 -> 12 (PLAN.md section 8).

    python run_pipeline.py                  # download -> clean -> features -> CV -> train/evaluate
    python run_pipeline.py --skip-download  # reuse data/raw/ (no internet / no gcloud needed)
    python run_pipeline.py --n-iter 10      # random-search candidates per model (default 10)

Phase 3 GDELT download needs the Google Cloud SDK (`bq`) and a logged-in account;
it runs in the BigQuery sandbox (no billing). Total run time on a laptop CPU:
roughly 2 hours, mostly Phase 12 tuning.
"""
import argparse
import time


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-download", action="store_true", help="reuse files in data/raw/")
    ap.add_argument("--n-iter", type=int, default=10, help="tuning candidates per model")
    args = ap.parse_args()

    t0 = time.time()
    step = lambda name: print(f"\n=== {name}  [{(time.time() - t0) / 60:.1f} min] ===", flush=True)

    if not args.skip_download:
        step("Phase 3: acquisition")
        from src.data import download_prices
        from src.tension import fetch_gdelt, fetch_gpr
        download_prices()
        fetch_gdelt()
        fetch_gpr()

    step("Phase 4: cleaning")
    from src.data import clean_all
    clean_all()

    step("Phase 6: features")
    from src.features import make_panel_file
    make_panel_file()

    step("Phases 7-11: pipeline + imbalance comparison (CV)")
    from src.train import cv_check, run_phase12
    cv_check()

    step("Phase 12: tuning, forward test, ablations, SHAP, save models")
    run_phase12(args.n_iter)

    step("Phase 12 add-on: forward-test track record vs documented news events")
    from src.event_check import main as event_check
    event_check()

    step("Phase 12 add-on: HIGH ALERT threshold (max F0.5 on CV fold 5)")
    from src.high_alert import main as high_alert
    high_alert()

    step("Phase 12 add-on: alert accuracy per asset (forward test, real outcomes)")
    from src.alert_check import main as alert_check
    alert_check()
    step("done")


if __name__ == "__main__":
    main()
