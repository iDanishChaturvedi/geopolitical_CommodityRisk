"""
app/streamlit_app.py — Geopolitical tension -> big-move risk (Phase 13 GUI).

Run from the project root:   streamlit run app/streamlit_app.py

All computation lives in src/ (predict.py reuses the training code), so this file
is only layout. Live data is cached for one hour; every external call is wrapped
so an outage shows a message instead of crashing the app.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))                    # make `src` importable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import CFG, path

# validated categorical slots + neutral inks (same palette as the report figures)
BLUE, ORANGE, AQUA, INK2 = "#257de0", "#f47230", "#00b894", "#666666"
RED_POS, BLUE_NEG = "#c42b2c", "#1757ac"          # diverging pair: raises / lowers risk

st.set_page_config(page_title="Tension → big-move risk", layout="wide")


# ---------------------------------------------------------------------
# cached loaders
# ---------------------------------------------------------------------
@st.cache_resource
def artifacts():
    from src.predict import load_artifacts
    return load_artifacts()


@st.cache_data(ttl=3600, show_spinner="Downloading prices (Yahoo) and news events (GDELT)…")
def live_data(as_of: str):
    from src.predict import live_panel
    panel, prices, tension = live_panel(pd.Timestamp(as_of))
    return panel, tension


@st.cache_data(ttl=3600)
def predictions(as_of: str):
    from src.predict import predict_latest
    pipe, _, meta = artifacts()
    panel, _ = live_data(as_of)
    return predict_latest(panel, pipe, meta)


@st.cache_data(ttl=3600, show_spinner="Fetching headlines…")
def news():
    from src.predict import headlines
    return headlines()


@st.cache_data
def results(name: str):
    return pd.read_csv(path("results_dir") / name, parse_dates=["Date"] if name.startswith("forward_test_pred") else None)


# ---------------------------------------------------------------------
# sidebar
# ---------------------------------------------------------------------
from src.predict import last_complete_day  # noqa: E402

st.sidebar.title("Tension → big-move risk")
page = st.sidebar.radio("Page", ["Live risk", "Why", "Tension & news", "Track record", "About"])
st.sidebar.caption("Probability that an asset moves more than 1.5× its usual 5-day range "
                   "in the next 5 trading days.")
st.sidebar.warning("Research signal, not financial advice.")

try:
    pipe, pipe_eval, meta = artifacts()
except Exception as e:                                   # models missing -> explain how to build them
    st.error(f"Model files not found ({e}). Run `python run_pipeline.py` first.")
    st.stop()

as_of = last_complete_day().strftime("%Y-%m-%d")
live_ok = True
try:
    preds = predictions(as_of)
    panel, tension = live_data(as_of)
except Exception as e:
    live_ok = False
    live_error = str(e)

asset_names = sorted(meta["base_rates"].keys())


def need_live():
    if not live_ok:
        st.error(f"Live data could not be loaded right now: {live_error}. Try again later; "
                 "the Track record and About pages still work.")
        st.stop()


# ---------------------------------------------------------------------
# 1. live risk
# ---------------------------------------------------------------------
if page == "Live risk":
    need_live()
    latest = preds["Date"].max().date()
    st.title("Live risk of a big move in the next 5 trading days")
    hi = meta.get("high_threshold")
    st.caption(f"Based on closing prices of {latest} and news up to the day before · alert at "
               f"{meta['threshold']:.1%}" + (f", HIGH ALERT at {hi:.1%}" if hi else "") +
               " (both chosen on the last CV fold). Alert = 'not clearly calm' (catches most big moves); "
               "HIGH ALERT = stricter, fewer false alarms.")
    asset = st.selectbox("Asset", preds["asset"].tolist(), index=0)
    r = preds[preds["asset"] == asset].iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Probability of a big move", f"{r['p']:.1%}")
    c2.metric("This asset's base rate", f"{r['base_rate']:.1%}")
    c3.metric("Relative risk", f"{r['relative_risk']:.2f}×")
    c4.metric("Level", r["level"])

    st.subheader("All assets, ranked by risk")
    fig = go.Figure()
    order = preds.sort_values("p")
    fig.add_bar(y=order["asset"], x=order["p"], orientation="h", marker_color=BLUE, name="probability",
                hovertemplate="%{y}: %{x:.1%}<extra></extra>")
    fig.add_scatter(y=order["asset"], x=order["base_rate"], mode="markers", name="base rate",
                    marker=dict(symbol="line-ns", size=14, line=dict(width=2, color=INK2)),
                    hovertemplate="%{y} base rate: %{x:.1%}<extra></extra>")
    fig.add_vline(x=meta["threshold"], line_dash="dash", line_color=ORANGE,
                  annotation_text="alert", annotation_position="top")
    if hi:
        fig.add_vline(x=hi, line_dash="dash", line_color=RED_POS, annotation_text="HIGH ALERT",
                      annotation_position="top")
    fig.update_layout(height=760, xaxis_tickformat=".0%", margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=1.03), plot_bgcolor="white")
    st.plotly_chart(fig, width="stretch")
    table = preds[["asset", "category", "p", "base_rate", "relative_risk", "level"]].rename(columns={
        "p": "probability", "base_rate": "base rate", "relative_risk": "relative risk"})
    st.dataframe(table.style.format({"probability": "{:.1%}", "base rate": "{:.1%}", "relative risk": "{:.2f}×"}),
                 width="stretch", hide_index=True)

# ---------------------------------------------------------------------
# 2. why (SHAP)
# ---------------------------------------------------------------------
elif page == "Why":
    need_live()
    from src.predict import explain_row
    st.title("Why does the model say this?")
    asset = st.selectbox("Asset", preds["asset"].tolist())
    latest = panel["Date"].max()
    row = panel[(panel["Date"] == latest) & (panel["asset"] == asset)]
    p = preds.loc[preds["asset"] == asset, "p"].iloc[0]
    st.caption(f"{asset} on {latest.date()}: probability {p:.1%}. Bars show each input's SHAP contribution "
               "(log-odds): red pushes the risk up, blue pushes it down. Inputs are scaled (z-scores).")
    ex = explain_row(pipe, row, meta).iloc[::-1]
    fig = go.Figure(go.Bar(y=ex["input"], x=ex["shap"], orientation="h",
                           marker_color=[RED_POS if v > 0 else BLUE_NEG for v in ex["shap"]],
                           customdata=ex["value"],
                           hovertemplate="%{y}<br>contribution %{x:+.3f}<br>scaled value %{customdata:.2f}<extra></extra>"))
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white",
                      xaxis_title="contribution to log-odds")
    st.plotly_chart(fig, width="stretch")
    st.markdown("""
**Reading the inputs:** `vol_*` volatility · `ret_*` past returns · `move_z_5` last 5-day move in units of its usual size ·
`mkt_*` market context (other assets, spreads) · `t_*` GDELT Iran–Israel–USA tension (news up to yesterday) ·
`gpr_*` global geopolitical risk index · `asset_*`, `category_*`, `dow_*`, `month_*` calendar/identity.
""")

# ---------------------------------------------------------------------
# 3. tension & news
# ---------------------------------------------------------------------
elif page == "Tension & news":
    need_live()
    from src.features import tension_features_daily
    st.title("Iran – Israel – USA tension")
    tf = tension_features_daily(tension)
    last = tf["t_level"].last_valid_index()
    level = tf.loc[last, "t_level"]
    pct = (tf["t_level"].dropna() <= level).mean()
    c1, c2, c3 = st.columns(3)
    c1.metric("Tension score (7-day)", f"{level:.2f}", help="7-day mean of log(1 + conflict mentions), GDELT")
    c2.metric("Percentile since 2015", f"{pct:.0%}")
    c3.metric("Today vs last 30 days (z)", f"{tf.loc[last, 't_z30']:+.1f}" if pd.notna(tf.loc[last, "t_z30"]) else "n/a")
    # gauge = position of today's score in its own history
    g = go.Figure(go.Indicator(mode="gauge+number", value=pct * 100, number={"suffix": "th pct"},
                               gauge={"axis": {"range": [0, 100]}, "bar": {"color": BLUE},
                                      "steps": [{"range": [80, 100], "color": "#fde3d5"}]},
                               title={"text": f"Tension percentile ({last.date()})"}))
    g.update_layout(height=250, margin=dict(l=20, r=20, t=50, b=10))
    st.plotly_chart(g, width="stretch")

    st.subheader("History with documented escalations")
    ev = pd.read_csv(path("raw_dir") / "events.csv", parse_dates=["date"]) if (path("raw_dir") / "events.csv").exists() else pd.DataFrame()
    fig = go.Figure()
    fig.add_scatter(x=tf.index, y=tf["t_level"], mode="lines", line=dict(color=BLUE, width=1.5), name="tension score")
    for _, e in ev.iterrows():
        fig.add_vline(x=e["date"], line_color=ORANGE, line_width=1, opacity=0.5)
    fig.add_scatter(x=ev.get("date", []), y=[tf["t_level"].max()] * len(ev), mode="markers", name="escalation event",
                    marker=dict(color=ORANGE, size=8), text=ev.get("event", []), hovertemplate="%{x|%d %b %Y}: %{text}<extra></extra>")
    fig.add_vrect(x0="2025-06-15", x1="2025-07-01", fillcolor="#d9d9d9", line_width=0,
                  annotation_text="GDELT outage", annotation_position="bottom left")
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white",
                      legend=dict(orientation="h", y=1.05), yaxis_title="7-day mean log(1+conflict mentions)")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Latest headlines (GDELT DOC API)")
    try:
        h = news()
        if h.empty:
            st.info("No matching headlines in the last 48 hours.")
        for _, a in h.iterrows():
            st.markdown(f"- [{a['title']}]({a['url']}) · {a['domain']} · {a['seendate']:%d %b %H:%M} UTC")
    except Exception as e:
        st.warning(f"The GDELT news service did not respond ({type(e).__name__}). Headlines are optional; "
                   "the risk model does not use them.")

# ---------------------------------------------------------------------
# 4. track record
# ---------------------------------------------------------------------
elif page == "Track record":
    st.title("Forward-test track record")
    d = meta["dates"]
    st.caption(f"Evaluation model trained on data up to {d['train_end']}, never tuned on this period. "
               f"Forward test: {d['forward_test_start']} → {d['forward_test_end']}.")
    m = results("forward_test_metrics.csv")
    st.dataframe(m.style.format({c: "{:.3f}" for c in ["pr_auc", "brier", "f1", "recall", "pos_rate"]}, na_rep="—"),
                 width="stretch", hide_index=True)
    st.caption("PR-AUC: ranking quality (random = positive rate). Brier: probability error (lower is better). "
               "F1/recall at the alert threshold; shown only for the selected model.")
    fp = results("forward_test_predictions.csv")
    # Robustness: one asset with a very high big-move rate (USD/TRY, steady lira depreciation
    # in 2026) inflates the pooled PR-AUC, so the fairer figure without it is shown too.
    from sklearn.metrics import average_precision_score
    nt = fp[fp["asset"] != "USD/TRY"]
    ap_all, ap_nt = average_precision_score(fp["y"], fp["p"]), average_precision_score(nt["y"], nt["p"])
    st.info(f"**Read with care:** USD/TRY had a big move in {fp.loc[fp['asset'] == 'USD/TRY', 'y'].mean():.0%} "
            f"of forward-test weeks, which inflates the pooled score. All assets: PR-AUC {ap_all:.3f} "
            f"({ap_all / fp['y'].mean():.2f}× random). Without USD/TRY: PR-AUC {ap_nt:.3f} vs base rate "
            f"{nt['y'].mean():.3f} (**{ap_nt / nt['y'].mean():.2f}× random**), a modest but consistent edge.")
    asset = st.selectbox("Asset", sorted(fp["asset"].unique()))
    g = fp[fp["asset"] == asset]
    fig = go.Figure()
    fig.add_scatter(x=g["Date"], y=g["p"], mode="lines", line=dict(color=BLUE), name="predicted probability")
    hits = g[g["y"] == 1]
    fig.add_scatter(x=hits["Date"], y=[0.01] * len(hits), mode="markers", name="actual big move (next 5 days)",
                    marker=dict(symbol="line-ns", size=16, line=dict(width=2, color=ORANGE)))
    fig.add_hline(y=meta["threshold"], line_dash="dash", line_color=INK2, annotation_text="alert threshold")
    if meta.get("high_threshold"):
        fig.add_hline(y=meta["high_threshold"], line_dash="dot", line_color=RED_POS, annotation_text="HIGH ALERT")
    # Documented news events in the test period (hand-curated, with sources): red = escalation, blue = de-escalation
    ev_file = path("raw_dir") / "events_forward_2026.csv"
    fev = pd.read_csv(ev_file, parse_dates=["date"]) if ev_file.exists() else pd.DataFrame()
    for e in fev.itertuples():
        fig.add_vline(x=e.date, line_color=RED_POS if e.type == "escalation" else BLUE_NEG, line_width=1, opacity=0.6)
    if len(fev):
        top = max(0.3, float(g["p"].max()) + 0.03)
        fig.add_scatter(x=fev["date"], y=[top] * len(fev), mode="markers", name="news event",
                        marker=dict(color=[RED_POS if t == "escalation" else BLUE_NEG for t in fev["type"]], size=9),
                        text=fev["event"], hovertemplate="%{x|%d %b %Y}: %{text}<extra></extra>")
    fig.update_layout(height=380, yaxis_tickformat=".0%", plot_bgcolor="white", margin=dict(l=10, r=10, t=10, b=10),
                      legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig, width="stretch")
    if len(fev):
        st.caption("Vertical lines: documented Iran–Israel–USA events (red = escalation, blue = de-escalation; hover the "
                   "dots for details). Around them, oil, gold, USD/ILS and the defense ETF made a big move in 21% of "
                   "windows containing an escalation vs 16.5% otherwise, but the model did not anticipate them "
                   "(9 of 10 event-driven big moves were predicted below the asset's base rate). "
                   "Details: notebook 05, `src/event_check.py`.")
    per = results("forward_test_by_group.csv")
    st.subheader("By category")
    st.dataframe(per[per["level"] == "category"][["group", "n", "pos_rate", "pr_auc", "lift", "brier", "recall"]]
                 .style.format({"pos_rate": "{:.1%}", "pr_auc": "{:.3f}", "lift": "{:.2f}×", "brier": "{:.3f}",
                                "recall": "{:.1%}"}), width="stretch", hide_index=True)

    # Alert accuracy per asset (src/alert_check.py): did a big move (volatility jump) really follow
    # each alert, and was the week really calm when there was no alert? Real outcomes, forward test only.
    if (path("results_dir") / "alert_accuracy_by_asset.csv").exists():
        st.subheader("Alert accuracy by asset")
        s = results("alert_accuracy_summary.csv").set_index("assets").loc["all 30 assets"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Big moves caught", f"{s['big_moves_caught']:.0%}", f"random alerter {s['random_caught']:.0%}",
                  delta_color="off")
        c2.metric("Calm calls right", f"{s['calm_calls_right']:.0%}", f"random alerter {s['random_calm_right']:.0%}",
                  delta_color="off")
        c3.metric("Alerts followed by a big move", f"{s['alert_hit_rate']:.0%}", f"random {s['random_hit_rate']:.0%}",
                  delta_color="off")
        c4.metric("Ranking (big-move day above calm day)", f"{s['ranking_auc']:.0%}", "coin flip 50%", delta_color="off")
        st.caption("Average over the 30 assets (each counts equally), forward test Jun–Dec 2026, alert = probability "
                   f"≥ {meta['threshold']:.3f}. A big move (volatility jump) = a 5-day move larger than 1.5× the "
                   "asset's normal 5-day volatility, from real prices. 'Random alerter' fires on the same share of days.")
        if "high_alerts_total" in s and s["high_alerts_total"] > 0:
            n = results("alert_accuracy_summary.csv").set_index("assets").loc["without USD/TRY"]
            st.markdown(
                f"**HIGH ALERT (probability ≥ {meta['high_threshold']:.1%}, chosen on the last CV fold to cut false "
                f"alarms):** {s['high_alerts_total']:.0f} high alerts ({s['high_alert_share']:.0%} of days); "
                f"**{s['high_alert_hit_rate_pooled']:.0%} were followed by a big move**, vs "
                f"{s['normal_alert_hit_rate_pooled']:.0%} for normal alerts and {s['base_rate_pooled']:.0%} at random; "
                f"they caught {s['high_alert_caught_pooled']:.0%} of big moves. Without USD/TRY: "
                f"{n['high_alert_hit_rate_pooled']:.0%} vs {n['normal_alert_hit_rate_pooled']:.0%} vs "
                f"{n['base_rate_pooled']:.0%}: fewer false alarms, but a modest gain.")
        aa = results("alert_accuracy_by_asset.csv")
        pct = ["alert_hit_rate", "big_moves_caught", "calm_calls_right", "accuracy", "ranking_auc"]
        cols_hi = [c for c in ["high_alerts", "high_correct"] if c in aa]
        st.dataframe(aa[["asset", "category", "big_moves", "alerts", "correct_alerts", "false_alarms", "missed_moves"]
                        + pct + cols_hi].sort_values("ranking_auc", ascending=False)
                     .style.format({c: "{:.0%}" for c in pct}, na_rep="—"), width="stretch", hide_index=True)

# ---------------------------------------------------------------------
# 5. about
# ---------------------------------------------------------------------
else:
    st.title("About this project")
    st.markdown(f"""
**Question.** Does measured Iran–USA–Israel tension help predict *big* moves in commodities and currencies?

**Target.** For each of 30 assets and each trading day: 1 if the absolute 5-day forward log return exceeds
1.5 × (20-day volatility × √5), else 0. About 15% of days are big moves.

**Data.** Prices: Yahoo Finance 2015 → today (the provided CSV's 19,773 genuine rows were used for 2024-01 → 2026-05,
where they match Yahoo). Tension: GDELT 2.0 events (BigQuery history; GDELT's public 15-minute files for recent days,
verified identical) plus the Caldara–Iacoviello GPR index.

**Model.** {meta['model']} ({meta['imbalance']} class handling) chosen by time-series cross-validation on PR-AUC;
alert threshold {meta['threshold']:.2f} (max F1) and HIGH ALERT threshold {meta.get('high_threshold', float('nan')):.2f}
(max F0.5, fewer false alarms), both chosen on the last CV fold. Live predictions use the model refit on all
labelled data up to {meta['dates']['production_refit_end']}.
""")
    st.subheader("Audit of the provided dataset")
    st.dataframe(pd.read_csv(path("results_dir") / "audit_findings.csv")[["id", "finding", "evidence"]],
                 width="stretch", hide_index=True)
    st.subheader("Limitations")
    st.markdown("""
- GDELT has **no data for 15 June – 1 July 2025** (the Iran–Israel war): tension features are missing for those days;
  the GPR index covers them.
- High-tension periods are concentrated after October 2023, so "tension" and "recent era" are partly confounded.
- Predictions use closing prices and news up to the previous UTC day; intraday shocks are not seen until the next close.
- Big moves are rare and noisy; even a useful model raises many false alarms.

**This is a research signal, not financial advice.**
""")
