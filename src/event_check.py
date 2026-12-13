"""
src/event_check.py — forward-test track record vs documented news events (Phase 12 add-on).

Question: around the real Iran-Israel-USA escalations of June-December 2026, did
  (a) war-sensitive assets actually make big moves, and
  (b) did the model's probabilities flag them - BEFORE the event and right AFTER it?

Inputs (nothing is retrained; everything comes from saved Phase 12 outputs):
  data/raw/events_forward_2026.csv           hand-curated events, each with a source link
  reports/results/forward_test_predictions.csv  evaluation-model predictions + actual labels
  data/interim/tension_daily.csv             GDELT conflict mentions (the model's news input)

Timing rules (same as the model):
  * a row dated d predicts a big move between the close of d and the close 5 trading days later
  * "before" = last trading day BEFORE the event: its prediction used prices up to that close
    and news up to the day before, so it cannot know about the event
  * "after"  = first trading day ON/AFTER the event (for weekend events, the Monday): the price
    reaction of that day is already in its prices
  * the "before" row's 5-day window CONTAINS the event, so its label says whether the asset
    made a big move through the event

Run:  python -m src.event_check
"""
import json

import numpy as np
import pandas as pd

from src.config import path

# Assets most directly exposed to an Iran-Israel-USA conflict (oil via Hormuz, safe haven,
# Israel's currency, defense stocks, oil products)
WAR_ASSETS = ["Crude Oil (Brent)", "Crude Oil (WTI)", "Heating Oil", "Gold", "USD/ILS", "Defense ETF"]


def load():
    ev = pd.read_csv(path("raw_dir") / "events_forward_2026.csv", parse_dates=["date"])
    fp = pd.read_csv(path("results_dir") / "forward_test_predictions.csv", parse_dates=["Date"])
    meta = json.loads((path("models_dir") / "metadata.json").read_text())
    tension = pd.read_csv(path("interim_dir") / "tension_daily.csv", parse_dates=["date"]).set_index("date")
    return ev, fp, meta, tension


def event_table(ev, fp, meta, tension) -> pd.DataFrame:
    """One row per (event, war-sensitive asset): prediction before/after vs what happened."""
    days = np.sort(fp["Date"].unique())
    base = fp.groupby("asset")["y"].mean()                   # each asset's big-move rate in the forward test
    thr = meta["threshold"]
    rows = []
    for e in ev.itertuples():
        before = days[days < e.date]
        after = days[days >= e.date]
        if len(before) == 0 or len(after) == 0:
            continue
        d_before, d_after = pd.Timestamp(before[-1]), pd.Timestamp(after[0])
        # GDELT coverage on the event day vs its median over the previous 90 days
        cm = tension["conflict_mentions"]
        spike = cm.get(e.date, np.nan) / cm.loc[e.date - pd.Timedelta(days=90):e.date - pd.Timedelta(days=1)].median()
        for a in WAR_ASSETS:
            g = fp[fp["asset"] == a].set_index("Date")
            if d_before not in g.index or d_after not in g.index:
                continue
            b, f = g.loc[d_before], g.loc[d_after]
            rows.append({
                "event_date": e.date.date(), "event": e.event, "type": e.type, "asset": a,
                "gdelt_spike_x": round(spike, 1),
                "pred_day_before": d_before.date(), "p_before": b["p"], "alert_before": b["p"] >= thr,
                "big_move_through_event": int(b["y"]),         # label of the 'before' row
                "move_through_event_pct": 100 * (np.exp(b["fwd_ret"]) - 1),
                "big_move_bar_pct": 100 * (np.exp(b["move_threshold"]) - 1),
                "pred_day_after": d_after.date(), "p_after": f["p"], "alert_after": f["p"] >= thr,
                "big_move_after": int(f["y"]),
                "asset_base_rate": base[a],
            })
    return pd.DataFrame(rows)


def summary(t: pd.DataFrame, fp, meta) -> pd.DataFrame:
    """Per event: share of war-sensitive assets with a big move through the event, compared with
    the normal forward-test rate for the same assets, and how many the model flagged."""
    normal = fp[fp["asset"].isin(WAR_ASSETS)]["y"].mean()
    s = t.groupby(["event_date", "type", "gdelt_spike_x"]).agg(
        assets=("asset", "size"),
        big_moves=("big_move_through_event", "sum"),
        mean_p_before=("p_before", "mean"),
        alerts_before=("alert_before", "sum"),
        caught_before=("big_move_through_event", lambda y: int((y & t.loc[y.index, "alert_before"]).sum())),
        mean_p_after=("p_after", "mean"),
    ).reset_index()
    s["big_move_share"] = s["big_moves"] / s["assets"]
    s["normal_share"] = normal
    return s


def figure(ev, fp, meta, tension, out):
    """Predicted probability for 4 war-sensitive assets, actual big moves, event lines, GDELT coverage."""
    import matplotlib.pyplot as plt
    from src import plotstyle as ps
    ps.apply()
    assets = ["Crude Oil (Brent)", "Gold", "USD/ILS", "Defense ETF"]
    fig, axes = plt.subplots(len(assets) + 1, 1, figsize=(11, 11), sharex=True,
                             gridspec_kw={"height_ratios": [1.2] + [1] * len(assets)})
    cm = tension.loc[fp["Date"].min() - pd.Timedelta(days=3):fp["Date"].max(), "conflict_mentions"]
    axes[0].fill_between(cm.index, cm.values, color=ps.SEQ[1], step="mid")
    axes[0].set_title("GDELT Iran/Israel/USA conflict mentions per day (the model's news input)")
    for ax, a in zip(axes[1:], assets):
        g = fp[fp["asset"] == a]
        hits = g[g["y"] == 1]
        ax.plot(g["Date"], g["p"], color=ps.BLUE, linewidth=1.5, label="predicted probability")
        ax.scatter(hits["Date"], np.full(len(hits), 0.02), marker="|", s=120, color=ps.ORANGE,
                   label="big move in the next 5 days (actual)")
        ax.axhline(meta["threshold"], color=ps.INK2, linestyle="--", linewidth=1, label="alert threshold")
        ax.set_ylim(0, max(0.45, g["p"].max() + 0.05))
        ax.set_title(a)
    for ax in axes:
        for e in ev.itertuples():
            ax.axvline(e.date, color="#c42b2c" if e.type == "escalation" else "#1757ac",
                       linewidth=1.2, alpha=0.7)
    axes[1].legend(loc="upper right", fontsize=8, ncol=3)
    axes[0].text(0.01, 0.85, "red lines = escalations, blue = de-escalations (data/raw/events_forward_2026.csv)",
                 transform=axes[0].transAxes, fontsize=8, color=ps.INK2)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main():
    ev, fp, meta, tension = load()
    t = event_table(ev, fp, meta, tension)
    s = summary(t, fp, meta)
    res = path("results_dir")
    t.round(4).to_csv(res / "forward_events_by_asset.csv", index=False)
    s.round(4).to_csv(res / "forward_events_summary.csv", index=False)
    figure(ev, fp, meta, tension, path("figures_dir") / "P12_forward_events.png")
    pd.set_option("display.width", 200)
    print(s.round(3).to_string(index=False))
    print(t[["event_date", "asset", "p_before", "alert_before", "big_move_through_event",
             "move_through_event_pct", "big_move_bar_pct", "p_after"]].round(3).to_string(index=False))
    # Overall: big-move rate of war-sensitive assets in windows that contain an escalation, vs all other windows
    esc = ev[ev["type"] == "escalation"]["date"]
    w = fp[fp["asset"].isin(WAR_ASSETS)].copy()
    days = np.sort(fp["Date"].unique())
    pos = {d: i for i, d in enumerate(days)}
    # window of row d = the next 5 trading days after d; it contains an event dated within (d, day[d+5]]
    def contains_event(d):
        i = pos[d]
        end = days[min(i + 5, len(days) - 1)]
        return bool(((esc > d) & (esc <= end)).any())
    w["event_window"] = w["Date"].map(contains_event)
    print("\nwar-sensitive assets, big-move rate: windows containing an escalation "
          f"{w.loc[w.event_window, 'y'].mean():.3f} (n={w.event_window.sum()}) vs other windows "
          f"{w.loc[~w.event_window, 'y'].mean():.3f}; mean predicted p {w.loc[w.event_window, 'p'].mean():.3f} vs "
          f"{w.loc[~w.event_window, 'p'].mean():.3f}")
    print("saved forward_events_by_asset.csv, forward_events_summary.csv, P12_forward_events.png")


if __name__ == "__main__":
    main()
