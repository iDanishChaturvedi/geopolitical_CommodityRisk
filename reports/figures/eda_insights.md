# EDA insights (Phase 5)

Produced by `notebooks/03_eda.ipynb` on 2026-12-10 (data 2015-01-01 → 2026-12-10).
"High-tension day" = tension score in the top 20% of all trading days (cut 6.72, 599 days),
unless stated otherwise. All numbers below are printed by the notebook.

## U1 — `U1_returns_fat_tails.png`
Daily returns are strongly fat-tailed: excess kurtosis 12.7 (Brent) and 7.5 (gold). Moves beyond
4 standard deviations happen on 0.57% (Brent) and 0.50% (gold) of days, about 80–90× more often than
a normal distribution predicts (0.0063%). Sudden large moves are a real, recurring feature, which
justifies a volatility-scaled "big move" target and imbalance-aware metrics (PR-AUC).

## U2 — `U2_tension_over_time.png`
The GDELT score does spike at documented escalations. On the event day or the next day, the median
event sits at the 89th percentile of all days, and 10 of the 23 events with data are in the top 10%
(e.g. Iran's strike on Israel 13 Apr 2024: 97th; the October 2024 missile attack: 99.7th).
Low scores occur where expected: the JCPOA deal (a de-escalation, 57th) and 7 Oct 2023 (49th; Hamas
is not in the actor set). Two caveats: the score's level steps up after October 2023, and GDELT
has no data for 15 Jun–1 Jul 2025, which includes the US strikes on 22 Jun. The global GPR index correlates
only 0.45 with it (GPR's biggest peak is Russia–Ukraine 2022), so the two measure different things.

## B1 — `B1_bigmove_rate_by_tension_quintile.png`
The tension level barely changes the chance of a big move. The pooled rate is 15.5% in the lowest
quintile and 15.9% in the highest (χ² p = 0.14, and optimistic because 5-day windows overlap).
With a period-free definition (top 20% of the trailing year) it is 15.7% vs 15.4%. Only industrial
metals show a clear rise (12.2% → 18.7%). Expectation for the ablation: tension *level* alone adds
little. Any value is more likely in changes, spikes, or interactions with asset and market state.

## B2 — `B2_gold_brent_rolling_corr.png`
There is no sign that the safe-haven link strengthens in crises. The gold–Brent daily-return
correlation is 0.02 over the full period, and its 60-day version swings between about −0.55 and
+0.63. The mean rolling correlation is 0.00 on high-tension days vs 0.08 on others. Within
post-Oct-2023 only, the daily correlation is −0.12 on high-tension days vs +0.08. Gold and oil
tend to decouple, not converge, when tension is high.

## B3 — `B3_defense_vs_brent.png`
War-sensitive assets diverge rather than co-move. On normal days the Defense ETF moves with Brent
(r = 0.25, slope 0.15); on high-tension days the sign flips (r = −0.12, slope −0.06). This survives
both checks against the period confound: post-Oct-2023 only (+0.12 → −0.16) and the trailing-year
definition (+0.26 → −0.05). Reading: under tension, oil rises on supply risk while equities,
defense included, sell off as risk assets.

## M1 — `M1_corr_heatmap_calm_vs_crisis.png`
Market structure changes, but correlations do not rise overall: mean |corr| is 0.100 on calm days
vs 0.089 on high-tension days. The largest changes are energy decoupling from equities:
Brent–Defense −0.42, Brent–S&P 500 −0.38, heating oil–Defense −0.41. Correlations within metals
rise (gold–copper +0.21, silver–copper +0.17). The cross-asset relationship between oil and equities
is the clearest tension fingerprint, which supports the market-context features in Phase 6.

## Caveat that applies to B2, B3 and M1
89% of the absolute "high-tension" days fall after 7 Oct 2023, a period that is only 27% of all days.
These comparisons therefore partly compare two eras. The confound check in the notebook shows the
B3/M1 oil–equity result holds within that era and under a period-free definition. Phase 6 uses
relative tension features (30-day z-score, 7-day change) for the same reason.
