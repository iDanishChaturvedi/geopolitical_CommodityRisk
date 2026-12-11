-- GDELT 2.0 events -> one row per (publication date, actor pair).
-- Run by src/tension.py. Aggregation happens inside BigQuery, so only a few
-- thousand rows are downloaded instead of millions of raw events.
--
-- Date = DATEADDED (when GDELT published the event), NOT SQLDATE (when it
-- happened). An event that happened earlier but was reported today is only
-- knowable today, so DATEADDED avoids look-ahead leakage.
--
-- Table: the BASE table gdeltv2.events, not events_partitioned. Checked
-- 2026-12-10: events_partitioned holds only ~4k events/day for 2020-01-01..04
-- (base table: 130k-227k/day), i.e. it misses data around Soleimani's killing.
-- Known upstream gap: GDELT has NO data for 2025-06-15 .. 2025-07-01 (raw
-- 15-minute files and v1 daily files also return 404); handled in Phase 4.
--
-- Actor pairs kept (Lebanon/Yemen stand in for Hezbollah/Houthis):
--   Iran with Israel / USA / Lebanon / Yemen; Israel-Lebanon; Israel-Yemen; USA-Yemen.
--   Israel-USA alone is excluded: mostly allied diplomacy, it would drown the conflict signal.
WITH ev AS (
  SELECT
    PARSE_DATE('%Y%m%d', SUBSTR(CAST(DATEADDED AS STRING), 1, 8)) AS date,
    CONCAT(LEAST(Actor1CountryCode, Actor2CountryCode), '-',
           GREATEST(Actor1CountryCode, Actor2CountryCode))        AS dyad,
    SAFE_CAST(EventRootCode AS INT64) AS root,
    GoldsteinScale AS goldstein,
    AvgTone        AS tone,
    NumMentions    AS mentions
  FROM `gdelt-bq.gdeltv2.events`
  WHERE DATEADDED >= 20150218000000
    AND Actor1CountryCode IN ('IRN','ISR','USA','LBN','YEM')
    AND Actor2CountryCode IN ('IRN','ISR','USA','LBN','YEM')
    AND Actor1CountryCode != Actor2CountryCode
)
SELECT
  date, dyad,
  COUNT(*)                                        AS n_events,
  COUNTIF(root BETWEEN 18 AND 20)                 AS n_conflict,      -- CAMEO 18 assault, 19 fight, 20 mass violence
  SUM(mentions)                                   AS sum_mentions,
  SUM(IF(root BETWEEN 18 AND 20, mentions, 0))    AS conflict_mentions,
  AVG(goldstein)                                  AS mean_goldstein,  -- -10 (conflict) .. +10 (cooperation)
  SUM(goldstein * mentions)                       AS sum_goldstein_x_mentions,
  AVG(tone)                                       AS mean_tone
FROM ev
WHERE dyad IN ('IRN-ISR','IRN-USA','IRN-LBN','IRN-YEM','ISR-LBN','ISR-YEM','USA-YEM')
GROUP BY date, dyad
ORDER BY date, dyad
