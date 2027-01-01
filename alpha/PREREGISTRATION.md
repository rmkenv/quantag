# Is there a tradable edge in Plains wheat? Rules fixed in advance

Written and committed on 1 January 2027, before any MODIS data was measured and before any
test below was run. The commit date is the evidence. Changes after this go under
"Deviations", with the reason.

**Question.** Does satellite NDVI predict what USDA is about to publish about hard red winter
wheat better than weather and USDA's own last number do? If not, there is nothing to trade.

**What was already known.** Sentinel-2 NDVI from 2016 to 2025 predicts final wheat yield in
these states. That makes 2016 onwards not fully untouched. Nothing below was looked at.

## Data

- States: Kansas, Oklahoma, Colorado. Pixels: USDA crop-frequency layer, wheat in at least 30%
  of 2008-2021, weighted by that share.
- NDVI: MODIS 250 m, 16-day, Terra (MOD13Q1) and Aqua (MYD13Q1), quality classes
  0 and 1 only, 2000-2026.
- **Nothing is used before it existed.** A composite counts as available 8 days after its last day.
- NDVI anomaly: difference from the mean of earlier years only, same satellite and same date,
  divided by their standard deviation. At least 5 earlier years.
- Weather: NASA POWER daily rain and heat, averaged over wheat counties by harvested acres,
  up to the day before the rating week ends.
- Development years: up to 2021. **Holdout: 2022-2026, opened once, and only if stage 2 passes.**

## Stage 1: does NDVI add information?

Every prediction is made walk-forward: fitted on earlier years only. Pooled least squares over the
three states. Each test compares a baseline with the same baseline plus NDVI.

| Test | Predicts | As of | Baseline | NDVI terms | First year predicted |
|---|---|---|---|---|---|
| A. Ratings | Weekly change in the condition index (very poor 0, poor 25, fair 50, good 75, excellent 100), weeks ending 1 April to 15 June | Sunday, the day before release | Last change, rating level against earlier years, rain in the last 7 days and the 7 before, heat in the last 7 | Newest anomaly, its change, its gap to the rating level | 2010 |
| B. May forecast | USDA's first yield forecast, % from the trend of earlier final yields | 5 May | Newest rating level, March-April rain | Newest anomaly | 2011 |
| C. Abandonment | Share of planted acres not harvested for grain | 5 May | Newest rating level, March-April rain, last year's share | Newest anomaly | 2011 |

**A test passes** if adding NDVI cuts squared error by at least 3% (A) or 10% (B, C), and fewer
than 5% of 999 shuffles of whole NDVI years do as well, after Holm correction over the three.

**If none of A and B passes, stop.** C alone does not open stage 2, because nothing is published
when acres are abandoned.

## Stage 2: does it pay? Only for tests that passed

Trade Kansas City wheat against Chicago wheat in equal value, so world wheat news mostly cancels.
Signal: the NDVI model minus the baseline model, added up over states by harvested acres. NDVI more
favourable than baseline: short Kansas City, long Chicago. Less favourable: the reverse. No trade
when the gap is under half of its earlier standard deviation.

- A: enter at Monday's close, before the ratings come out, and leave at Tuesday's close.
- B: enter at the first close on or after 6 May, leave at the first close on or after 13 May.
- Cost: 0.2% for the round trip, both legs.
- 13 to 17 May is skipped for A, when the front contract rolls.

**Passes** if the mean net return is above zero with p < 0.05 by random sign flips. Then, and only
then, the same rule runs once on 2022-2026, and that result is the answer whichever way it goes.

## Known weaknesses

- Three neighbouring states share weather. They are not three independent tests.
- No paid analyst estimates, so "surprise" means surprise against weather and USDA's last number.
- Yahoo's continuous contracts are not tradable prices.
- Terra stopped on 1 December 2026 and Aqua is expected to stop around September 2027. A live
  version would need VIIRS, which has a different sensor and a shorter record.

## Deviations

None yet.
