# Methods

How a satellite image becomes a number, and when that number becomes a signal.
US corn, soybeans and winter wheat use method version 4; other regions use version 3.
Rows measured another way are never compared with these.

## Measurement

| Problem in the earlier method | What is done now |
|---|---|
| ESA added 1000 to all values from processing baseline 04.00 (25 Jan 2022). NDVI fell by about 0.2 | Removed scene by scene, using each scene's own baseline |
| Regions were rectangles of towns, forest, water and every crop | State or province boundary, and only land that grows the crop: for US corn and soybeans the fields expected to carry it that year (below), for US wheat USDA's crop-frequency layer, and ESA WorldCover cropland elsewhere |
| One image tile, the clearest, was kept per day. The area measured changed daily | A fixed panel of up to 30 tiles per region, chosen once |
| Cloud classes were sampled at a single pixel | A 180 m cell counts only if 95% of its native pixels are vegetation or bare soil |
| 16-day windows started at the first image found, so they shifted between years | Windows start on the first day of the season |
| Clouds hide different places at different times, which looks like crop change | NDVI is fitted as tile effect + window effect, weighted by visible crop area. The window effect is the estimate |
| No measure of uncertainty | Standard error from leaving out one tile at a time |
| Change per composite was labelled change per day | Change divided by the actual days between observations |
| The newest window was treated as final | Marked provisional until 3 days after it closes, and left out of comparisons |

Velocity looks back only. A central difference is smoother but needs the next
window, which does not exist yet when a live signal is made.

Cells are NDVI = (B08 - B04) / (B08 + B04) and LSWI = (B08 - B11) / (B08 + B11),
the median of up to six scenes per window.

### Which field is corn this year?

Corn and soybeans swap fields, so "land that often grows corn" is also land that often
grows soybeans, and the two used to read the same. USDA's map of a season comes out only
after harvest, so using it would give past seasons something the live season cannot have.
Every season therefore uses the two maps published before planting:

- corn: corn two years ago, then soybeans or corn
- soybeans: corn last year and soybeans the year before

A 180 m cell counts if at least 60% of it is expected to carry the crop. Once the real
map is out, the run log reports how much of the mask was right.

US regions are also measured county by county (`quantagri_counties/`).

## Is this month unusual?

The newest complete month is compared with the same month in past seasons using
a prediction interval (Student t, n - 1 degrees of freedom), because the mean and
spread come from few seasons. With five seasons, a plain z-score of 2 happens by
chance about 14% of the time. At least four seasons are required, and results are
corrected for the number of regions tested (Benjamini-Hochberg).

## Does it predict yield?

**US corn, soybeans and wheat: by county.** Ten state seasons cannot support more than one
predictor, but counties give hundreds of observations:

> yield, % from the county's own trend = a + b NDVI + c heat + d rain + e rain²

- Heat is degree days above 29 °C and rain is the total, both from NASA POWER, over the same
  key months as NDVI. The months are fixed in advance from crop biology.
- Each predictor is measured from that county's own average. One equation per crop, weighted
  by harvested area.
- Counties share a summer, so a hundred counties are **not** a hundred tests. Each score
  leaves out a whole year in every state, and the permutation test shuffles whole years.
- County predictions are added up and judged at state level, against the trend and USDA.
- The model with NDVI and weather was chosen before any result was seen. NDVI alone, weather
  alone, and weather since 2000 are reported beside it, never picked from.

**Mato Grosso and Buenos Aires: by region.** One predictor, mean NDVI in the key months,
against detrended yield from CONAB and Argentina's agriculture ministry.

Both must remove at least 10% of the trend's squared error, leaving out the season tested,
hold up against random shuffles, and survive correction across regions (q <= 0.10).

## Would it pay?

`quantagri_backtest.py` makes one trade a year in corn and in soybeans, from mid-September,
when the key months and USDA's September forecast are in, to mid-October, after the next
report. It trades the gap between the model and USDA, refitted on earlier years only, and
charges 0.2%. It also trades on the final yield, which nobody had: if that does not pay, no
yield forecast can pay this way.

The price series is Yahoo's continuous front contract, which is the new-crop contract for
the whole trade. There is one trade a year, so the test is weak. Wheat is left out because
its contract rolls inside the window.

## Signal

A signal also needs the key months to be complete. The chance that yield ends above
the benchmark comes from the prediction error, and 65% is needed either way.

**Direction is the price direction.** Yield above the benchmark is more supply, which
is bearish: SHORT. Yield below it is LONG. Earlier versions had this backwards.

The model sees the whole last key month, while USDA's forecast of that month saw only its start.
So the model must beat USDA's **next** report where there is one.

Where USDA publishes a forecast, the model must have beaten it over at least eight seasons,
and it is the benchmark. Beating only the trend is not enough: the market already has
USDA's number. Elsewhere the benchmark is the trend, and the signal says so.

The old -4 to +4 conviction score is gone. It counted the same NDVI several times.

## Known limits

- The backtest has too few trades to prove a profit, and ignores slippage beyond its flat cost.
- The states modelled are a large part of the US crop but not the world market.
- The rotation mask misses fields that break the pattern, such as a wet spring switch to soybeans.
- Weather is on a grid of about 50 km and misses local storms. Irrigation is not modelled.
- USDA publishes fewer county yields than it used to, and leaves out counties with few reports.
- The non-US mask is all cropland, not one crop.
- Wheat and non-US masks are fixed (wheat 2008-2021, elsewhere 2021), so new or abandoned fields are missed.
- The tile + window model assumes tiles green up together. Where planting moves
  north over weeks, it only partly corrects for missing tiles.
- NDVI saturates in dense canopy, which weakens it for high-yield corn.
- Ten seasons give little power. A real but modest effect can fail the test.
