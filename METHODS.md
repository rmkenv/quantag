# Methods

How a satellite image becomes a number, and when that number becomes a signal.
Method version 3. Rows measured another way are never compared with these.

## Measurement

| Problem in the earlier method | What is done now |
|---|---|
| ESA added 1000 to all values from processing baseline 04.00 (25 Jan 2022). NDVI fell by about 0.2 | Removed scene by scene, using each scene's own baseline |
| Regions were rectangles of towns, forest, water and every crop | State or province boundary, and only land that grows the crop: USDA crop-frequency layers in the US, ESA WorldCover cropland elsewhere |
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

## Is this month unusual?

The newest complete month is compared with the same month in past seasons using
a prediction interval (Student t, n - 1 degrees of freedom), because the mean and
spread come from few seasons. With five seasons, a plain z-score of 2 happens by
chance about 14% of the time. At least four seasons are required, and results are
corrected for the number of regions tested (Benjamini-Hochberg).

## Does NDVI predict yield?

Ten seasons cannot support a dozen features or a tree ensemble, so the LightGBM,
random forest and isolation forest models are gone. In their place:

- **One predictor**: mean NDVI in key months, fixed in advance from crop biology
  (`yield_months` in the region config). Choosing the month with the best R² guarantees a good-looking R².
- **Detrended target**: yield minus its own linear trend, fitted without the season
  being tested. The trend uses yields from 2000 on where available.
- **Leave one season out** for every score.
- **Skill** is the share of the trend's squared error that NDVI removes. It must
  reach 10%, hold up against 999 random shuffles, and survive correction across
  regions (q <= 0.10).
- Spectral velocity over green-up is scored the same way and reported beside it
  (`velocity_skill`, `velocity_p`). It does not drive the signal.

## Signal

A signal also needs the key months to be complete. The chance that yield ends above
the benchmark comes from the prediction error, and 65% is needed either way.

**Direction is the price direction.** Yield above the benchmark is more supply, which
is bearish: SHORT. Yield below it is LONG. Earlier versions had this backwards.

The benchmark is USDA's forecast for the same month, if the model has beaten that
forecast over at least eight seasons. Otherwise it is the trend, and the signal says so.
A signal against the trend is **not** evidence of a surprise to the market, which
already knows the weather and USDA's numbers.

The old -4 to +4 conviction score is gone. It counted the same NDVI several times.

## Known limits

- No trading backtest. Skill at predicting yield is not profit: prices, costs and
  timing are not modelled.
- One state is a small part of a world market.
- Corn and soy rotate. In Illinois their masks overlap heavily, so their NDVI is
  similar and the two are not independent evidence.
- The non-US mask is all cropland, not one crop.
- Masks are fixed (US 2008-2021, elsewhere 2021), so new or abandoned fields are missed.
- The tile + window model assumes tiles green up together. Where planting moves
  north over weeks, it only partly corrects for missing tiles.
- NDVI saturates in dense canopy, which weakens it for high-yield corn.
- Ten seasons give little power. A real but modest effect can fail the test.
