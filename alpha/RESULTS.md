# Result: no added information. Stopped at stage 1

Run on 1 January 2027 under [PREREGISTRATION.md](PREREGISTRATION.md), with no deviations.
Development years to 2021. **The 2022-2026 holdout was not opened and no trade was tested.**

| Test | Error removed by adding NDVI | Needed | p, after Holm | Passed |
|---|---|---|---|---|
| A. Weekly change in crop ratings (357 state-weeks, 12 years) | 1.1% | 3% | 0.081 | No |
| B. USDA's May yield forecast (33 state-years) | -9.4% (worse) | 10% | 0.594 | No |
| C. Abandoned acres (33 state-years) | 1.4% | 10% | 0.258 | No |

**Why.** NDVI does follow the crop: its correlation with the May forecast is 0.60. But USDA's own
weekly rating, already public, correlates at 0.79, and once that is known NDVI adds nothing. The
ratings and spring rain alone remove 59% of the error in the May forecast. Weekly rating changes
are close to unpredictable: even the baseline does worse than guessing no change.

**What this does not show.** Tests B and C have 11 years, so a small effect could be missed. It
covers MODIS NDVI in three states with free weather data. It says nothing about finer imagery,
thermal or radar data, or other crops.

**The holdout is still unused.** A new idea can be tested on it once, if its rules are written
down first. Retrying variations of this one until something passes would make that worthless.
