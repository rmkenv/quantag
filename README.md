# QuantAg

Daily Sentinel-2 crop monitoring for 17 regions, with a strict test of whether
it predicts yield, plus market prices and weekly newsletters. Dashboard: https://quantag-sable.vercel.app

Read [METHODS.md](METHODS.md) before using any number here.

This is the main QuantAgri repository. It took over from `rmkenv/quantagri2` on 1 January 2027.
Every NDVI file in that repository was simulated, so none of its NDVI, signals, crop newsletters
or podcast scripts were brought here. Its prices and remote sensing news are real and were.

## First run

Everything was re-based on method version 3, so past seasons must be measured once.

1. **Actions > QuantAgri Historical Seasons > Run workflow.** Measures 2016-2025 for
   all active regions in parallel. Re-run it if a region fails: finished seasons are skipped.
2. Add a free [NASS key](https://quickstats.nass.usda.gov/api) as the repository secret
   `NASS_API_KEY`, then run **QuantAgri Weekly Analysis**. This fills yields, weather and USDA
   forecasts for the nine US states covered (corn, soy and winter wheat).
3. Ten more regions are configured but paused, because they have no sourced yields to be tested
   against. To restart one, add yields with their `source` to `official_yields.csv` and add the
   region to `TESTABLE_ABROAD` in the region config.
4. Add the secrets `OLLAMA_API_KEY` and `GNEWS_API_KEY` for the newsletters.

Until then the dashboard shows older data, marked as not comparable, and withholds signals.

## Workflows

| Workflow | When | What |
|---|---|---|
| Daily Monitor | 06:00 UTC | Measures regions in season, scores signals, fetches prices, opens an issue for a new signal or unusual velocity |
| Historical Seasons | By hand | Measures past seasons |
| Weekly Analysis | Monday 08:00 UTC | Updates yields and weather, scores the models, runs the backtest |
| Publications | Friday 22:00 and 23:00 UTC, 1st 10:00 | Remote sensing digest, crop newsletter, podcast script. The crop newsletter stops if nothing was measured |

Actions needs **Settings > Actions > General > Workflow permissions > Read and write**.

## Code

| File in `quantagri/` | Role |
|---|---|
| `quantagri_imagery.py` | Crop masks, tile panel, cloud screening, regional estimate |
| `quantagri_commodity_config.py` | Regions and seasons |
| `quantagri_live_monitor.py` | Daily run |
| `quantagri_historical_monthly.py` | Past seasons |
| `quantagri_stats.py` | Small-sample tests |
| `quantagri_rotation.py` | Which fields carry corn or soybeans each year |
| `quantagri_weather.py` | Heat and rain from NASA POWER |
| `quantagri_county_model.py` | County yield model |
| `quantagri_yield_model.py` | Signal, and the model for regions without counties |
| `quantagri_forecast_log.py` | Writes each forecast to `forecasts.csv` once, before harvest |
| `quantagri_backtest.py` | Would it have made money? |
| `quantagri_monthly_analysis.py` | Monthly report |
| `quantagri_yields_updater.py` | Yields from USDA, CONAB and Argentina, and USDA forecasts |
| `quantagri_merge_live.py` | Combines the daily jobs |

`scripts/` holds prices, the signal file, newsletters and the podcast script. A language model
writes the prose only. It never sets a direction or a confidence.

`alpha/` tests whether there is a tradable edge in Plains wheat. Its rules were fixed first, in
[alpha/PREREGISTRATION.md](alpha/PREREGISTRATION.md).

`climatewire/` is the separate drought, fire, heat and water code that lived in `quantagri2`.
It is unchanged and no workflow runs it.

`web/` is the Next.js dashboard. `tests/` runs offline with `pytest tests`.

## Data

| Path | Content |
|---|---|
| `quantagri_tiles/` | NDVI per tile and window. Everything else can be rebuilt from it |
| `quantagri_counties/` | NDVI per US county and window |
| `county_yields.csv`, `quantagri_weather/` | Inputs of the county model |
| `quantagri_panel/` | The fixed tiles for each region |
| `quantagri_historical/` | Monthly means of past seasons |
| `quantagri_live/quantagri_composites.csv` | Current season, with standard errors |
| `quantagri_live/quantagri_live_results.csv` | One row per region and day |
| `quantagri_live/quantagri_signal_scorecard.csv` | Signal, or why it is withheld |
| `quantagri_analysis/` | Monthly report and tables |
| `data/` | Prices, news, newsletters and the signal file they read |
| `official_yields.csv`, `usda_forecasts.csv` | Yields and the USDA benchmark |

Rows without `method_version` 3 come from the first method and are kept only for display.

## Dashboard

Import the repository in Vercel. The root `vercel.json` points it at `web/`. Locally:
`npm install && npm run dev`. `npm run snapshot --workspace web` refreshes the stored
copy used when GitHub cannot be reached. Set `QUANTAG_DATA_BASE` to read from elsewhere.

## License

`LICENSE.txt` covers this repository. `scripts/` and `climatewire/` came from `quantagri2` under
the MIT license in `LICENSE-quantagri2.txt`.
