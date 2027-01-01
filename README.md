# QuantAg

Daily Sentinel-2 crop monitoring for ten regions, with a strict test of whether
it predicts yield. Dashboard: https://quantag-sable.vercel.app

Read [METHODS.md](METHODS.md) before using any number here.

## First run

Everything was re-based on method version 3, so past seasons must be measured once.

1. **Actions > QuantAgri Historical Seasons > Run workflow.** Measures 2016-2025 for
   all regions in parallel. Re-run it if a region fails: finished seasons are skipped.
2. Add a free [NASS key](https://quickstats.nass.usda.gov/api) as the repository secret
   `NASS_API_KEY`, then run **QuantAgri Monthly Analysis**. This fills yields and USDA
   forecasts for Iowa, Illinois and Kansas.
3. For other regions, enter yields in `official_yields.csv` with their `source`.
   `year` is the year the season **starts**, so Mato Grosso 2016/17 is 2016.

Until then the dashboard shows older data, marked as not comparable, and withholds signals.

## Workflows

| Workflow | When | What |
|---|---|---|
| Daily Monitor | 06:00 UTC | Measures regions in season, scores signals, opens an issue for a new signal or unusual velocity |
| Historical Seasons | By hand | Measures past seasons |
| Monthly Analysis | 1st, 08:00 UTC | Updates yields, tests anomalies and correlations |

Actions needs **Settings > Actions > General > Workflow permissions > Read and write**.

## Code

| File in `quantagri/` | Role |
|---|---|
| `quantagri_imagery.py` | Crop masks, tile panel, cloud screening, regional estimate |
| `quantagri_commodity_config.py` | Regions and seasons |
| `quantagri_live_monitor.py` | Daily run |
| `quantagri_historical_monthly.py` | Past seasons |
| `quantagri_stats.py` | Small-sample tests |
| `quantagri_yield_model.py` | Yield model and signal |
| `quantagri_monthly_analysis.py` | Monthly report |
| `quantagri_yields_updater.py` | USDA yields and forecasts |
| `quantagri_merge_live.py` | Combines the daily jobs |

`web/` is the Next.js dashboard. `tests/` runs offline with `pytest tests`.

## Data

| Path | Content |
|---|---|
| `quantagri_tiles/` | NDVI per tile and window. Everything else can be rebuilt from it |
| `quantagri_panel/` | The fixed tiles for each region |
| `quantagri_historical/` | Monthly means of past seasons |
| `quantagri_live/quantagri_composites.csv` | Current season, with standard errors |
| `quantagri_live/quantagri_live_results.csv` | One row per region and day |
| `quantagri_live/quantagri_signal_scorecard.csv` | Signal, or why it is withheld |
| `quantagri_analysis/` | Monthly report and tables |
| `official_yields.csv`, `usda_forecasts.csv` | Yields and the USDA benchmark |

Rows without `method_version` 3 come from the first method and are kept only for display.

## Dashboard

Import the repository in Vercel. The root `vercel.json` points it at `web/`. Locally:
`npm install && npm run dev`. `npm run snapshot --workspace web` refreshes the stored
copy used when GitHub cannot be reached. Set `QUANTAG_DATA_BASE` to read from elsewhere.
