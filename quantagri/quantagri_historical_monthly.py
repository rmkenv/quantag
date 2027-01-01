"""
QUANTAGRI HISTORICAL SEASONS
----------------------------
Measures past seasons with the current method and writes monthly means to
quantagri_historical/. Safe to re-run: finished seasons are skipped, and each
season is saved as soon as it is measured.

    python quantagri_historical_monthly.py --commodities wheat --start_year 2016 --end_year 2025
"""
import argparse
import glob
import os
import sys

import pandas as pd

from quantagri_commodity_config import COMMODITY_SEASONS, get_season_date_range
from quantagri_imagery import METHOD_VERSION, season_series
from quantagri_stats import current_method, month_of

COLUMNS = ["commodity", "region_id", "season_year", "year", "month", "month_label",
           "ndvi_mean", "ndvi_max", "ndvi_se", "lswi_mean", "velocity_mean", "coverage",
           "n_composites", "method_version"]


def monthly(series: pd.DataFrame, season, year: int) -> pd.DataFrame:
    """Mean of the settled windows whose midpoint falls in each month."""
    s = series[~series["provisional"].astype(bool)].copy()
    mid = month_of(s["time"]).to_numpy()
    s["year"], s["month"] = pd.DatetimeIndex(mid).year, pd.DatetimeIndex(mid).month
    g = s.groupby(["year", "month"])
    out = g.agg(ndvi_mean=("NDVI", "mean"), ndvi_max=("NDVI", "max"), ndvi_se=("NDVI_se", "mean"),
                lswi_mean=("LSWI", "mean"), velocity_mean=("NDVI_velocity", "mean"),
                coverage=("coverage", "mean"), n_composites=("NDVI", "size")).reset_index()
    out["commodity"], out["region_id"], out["season_year"] = season.commodity, season.region_id, year
    out["month_label"] = pd.to_datetime(out[["year", "month"]].assign(day=1)).dt.strftime("%b %Y")
    out["method_version"] = METHOD_VERSION
    return out[COLUMNS].round({"ndvi_mean": 4, "ndvi_max": 4, "ndvi_se": 4, "lswi_mean": 4, "velocity_mean": 5, "coverage": 3})


def save_season(rows: pd.DataFrame, path: str) -> None:
    """Replace the season. Rows from older methods go once any new ones exist."""
    if os.path.exists(path):
        old = current_method(pd.read_csv(path))
        rows = pd.concat([old[~old["season_year"].isin(rows["season_year"])], rows], ignore_index=True)
    rows.sort_values(["season_year", "year", "month"]).reindex(columns=COLUMNS).to_csv(path, index=False)


def write_combined(folder: str) -> None:
    parts = [f for f in sorted(glob.glob(f"{folder}/quantagri_monthly_*.csv")) if not f.endswith("_ALL.csv")]
    if parts:
        pd.concat([pd.read_csv(f) for f in parts], ignore_index=True).to_csv(f"{folder}/quantagri_monthly_ALL.csv", index=False)


def run(commodities, regions, start_year: int, end_year: int, folder: str, today: str) -> int:
    os.makedirs(folder, exist_ok=True)
    failed = 0
    for season in COMMODITY_SEASONS:
        if (commodities and season.commodity not in commodities) or (regions and season.region_id not in regions):
            continue
        path = f"{folder}/quantagri_monthly_{season.commodity}_{season.region_id}.csv"
        done = set(current_method(pd.read_csv(path))["season_year"]) if os.path.exists(path) else set()
        for year in range(start_year, end_year + 1):
            first, last = get_season_date_range(season, year)
            if year in done or last >= today:
                continue
            print(f"\n{season.label}, season from {year}", flush=True)
            try:
                rows = monthly(season_series(season, first, last, as_of=today), season, year)
            except Exception as e:
                failed += 1
                print(f"  FAILED: {type(e).__name__}: {e}", flush=True)
                continue
            if rows.empty:
                print("  No usable windows")
                continue
            save_season(rows, path)
            print(f"  Saved {len(rows)} months, coverage {rows.coverage.mean():.0%}", flush=True)
    write_combined(folder)
    return failed


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--start_year", type=int, default=2016)
    p.add_argument("--end_year", type=int, default=2025)
    p.add_argument("--commodities", nargs="+")
    p.add_argument("--regions", nargs="+")
    p.add_argument("--combine_only", action="store_true", help="Rebuild the ALL file and stop")
    p.add_argument("--output_dir", default="quantagri_historical")
    a = p.parse_args()
    if a.combine_only:
        write_combined(a.output_dir)
        sys.exit(0)
    bad = run(a.commodities, a.regions, a.start_year, a.end_year, a.output_dir, pd.Timestamp.now("UTC").strftime("%Y-%m-%d"))
    sys.exit(f"{bad} seasons failed. Re-run to retry only those." if bad else 0)
