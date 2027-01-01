"""
QUANTAGRI LIVE MONITOR
----------------------
Runs daily. For each region in season, measures the newest windows and writes:
  quantagri_live/quantagri_live_results.csv   one row per region and day
  quantagri_live/quantagri_composites.csv     the full season series, rewritten
  quantagri_live/quantagri_live_alerts.csv    unusual velocity, once per window

    python quantagri_live_monitor.py --commodities soy
    python quantagri_live_monitor.py --commodities wheat --dry_run
"""
import argparse
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from quantagri_commodity_config import COMMODITY_SEASONS, get_season_date_range
from quantagri_imagery import METHOD_VERSION, season_series
from quantagri_stats import anomaly, current_method, month_of

RESULTS, COMPOSITES, ALERTS = "quantagri_live_results.csv", "quantagri_composites.csv", "quantagri_live_alerts.csv"
ALERT_P = 0.05


def active_seasons(today: str) -> list:
    """(season, first day, last day) for every region in season today."""
    out, year = [], int(today[:4])
    for season in COMMODITY_SEASONS:
        for y in (year, year - 1):
            first, last = get_season_date_range(season, y)
            if first <= today <= last:
                out.append((season, first, last))
                break
    return out


def summarise(season, first: str, last: str, today: str, series: pd.DataFrame, run_time: str) -> dict:
    """One row for the results file. Season statistics use settled windows only."""
    num = lambda v, d: round(float(v), d) if pd.notna(v) else None
    settled = series[~series["provisional"].astype(bool)]
    now, length = series.iloc[-1], (pd.Timestamp(last) - pd.Timestamp(first)).days
    days = (pd.Timestamp(today) - pd.Timestamp(first)).days
    peak = settled.loc[settled["NDVI"].idxmax()] if len(settled) else None
    return {
        "run_timestamp": run_time, "as_of_date": today, "commodity": season.commodity, "region_id": season.region_id,
        "season_start": first, "season_year": int(first[:4]), "days_into_season": days,
        "season_pct_elapsed": round(min(100 * days / length, 100), 1), "n_composites_to_date": len(series),
        "latest_composite_date": f"{now['time']:%Y-%m-%d}", "provisional": bool(now["provisional"]),
        "current_ndvi": num(now["NDVI"], 4), "current_ndvi_se": num(now["NDVI_se"], 4),
        "current_lswi": num(now["LSWI"], 4), "current_ndvi_velocity": num(now["NDVI_velocity"], 5),
        "coverage": num(now["coverage"], 3), "n_tiles": int(now["n_tiles"]),
        "peak_ndvi": num(peak["NDVI"], 4) if peak is not None else None,
        "peak_ndvi_date": f"{peak['time']:%Y-%m-%d}" if peak is not None else None,
        "method_version": METHOD_VERSION,
    }


def composite_rows(row: dict, series: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "commodity": row["commodity"], "region_id": row["region_id"], "season_year": row["season_year"],
        "composite_date": series["time"].dt.strftime("%Y-%m-%d"), "ndvi": series["NDVI"].round(4),
        "ndvi_se": series["NDVI_se"].round(4), "lswi": series["LSWI"].round(4),
        "ndvi_velocity": series["NDVI_velocity"].round(5), "coverage": series["coverage"].round(3),
        "provisional": series["provisional"], "run_timestamp": row["run_timestamp"], "method_version": METHOD_VERSION,
    })


def velocity_alert(row: dict, series: pd.DataFrame, history: pd.DataFrame) -> dict | None:
    """
    Fires when the newest settled velocity is unusual for that month in that
    region. A fixed threshold would fire every spring: fast green-up is normal.
    """
    s = series[~series["provisional"].astype(bool)].dropna(subset=["NDVI_velocity"])
    if s.empty or history.empty:
        return None
    last = s.iloc[-1]
    month = month_of([last["time"]]).dt.month.iloc[0]
    past = history[(history["commodity"] == row["commodity"]) & (history["region_id"] == row["region_id"]) &
                   (history["month"] == month) & (history["season_year"] != row["season_year"])]
    z, p = anomaly(last["NDVI_velocity"], past["velocity_mean"])
    if not p < ALERT_P:
        return None
    return {
        "timestamp": row["run_timestamp"], "commodity": row["commodity"], "region_id": row["region_id"],
        "alert": f"VELOCITY_{'FAST' if z > 0 else 'SLOW'}: {row['commodity']}/{row['region_id']} "
                 f"{last['NDVI_velocity']:+.4f} NDVI a day, z = {z:+.1f} against {past['velocity_mean'].notna().sum()} "
                 f"seasons, as of {last['time']:%Y-%m-%d}",
        "as_of_date": row["as_of_date"], "current_ndvi_velocity": round(float(last["NDVI_velocity"]), 5),
    }


def append(new: pd.DataFrame, path: str, replace: list = None) -> None:
    """Add rows, first dropping any with the same `replace` keys."""
    if os.path.exists(path):
        old = pd.read_csv(path)
        if replace:
            same = old[replace].astype(str).agg("|".join, axis=1).isin(new[replace].astype(str).agg("|".join, axis=1))
            old = old[~same]
        new = pd.concat([old, new], ignore_index=True) if len(old) else new
    new.to_csv(path, index=False)


def run(commodities, output_dir: str, historical_csv: str, dry_run: bool = False, today: str = None) -> int:
    now = datetime.now(timezone.utc)
    today, run_time = today or f"{now:%Y-%m-%d}", f"{now:%Y-%m-%d %H:%M} UTC"
    history = current_method(pd.read_csv(historical_csv)) if os.path.exists(historical_csv) else pd.DataFrame()
    todo = [a for a in active_seasons(today) if not commodities or a[0].commodity in commodities]
    print(f"{today}: {len(todo)} regions in season")
    os.makedirs(output_dir, exist_ok=True)
    failed = 0
    for season, first, last in todo:
        print(f"\n{season.label}", flush=True)
        try:
            series = season_series(season, first, today, save=not dry_run)
        except Exception as e:
            failed += 1
            print(f"  FAILED: {type(e).__name__}: {e}", flush=True)
            continue
        if series.empty:
            print("  Nothing clear enough to measure yet")
            continue
        row = summarise(season, first, last, today, series, run_time)
        alert = velocity_alert(row, series, history)
        se = row["current_ndvi_se"]
        print(f"  NDVI {row['current_ndvi']}{f' ± {se}' if se else ''} from {row['n_tiles']} tiles, "
              f"{row['coverage']:.0%} of crop area{', provisional' if row['provisional'] else ''}")
        if alert:
            print(f"  ALERT {alert['alert']}")
        if dry_run:
            print(series.round(4).to_string(index=False))
            continue
        append(pd.DataFrame([row]), os.path.join(output_dir, RESULTS))
        append(composite_rows(row, series), os.path.join(output_dir, COMPOSITES), ["commodity", "region_id", "season_year"])
        if alert:
            append(pd.DataFrame([alert]), os.path.join(output_dir, ALERTS))
    return failed


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--commodities", nargs="+")
    p.add_argument("--output_dir", default="quantagri_live")
    p.add_argument("--historical_csv", default="quantagri_historical/quantagri_monthly_ALL.csv")
    p.add_argument("--dry_run", action="store_true", help="Measure and print, write nothing but the tile panel")
    a = p.parse_args()
    bad = run(a.commodities, a.output_dir, a.historical_csv, a.dry_run)
    sys.exit(f"{bad} regions failed" if bad else 0)
