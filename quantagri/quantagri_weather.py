"""
WEATHER FOR THE COUNTY MODEL
----------------------------
Daily temperature and rain from NASA POWER (no key needed), reduced to
monthly totals. Counties that share a weather grid cell share a request, and
a finished year is asked for once only.

  quantagri_weather/monthly.csv   cell, year, month, kdd, rain_mm, days

kdd: killing degree days, heat above 29 C (30 C for soybeans makes no
practical difference, so one threshold is used), from each day's maximum.
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
FIRST_YEAR, HOT = 2000, 29.0
MONTHS = range(3, 10)
PATH = "quantagri_weather/monthly.csv"
COLUMNS = ["cell", "year", "month", "kdd", "rain_mm", "days"]


def cells() -> pd.DataFrame:
    """fips, cell, lat, lon: the grid cell each county centre falls in."""
    found = json.loads(Path(__file__).with_name("us_counties.geojson").read_text())["features"]
    d = pd.DataFrame([f["properties"] for f in found])
    d["lat_c"], d["lon_c"] = (d["lat"] / 0.5).round() * 0.5, (d["lon"] / 0.625).round() * 0.625
    d["cell"] = d["lat_c"].map("{:.1f}".format) + "_" + d["lon_c"].map("{:.3f}".format)
    return d.assign(fips=d["fips"].astype(int))[["fips", "cell", "lat_c", "lon_c"]]


def reduce(daily: dict, cell: str) -> pd.DataFrame:
    """Monthly totals from the service's {parameter: {yyyymmdd: value}}. -999 means missing."""
    d = pd.DataFrame({"hot": daily["T2M_MAX"], "rain": daily["PRECTOTCORR"]})
    d = d[(d["hot"] > -900) & (d["rain"] > -900)]
    when = pd.to_datetime(d.index, format="%Y%m%d")
    d = d.assign(cell=cell, year=when.year, month=when.month, kdd=(d["hot"] - HOT).clip(lower=0))
    d = d[d["month"].isin(MONTHS)]
    return d.groupby(["cell", "year", "month"], as_index=False).agg(kdd=("kdd", "sum"), rain_mm=("rain", "sum"), days=("rain", "size")).round(2)


def fetch(cell: str, lat: float, lon: float, start: int, end: str, tries: int = 5) -> pd.DataFrame:
    for attempt in range(tries):
        try:
            r = requests.get(URL, timeout=180, params={
                "parameters": "T2M_MAX,PRECTOTCORR", "community": "AG", "latitude": lat, "longitude": lon,
                "start": f"{start}0101", "end": end, "format": "JSON"})
            if r.status_code == 429:
                raise requests.HTTPError("429 too many requests")
            r.raise_for_status()
            return reduce(r.json()["properties"]["parameter"], cell)
        except (requests.RequestException, KeyError, ValueError):
            if attempt == tries - 1:
                raise
            time.sleep(10 * 2 ** attempt)


def update(path: str = PATH, today: str = None) -> int:
    now = pd.Timestamp(today) if today else pd.Timestamp.now()
    held = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=COLUMNS)
    # A year is finished once its last month is fully in
    full = held[(held["month"] == max(MONTHS)) & (held["days"] >= 30)].groupby("cell")["year"].max()
    newest = now.year if now.month > min(MONTHS) else now.year - 1
    want = cells().drop_duplicates("cell")
    jobs = [(c.cell, c.lat_c, c.lon_c, int(full.get(c.cell, FIRST_YEAR - 1)) + 1) for c in want.itertuples()]
    jobs = [j for j in jobs if j[3] <= newest]
    print(f"{len(jobs)} of {len(want)} weather cells to fetch")
    got, failed = [], 0

    def one(j):
        try:
            return fetch(*j, end=f"{min(now, pd.Timestamp(newest, 12, 31)):%Y%m%d}")
        except Exception as e:
            print(f"  {j[0]}: {type(e).__name__} {str(e)[:100]}")
            return None

    with ThreadPoolExecutor(4) as pool:
        for d in pool.map(one, jobs):
            if d is None:
                failed += 1
            else:
                got.append(d)
    if got:
        new = pd.concat(got)
        keys = ["cell", "year", "month"]
        both = pd.concat([held, new]).drop_duplicates(keys, keep="last") if len(held) else new
        os.makedirs(os.path.dirname(path), exist_ok=True)
        both.sort_values(keys).to_csv(path, index=False)
    return failed


if __name__ == "__main__":
    bad = update()
    if bad:
        print(f"::warning::{bad} weather cells could not be read. The next run asks for them again.")
    sys.exit(0)
