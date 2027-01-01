"""USDA ratings and acres, daily weather, and futures, for the wheat test. Needs NASS_API_KEY."""
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "quantagri"))
import requests

from quantagri_weather import HOT, URL, cells
from quantagri_yields_updater import fetch

STATES = {"kansas_us": "KS", "oklahoma_us": "OK", "colorado_us": "CO"}
SCALE = {"VERY POOR": 0, "POOR": 25, "FAIR": 50, "GOOD": 75, "EXCELLENT": 100}
DATA = Path(__file__).parent / "data"


def parse_ratings(by_class: dict, region: str) -> pd.DataFrame:
    """{class: records} to one condition index per week. A missing class counts as 0% only if the rest add up."""
    wide = {}
    for name, records in by_class.items():
        for r in records:
            try:
                wide.setdefault(r["week_ending"], {})[name] = float(r["Value"])
            except (ValueError, KeyError):
                continue
    rows = [{"region_id": region, "week_ending": w, "index": sum(SCALE[k] * v for k, v in c.items()) / sum(c.values())}
            for w, c in wide.items() if 97 <= sum(c.values()) <= 103]
    return pd.DataFrame(rows, columns=["region_id", "week_ending", "index"])


def ratings(key: str) -> pd.DataFrame:
    return pd.concat([parse_ratings({c: fetch(f"WHEAT, WINTER - CONDITION, MEASURED IN PCT {c}", st, key) for c in SCALE}, r)
                      for r, st in STATES.items()])


def acres(key: str) -> pd.DataFrame:
    out = []
    for r, st in STATES.items():
        cols = {}
        for name, desc in (("planted", "WHEAT, WINTER - ACRES PLANTED"), ("harvested", "WHEAT, WINTER - ACRES HARVESTED")):
            cols[name] = {int(x["year"]): float(x["Value"].replace(",", "")) for x in fetch(desc, st, key)
                          if x["reference_period_desc"] == "YEAR" and x["Value"].replace(",", "").replace(".", "").isdigit()}
        out.append(pd.DataFrame(cols).rename_axis("year").reset_index().assign(region_id=r))
    return pd.concat(out).dropna()


def daily_weather() -> pd.DataFrame:
    """State averages of daily rain and heat, weighted by each county's wheat acres."""
    c = cells()
    y = pd.read_csv("county_yields.csv")
    w = y[y.commodity == "wheat"].groupby(["region_id", "fips"])["harvested_acres"].mean().reset_index().merge(c, on="fips")
    need = w.drop_duplicates("cell")

    def one(row):
        for attempt in range(5):
            try:
                r = requests.get(URL, timeout=240, params={
                    "parameters": "T2M_MAX,PRECTOTCORR", "community": "AG", "latitude": row.lat_c, "longitude": row.lon_c,
                    "start": "20000101", "end": f"{min(pd.Timestamp.now(), pd.Timestamp(pd.Timestamp.now().year, 7, 1)):%Y%m%d}", "format": "JSON"})
                r.raise_for_status()
                p = r.json()["properties"]["parameter"]
                d = pd.DataFrame({"hot": p["T2M_MAX"], "rain": p["PRECTOTCORR"]})
                return d.where(d > -900).assign(heat=lambda x: (x["hot"] - HOT).clip(lower=0)).assign(cell=row.cell).rename_axis("day").reset_index()
            except (requests.RequestException, KeyError, ValueError):
                if attempt == 4:
                    raise
                import time; time.sleep(10 * 2 ** attempt)

    with ThreadPoolExecutor(4) as pool:
        d = pd.concat(pool.map(one, need.itertuples()))
    acre = w.groupby(["region_id", "cell"])["harvested_acres"].sum().reset_index()
    d = d.dropna().merge(acre, on="cell")
    d["r"], d["h"] = d["rain"] * d["harvested_acres"], d["heat"] * d["harvested_acres"]
    g = d.groupby(["region_id", "day"])[["r", "h", "harvested_acres"]].sum()
    out = pd.DataFrame({"rain": g["r"] / g["harvested_acres"], "heat": g["h"] / g["harvested_acres"]}).round(3).reset_index()
    out["day"] = pd.to_datetime(out["day"], format="%Y%m%d").dt.strftime("%Y-%m-%d")
    return out[out["day"].str[5:7].isin(["02", "03", "04", "05", "06"])]


def futures() -> pd.DataFrame:
    import yfinance as yf
    parts = []
    for name, ticker in (("KC", "KE=F"), ("CHI", "ZW=F")):
        d = yf.download(ticker, start="2000-01-01", progress=False, auto_adjust=False)["Close"].squeeze("columns").dropna()
        parts.append(pd.Series(d.to_numpy(), index=d.index.strftime("%Y-%m-%d"), name=name))
    return pd.concat(parts, axis=1).dropna().rename_axis("date").reset_index()


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    key = os.environ["NASS_API_KEY"]
    for name, get in (("ratings", lambda: ratings(key)), ("acres", lambda: acres(key)), ("weather", daily_weather), ("futures", futures)):
        d = get()
        d.to_csv(DATA / f"{name}.csv", index=False)
        print(f"{name}: {len(d)} rows, {d.iloc[:, 0].iloc[0]} to {d.iloc[:, 0].iloc[-1]}")
