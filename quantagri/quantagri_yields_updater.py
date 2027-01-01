"""
QUANTAGRI YIELD UPDATER
-----------------------
Reads state yields from USDA NASS Quick Stats. Needs NASS_API_KEY, which is
free at https://quickstats.nass.usda.gov/api

  official_yields.csv   final yields only, each with its source
  usda_forecasts.csv    what USDA was forecasting in each month of the season,
                        which is the benchmark a signal has to beat

Regions without a state-level feed are entered by hand in official_yields.csv.
Rows without a `source` are ignored everywhere.
"""
import argparse
import os
import re
import sys

import pandas as pd
import requests

from quantagri_commodity_config import COMMODITY_SEASONS

URL = "https://quickstats.nass.usda.gov/api/api_GET/"
FIRST_YEAR = 2000     # a longer record than the imagery steadies the yield trend
SOURCE = "USDA NASS Quick Stats"
SERIES = {
    "corn":  "CORN, GRAIN - YIELD, MEASURED IN BU / ACRE",
    "soy":   "SOYBEANS - YIELD, MEASURED IN BU / ACRE",
    "wheat": "WHEAT, WINTER - YIELD, MEASURED IN BU / ACRE",
}
# Whole states only. Part-states such as South Texas must not get a state figure.
STATES = {"iowa_us": "IA", "illinois_us": "IL", "indiana_us": "IN", "minnesota_us": "MN", "nebraska_us": "NE",
          "ohio_us": "OH", "kansas_us": "KS", "oklahoma_us": "OK", "colorado_us": "CO"}
# Before these dates Quick Stats already has a "YEAR" figure, but it is only the last forecast.
# (years after the crop year, month, day)
FINAL_FROM = {"corn": (1, 1, 20), "soy": (1, 1, 20), "wheat": (0, 10, 5)}
MONTHS = {m: i for i, m in enumerate("JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split(), 1)}


def parse(records: list) -> tuple[dict, dict]:
    """({year: final yield}, {(year, month): forecast}). Withheld values are skipped."""
    final, forecast = {}, {}
    for r in records:
        try:
            value = float(str(r["Value"]).replace(",", ""))
        except ValueError:
            continue
        period = r.get("reference_period_desc", "")
        ahead = re.fullmatch(r"YEAR - ([A-Z]{3}) FORECAST", period)
        if period == "YEAR":
            final[int(r["year"])] = value
        elif ahead and ahead[1] in MONTHS:
            forecast[int(r["year"]), MONTHS[ahead[1]]] = value
    return final, forecast


def fetch(short_desc: str, state: str, key: str) -> list:
    try:
        resp = requests.get(URL, timeout=60, params={
            "key": key, "source_desc": "SURVEY", "agg_level_desc": "STATE", "state_alpha": state,
            "short_desc": short_desc, "year__GE": FIRST_YEAR, "format": "JSON"})
        resp.raise_for_status()
        return resp.json()["data"]
    except (requests.RequestException, KeyError, ValueError) as e:
        # Type only: the message of a requests error contains the URL and the key
        raise RuntimeError(f"NASS request failed for {state}: {type(e).__name__}") from None


def update(yields: pd.DataFrame, forecasts: pd.DataFrame, commodity: str, region: str, records: list,
           today: str = None) -> tuple:
    """Replace everything held for one region with what NASS publishes."""
    final, ahead = parse(records)
    later, month, day = FINAL_FROM[commodity]
    now = pd.Timestamp(today) if today else pd.Timestamp.now()
    final = {y: v for y, v in final.items() if now >= pd.Timestamp(y + later, month, day)}
    if not final:
        raise RuntimeError(f"NASS returned no final yields for {commodity}/{region}")
    here = lambda df: (df["commodity"] == commodity) & (df["region_id"] == region)
    new_y = pd.DataFrame([{"commodity": commodity, "region_id": region, "year": y, "official_yield": v, "source": SOURCE}
                          for y, v in final.items()])
    new_f = pd.DataFrame([{"commodity": commodity, "region_id": region, "year": y, "month": m, "forecast": v}
                          for (y, m), v in ahead.items()], columns=forecasts.columns)
    join = lambda old, new: new if old.empty else old if new.empty else pd.concat([old, new], ignore_index=True)
    return join(yields[~here(yields)], new_y), join(forecasts[~here(forecasts)], new_f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--yields_csv", default="official_yields.csv")
    p.add_argument("--forecasts_csv", default="usda_forecasts.csv")
    a = p.parse_args()
    key = os.environ.get("NASS_API_KEY")
    if not key:
        print("NASS_API_KEY is not set: yields left as they are.")
        sys.exit(0)
    yields = pd.read_csv(a.yields_csv)
    if "source" not in yields:
        yields["source"] = ""
    columns = ["commodity", "region_id", "year", "month", "forecast"]
    forecasts = pd.read_csv(a.forecasts_csv) if os.path.exists(a.forecasts_csv) else pd.DataFrame(columns=columns)
    for season in COMMODITY_SEASONS:
        commodity, region = season.commodity, season.region_id
        if commodity not in SERIES or region not in STATES:
            continue
        yields, forecasts = update(yields, forecasts, commodity, region, fetch(SERIES[commodity], STATES[region], key))
        print(f"{commodity}/{region}: updated")
    yields.sort_values(["commodity", "region_id", "year"]).to_csv(a.yields_csv, index=False)
    forecasts.sort_values(["commodity", "region_id", "year", "month"]).to_csv(a.forecasts_csv, index=False)
