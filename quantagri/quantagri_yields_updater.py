"""
QUANTAGRI YIELD UPDATER
-----------------------
Reads yields from USDA NASS Quick Stats, CONAB (Brazil) and Argentina's
agriculture ministry. NASS needs NASS_API_KEY, free at
https://quickstats.nass.usda.gov/api

  official_yields.csv   final yields only, each with its source
  usda_forecasts.csv    what USDA was forecasting in each month of the season,
                        which is the benchmark a signal has to beat
  county_yields.csv     US county yields and harvested area, for the county model

Regions without a feed are entered by hand in official_yields.csv.
Rows without a `source` are ignored everywhere.
"""
import argparse
import io
import os
import re
import sys

import pandas as pd
import requests

from quantagri_commodity_config import ACTIVE_SEASONS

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
AREAS = {"corn": "CORN, GRAIN - ACRES HARVESTED", "soy": "SOYBEANS - ACRES HARVESTED", "wheat": "WHEAT, WINTER - ACRES HARVESTED"}
COUNTY_COLUMNS = ["commodity", "region_id", "fips", "year", "yield", "harvested_acres"]
CONAB_URL = "https://portaldeinformacoes.conab.gov.br/downloads/arquivos/SerieHistoricaGraos.txt"
ARGENTINA = ("https://datos.magyp.gob.ar/api/3/action/package_search", "https://datos.gob.ar/api/3/action/package_search")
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


def fetch(short_desc: str, state: str, key: str, level: str = "STATE") -> list:
    try:
        resp = requests.get(URL, timeout=60, params={
            "key": key, "source_desc": "SURVEY", "agg_level_desc": level, "state_alpha": state,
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



# ---------------------------------------------------------------------------
# COUNTIES
# ---------------------------------------------------------------------------

def parse_counties(yields: list, areas: list, commodity: str, region: str) -> pd.DataFrame:
    """One row per county and year. NASS lumps small counties together: those have no location and are dropped."""
    def table(records, name):
        rows = {}
        for r in records:
            if r.get("reference_period_desc") != "YEAR" or not str(r.get("county_code", "")).isdigit() or r["county_code"] == "998":
                continue
            try:
                rows[int(r["state_fips_code"] + r["county_code"]), int(r["year"])] = float(str(r["Value"]).replace(",", ""))
            except ValueError:
                continue
        return pd.Series(rows, name=name, dtype=float)
    d = pd.concat([table(yields, "yield"), table(areas, "harvested_acres")], axis=1).dropna(subset=["yield"])
    if d.empty:
        return pd.DataFrame(columns=COUNTY_COLUMNS)
    d.index = pd.MultiIndex.from_tuples(d.index, names=["fips", "year"])
    return d.reset_index().assign(commodity=commodity, region_id=region)[COUNTY_COLUMNS]


# ---------------------------------------------------------------------------
# BRAZIL AND ARGENTINA
# ---------------------------------------------------------------------------

def parse_conab(text: str) -> pd.DataFrame:
    """Mato Grosso soybeans and second-crop corn, t/ha, by the year our season starts."""
    d = pd.read_csv(io.StringIO(text), sep=";", dtype=str)
    d.columns = [c.strip().lower() for c in d.columns]
    d = d.apply(lambda c: c.str.strip())
    d = d[d["uf"] == "MT"]
    number = lambda c: pd.to_numeric(d[c].str.replace(",", ".", regex=False), errors="coerce")
    d = d.assign(area=number("area_plantada_mil_ha"), prod=number("producao_mil_t"), first=d["ano_agricola"].str[:4].astype(int))
    second = d["dsc_safra_previsao"].str.contains("2", na=False)
    out = []
    for commodity, rows, shift in (("soy", d[d["produto"].str.upper().str.startswith("SOJA")], 0),
                                   ("corn", d[d["produto"].str.upper().str.startswith("MILHO") & second], 1)):
        g = rows.groupby("first")[["area", "prod"]].sum()
        g = g[(g["area"] > 0) & (g["prod"] > 0) & (g.index >= FIRST_YEAR)]
        out.append(pd.DataFrame({"commodity": commodity, "region_id": "mato_grosso_br", "year": g.index + shift,
                                 "official_yield": (g["prod"] / g["area"]).round(3), "source": "CONAB historical series",
                                 "_harvest": g.index + 1}))
    return pd.concat(out, ignore_index=True)


def parse_argentina(text: str) -> pd.DataFrame:
    """Buenos Aires province soybeans, t/ha. Departments are added up. The last two campaigns are provisional."""
    d = pd.read_csv(io.StringIO(text))
    d.columns = [c.strip().lower() for c in d.columns]
    col = lambda *words: next(c for c in d.columns if all(w in c for w in words))
    d = d[d[col("provincia", "nombre")].str.strip().str.upper() == "BUENOS AIRES"]
    year = d[col("anio")] if any("anio" in c for c in d.columns) else d[col("campa")]
    g = d.assign(y=year.astype(str).str[:4].astype(int), a=pd.to_numeric(d[col("cosechada")], errors="coerce"),
                 p=pd.to_numeric(d[col("produccion")], errors="coerce")).groupby("y")[["a", "p"]].sum()
    g = g[(g["a"] > 0) & (g["p"] > 0)].iloc[:-2]
    g = g[g.index >= FIRST_YEAR]
    return pd.DataFrame({"commodity": "soy", "region_id": "buenos_aires_ar", "year": g.index,
                         "official_yield": (g["p"] / g["a"]).round(3).to_numpy(), "source": "Argentina, agriculture ministry"})


def get(url: str, **params) -> requests.Response:
    r = requests.get(url, params=params, timeout=180, headers={"User-Agent": "Mozilla/5.0 (QuantAgri yield updater)"})
    r.raise_for_status()
    return r


def brazil(today: str = None) -> pd.DataFrame:
    raw = get(CONAB_URL).content
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    d, now = parse_conab(text), pd.Timestamp(today) if today else pd.Timestamp.now()
    # CONAB closes a season with its September survey
    return d[[now >= pd.Timestamp(y, 10, 1) for y in d["_harvest"]]].drop(columns="_harvest")


def argentina() -> pd.DataFrame:
    """Soybean series by department, from the ministry's own portal, else the national one."""
    errors = []
    for url in ARGENTINA:
        try:
            sets = get(url, q="soja siembra cosecha rendimiento", rows=20).json()["result"]["results"]
            files = [r for d in sets if "soja" in d["title"].lower() for r in d["resources"] if r["format"].upper() == "CSV"]
            for r in files:
                name = r["name"].lower()
                if "1ra" in name or "2da" in name:
                    continue
                text = get(r["url"]).content.decode("utf-8-sig", "replace")
                if "departamento" in text[:400].lower():
                    return parse_argentina(text)
            errors.append(f"{len(files)} soybean files, none by department")
        except Exception as e:
            errors.append(f"{type(e).__name__} {str(e)[:120]}")
    raise RuntimeError("; ".join(errors))


def replace_region(yields: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Replace everything held for these regions with the official figures."""
    for (commodity, region), rows in new.groupby(["commodity", "region_id"]):
        yields = yields[~((yields["commodity"] == commodity) & (yields["region_id"] == region))]
        yields = pd.concat([yields, rows], ignore_index=True)
    return yields


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--yields_csv", default="official_yields.csv")
    p.add_argument("--forecasts_csv", default="usda_forecasts.csv")
    p.add_argument("--counties_csv", default="county_yields.csv")
    a = p.parse_args()
    yields = pd.read_csv(a.yields_csv)
    if "source" not in yields:
        yields["source"] = ""
    failed = []

    for name, read in (("Brazil", brazil), ("Argentina", argentina)):
        try:
            new = read()
            yields = replace_region(yields, new)
            for (c, r), g in new.groupby(["commodity", "region_id"]):
                print(f"{c}/{r}: {len(g)} seasons, {g['year'].min()} to {g['year'].max()}, last {g['official_yield'].iloc[-1]} t/ha")
        except Exception as e:
            failed.append(name)
            print(f"{name}: not updated. {type(e).__name__}: {str(e)[:200]}")

    key = os.environ.get("NASS_API_KEY")
    if key:
        columns = ["commodity", "region_id", "year", "month", "forecast"]
        forecasts = pd.read_csv(a.forecasts_csv) if os.path.exists(a.forecasts_csv) else pd.DataFrame(columns=columns)
        counties = []
        for season in ACTIVE_SEASONS:
            commodity, region = season.commodity, season.region_id
            if commodity not in SERIES or region not in STATES:
                continue
            state = STATES[region]
            yields, forecasts = update(yields, forecasts, commodity, region, fetch(SERIES[commodity], state, key))
            counties.append(parse_counties(fetch(SERIES[commodity], state, key, "COUNTY"), fetch(AREAS[commodity], state, key, "COUNTY"),
                                           commodity, region))
            print(f"{commodity}/{region}: updated, {len(counties[-1])} county figures")
        forecasts.sort_values(["commodity", "region_id", "year", "month"]).to_csv(a.forecasts_csv, index=False)
        pd.concat(counties).sort_values(["commodity", "region_id", "fips", "year"]).to_csv(a.counties_csv, index=False)
    else:
        print("NASS_API_KEY is not set: US yields left as they are.")
    yields.sort_values(["commodity", "region_id", "year"]).to_csv(a.yields_csv, index=False)
    if failed:
        print(f"::warning::Yields not updated for {', '.join(failed)}")
