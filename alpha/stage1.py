"""
Stage 1 of PREREGISTRATION.md: does NDVI beat weather and USDA's last number?

    python alpha/stage1.py             development years, up to 2021
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
DATA, RESULTS = HERE / "data", HERE / "results"
REGIONS = ("kansas_us", "oklahoma_us", "colorado_us")
LAST_DEV, LAST_HOLDOUT = 2021, 2026
AVAILABLE_AFTER = 16 - 1 + 8          # days from a composite's first day until it may be used
MIN_EARLIER, MIN_STATE_COVER = 5, 0.4
DRAWS = 999
TESTS = {
    "A": dict(first=2010, least=0.03, base=["last_change", "level", "rain7", "rain14", "heat7"], ndvi=["z", "dz", "gap"]),
    "B": dict(first=2011, least=0.10, base=["level", "rain_spring"], ndvi=["z"]),
    "C": dict(first=2011, least=0.10, base=["level", "rain_spring", "last_share"], ndvi=["z"]),
}


# ---------------------------------------------------------------------------
# WHAT WAS KNOWN ON A GIVEN DAY
# ---------------------------------------------------------------------------

def ndvi_anomalies(counties: pd.DataFrame, region_of: dict) -> pd.DataFrame:
    """region, year, available, z. Each date is measured against the same satellite and date in earlier years only."""
    d = counties.dropna(subset=["ndvi"])
    d = d[d["cover"] > 0].assign(start=lambda x: pd.to_datetime(x["start"]), region_id=lambda x: x["fips"].map(region_of))
    d["year"], d["doy"], d["w"] = d["start"].dt.year, d["start"].dt.dayofyear, d["area"] * d["cover"]
    total = counties.drop_duplicates("fips").assign(region_id=lambda x: x["fips"].map(region_of)).groupby("region_id")["area"].sum()
    d = d.sort_values("year")
    by = d.groupby(["satellite", "doy", "fips"])["ndvi"]
    d["normal"] = by.transform(lambda s: s.expanding().mean().shift())
    d["n"] = by.cumcount()
    d = d[d["n"] >= 1]
    d["part"], d["got"] = (d["ndvi"] - d["normal"]) * d["w"], d["w"]
    g = d.groupby(["region_id", "satellite", "doy", "year"]).agg(part=("part", "sum"), got=("got", "sum"), start=("start", "first")).reset_index()
    g = g[g["got"] >= MIN_STATE_COVER * g["region_id"].map(total)]
    g["gap"] = g["part"] / g["got"]
    g = g.sort_values("year")
    s = g.groupby(["region_id", "satellite", "doy"])["gap"]
    g["sd"], g["earlier"] = s.transform(lambda x: x.expanding().std().shift()), s.cumcount()
    g = g[g["earlier"] >= MIN_EARLIER - 1]
    g["z"] = g["gap"] / g["sd"]
    g["available"] = g["start"] + pd.Timedelta(days=AVAILABLE_AFTER)
    return g[["region_id", "year", "available", "z"]].sort_values(["region_id", "available"]).reset_index(drop=True)


def newest_ndvi(z: pd.DataFrame, region: str, day: pd.Timestamp) -> tuple:
    """(newest anomaly, its change) using only what was available on `day`."""
    d = z[(z["region_id"] == region) & (z["year"] == day.year) & (z["available"] <= day)]
    if len(d) < 2:
        return np.nan, np.nan
    return d["z"].iloc[-1], d["z"].iloc[-1] - d["z"].iloc[-2]


def slot_of(day: pd.Timestamp) -> int:
    """Week of the spring, 0 from 1 April. Every year has one Sunday in each."""
    return (day - pd.Timestamp(day.year, 4, 1)).days // 7


def rating_levels(r: pd.DataFrame) -> pd.DataFrame:
    """Ratings with their distance from earlier years in the same week, in standard deviations."""
    r = r.assign(day=pd.to_datetime(r["week_ending"])).sort_values("day").reset_index(drop=True)
    r["year"], r["slot"] = r["day"].dt.year, r["day"].map(slot_of)
    s = r.groupby(["region_id", "slot"])["index"]
    mean, sd, n = s.transform(lambda x: x.expanding().mean().shift()), s.transform(lambda x: x.expanding().std().shift()), s.cumcount()
    r["level"] = ((r["index"] - mean) / sd).where(n >= MIN_EARLIER)
    return r


def table_a(ratings: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    r, rows = rating_levels(ratings), []
    w = {k: g.assign(day=pd.to_datetime(g["day"])).set_index("day") for k, g in weather.groupby("region_id")}
    for region, g in r.groupby("region_id"):
        g = g.sort_values("day").reset_index(drop=True)
        for i in range(2, len(g)):
            now, last, before = g.iloc[i], g.iloc[i - 1], g.iloc[i - 2]
            day = now["day"]
            if not (pd.Timestamp(day.year, 4, 1) <= day <= pd.Timestamp(day.year, 6, 15)):
                continue
            if (day - last["day"]).days > 8 or (last["day"] - before["day"]).days > 8:
                continue
            span = lambda a, b, c: w[region].loc[day - pd.Timedelta(days=a):day - pd.Timedelta(days=b), c]
            if len(span(14, 1, "rain")) < 14:
                continue
            rows.append({"region_id": region, "year": day.year, "slot": slot_of(day), "day": day, "target": now["index"] - last["index"],
                         "last_change": last["index"] - before["index"], "level": last["level"],
                         "rain7": span(7, 1, "rain").sum(), "rain14": span(14, 8, "rain").sum(), "heat7": span(7, 1, "heat").sum()})
    return pd.DataFrame(rows).dropna()


def table_bc(ratings, weather, yields, forecasts, acres) -> tuple:
    r = rating_levels(ratings)
    w = weather.assign(day=pd.to_datetime(weather["day"]))
    spring = w[w["day"].dt.month.isin([3, 4])].groupby(["region_id", w["day"].dt.year])["rain"].sum()
    share = acres.assign(share=1 - acres["harvested"] / acres["planted"]).set_index(["region_id", "year"])["share"]
    b, c = [], []
    for region in REGIONS:
        y = yields[(yields["region_id"] == region) & (yields["commodity"] == "wheat")].set_index("year")["official_yield"].sort_index()
        f = forecasts[(forecasts["region_id"] == region) & (forecasts["commodity"] == "wheat") & (forecasts["month"] == 5)].set_index("year")["forecast"]
        for year in range(2000, LAST_HOLDOUT + 1):
            day = pd.Timestamp(year, 5, 5)
            known = r[(r["region_id"] == region) & (r["year"] == year) & (r["day"] < day)]
            if known.empty or (region, year) not in spring.index:
                continue
            row = {"region_id": region, "year": year, "slot": slot_of(day), "day": day,
                   "level": known["level"].iloc[-1], "rain_spring": spring[region, year]}
            past = y[y.index < year]
            if year in f.index and len(past) >= 8:
                trend = np.polyval(np.polyfit(past.index, past, 1), year)
                b.append({**row, "target": f[year] / trend - 1})
            if (region, year) in share.index and (region, year - 1) in share.index:
                c.append({**row, "target": share[region, year], "last_share": share[region, year - 1]})
    return pd.DataFrame(b).dropna(), pd.DataFrame(c).dropna()


# ---------------------------------------------------------------------------
# THE TEST
# ---------------------------------------------------------------------------

def add_ndvi(t: pd.DataFrame, z: pd.DataFrame, year_from: dict = None) -> pd.DataFrame:
    """Attach NDVI as of each row's day. `year_from` takes it from another year, same state and time of year."""
    got = []
    for r in t.itertuples():
        source = r.year if year_from is None else year_from[r.year]
        got.append(z.get((r.region_id, source, r.slot), (np.nan, np.nan)))
    t = t.assign(z=[g[0] for g in got], dz=[g[1] for g in got])
    return t.assign(gap=t["z"] - t["level"])


def ndvi_by_slot(anomalies: pd.DataFrame, slots_to_days) -> dict:
    """{(region, year, slot): (anomaly, change)} at the day each slot stands for."""
    return {(g, d.year, s): newest_ndvi(anomalies, g, d) for g, d, s in slots_to_days}


def sundays(years) -> list:
    return [(g, d, slot_of(d)) for g in REGIONS for y in years for d in pd.date_range(f"{y}-04-01", f"{y}-06-16", freq="W-SUN")]


def walk_forward(t: pd.DataFrame, names: list, first: int) -> np.ndarray:
    """Predictions for each row from year `first` on, fitted on earlier years only. NaN before."""
    x, y, years = np.column_stack([np.ones(len(t)), t[names].to_numpy(float)]), t["target"].to_numpy(float), t["year"].to_numpy()
    out = np.full(len(t), np.nan)
    for year in np.unique(years[years >= first]):
        past = years < year
        beta = np.linalg.lstsq(x[past], y[past], rcond=None)[0]
        out[years == year] = x[years == year] @ beta
    return out


def run_test(t: pd.DataFrame, z: dict, spec: dict, last: int, draws: int = DRAWS, seed: int = 0) -> tuple:
    """(scores, table with both predictions). Rows without real NDVI are left out of both models."""
    t = add_ndvi(t[t["year"] <= last], z).dropna().reset_index(drop=True)
    base = walk_forward(t, spec["base"], spec["first"])
    score = lambda u: float(1 - np.nansum((u["target"] - walk_forward(u, spec["base"] + spec["ndvi"], spec["first"])) ** 2)
                            / np.nansum((t["target"] - base) ** 2))
    gain = score(t)
    years, rng, as_good = np.unique(t["year"]), np.random.default_rng(seed), 0
    plain = t.drop(columns=["z", "dz", "gap"])
    for _ in range(draws):
        u = add_ndvi(plain, z, dict(zip(years, rng.permutation(years))))
        u[["z", "dz", "gap"]] = u[["z", "dz", "gap"]].fillna(0)
        as_good += score(u) >= gain
    tested = t["year"] >= spec["first"]
    zero = float(1 - np.nansum((t["target"] - base) ** 2) / (t.loc[tested, "target"] ** 2).sum())
    return ({"rows": int(tested.sum()), "years": int(t.loc[tested, "year"].nunique()), "baseline_vs_zero": round(zero, 4),
             "ndvi_gain": round(gain, 4), "needed": spec["least"], "p": (1 + as_good) / (draws + 1)},
            t.assign(base=base, full=walk_forward(t, spec["base"] + spec["ndvi"], spec["first"])))


def holm(p: dict) -> dict:
    out, worst = {}, 0.0
    for i, k in enumerate(sorted(p, key=p.get)):
        worst = max(worst, min(1.0, p[k] * (len(p) - i)))
        out[k] = worst
    return out


def load() -> tuple:
    import sys as _s
    _s.path.insert(0, str(HERE.parent / "quantagri"))
    from quantagri_imagery import county_shapes
    region_of = {f: r for r in REGIONS for f in county_shapes(r)}
    counties = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(DATA / "ndvi_*.csv")))])
    get = lambda n: pd.read_csv(DATA / f"{n}.csv")
    return (ndvi_anomalies(counties, region_of), get("ratings"), get("weather"), get("acres"),
            pd.read_csv(HERE.parent / "official_yields.csv"), pd.read_csv(HERE.parent / "usda_forecasts.csv"))


def tables(last: int) -> tuple:
    anomalies, ratings, weather, acres, yields, forecasts = load()
    a = table_a(ratings, weather)
    b, c = table_bc(ratings, weather, yields, forecasts, acres)
    years = range(2000, last + 1)
    may = [(g, pd.Timestamp(y, 5, 5), slot_of(pd.Timestamp(y, 5, 5))) for g in REGIONS for y in years]
    return {"A": a, "B": b, "C": c}, {"A": ndvi_by_slot(anomalies, sundays(years)), "B": (m := ndvi_by_slot(anomalies, may)), "C": m}


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    t, z = tables(LAST_DEV)
    scores = {}
    for k, spec in TESTS.items():
        scores[k], rows = run_test(t[k], z[k], spec, LAST_DEV)
        rows.to_csv(RESULTS / f"stage1_{k}.csv", index=False)
    adjusted = holm({k: s["p"] for k, s in scores.items()})
    for k, s in scores.items():
        s.update(p_holm=round(adjusted[k], 4), passed=bool(s["ndvi_gain"] >= s["needed"] and adjusted[k] < 0.05))
    passed = [k for k in "AB" if scores[k]["passed"]]
    (RESULTS / "stage1.json").write_text(json.dumps({"years_to": LAST_DEV, "tests": scores, "stage2_opens_for": passed}, indent=2) + "\n")
    print(pd.DataFrame(scores).T.to_string())
    print(f"\nStage 2 opens for: {', '.join(passed) or 'nothing. Stop here.'}")
