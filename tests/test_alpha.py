"""The pre-registered wheat test. Offline, on made-up worlds with a known answer."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "alpha"), str(ROOT / "quantagri")]

import modis
import sources
import stage1 as s1
import stage2 as s2

FIPS = {20001: "kansas_us", 40001: "oklahoma_us", 8001: "colorado_us"}


def counties(seed=0, offset=0.0):
    rng, rows = np.random.default_rng(seed), []
    for y in range(2000, 2022):
        for f in FIPS:
            for sat, doys, bias in (("terra", range(33, 178, 16), 0), ("aqua", range(41, 178, 16), offset)):
                if sat == "aqua" and y < 2003:
                    continue
                for doy in doys:
                    rows.append({"satellite": sat, "start": f"{pd.Timestamp(y, 1, 1) + pd.Timedelta(days=doy - 1):%Y-%m-%d}", "fips": f,
                                 "ndvi": .3 + doy / 1000 + bias + rng.normal(0, .03), "cover": .9, "area": 100.})
    return pd.DataFrame(rows)


def test_granule_names_and_newest_production():
    a, b = (NS(id=f"MYD13Q1.A2020065.h09v05.061.{n}") for n in ("2020082000000", "2021082000000"))
    got = modis.newest([a, b, NS(id="MOD13Q1.A2020065.h08v05.061.2020082000000"), NS(id="junk")])
    assert got == {("aqua", pd.Timestamp("2020-03-05"), "h09v05"): b}


def test_bad_pixels_are_left_out():
    grid = (np.array([0, 1, 2, 3]), np.array([1., 1, .5, 1]), np.array([1, 1, 1, 2]))
    d = modis.by_county(np.array([5000, 9000, 2000, -3000]), np.array([0, 2, 1, 0]), grid).set_index("fips")
    assert np.isclose(d.loc[1, "sum"] / d.loc[1, "seen"], (.5 + .1) / 1.5) and d.loc[2, "seen"] == 0


def test_anomalies_ignore_the_future_and_the_satellite():
    c = counties(offset=.1)
    z = s1.ndvi_anomalies(c, FIPS)
    changed = c.copy()
    changed.loc[changed.start >= "2015", "ndvi"] += .2
    z2 = s1.ndvi_anomalies(changed, FIPS)
    early = z.year < 2015
    assert np.allclose(z[early].z, z2[z2.year < 2015].z)
    assert abs(z.z.mean()) < .25 and z.year.min() == 2005            # Aqua's offset does not show


def test_a_composite_is_not_used_before_it_exists():
    z = pd.DataFrame({"region_id": "kansas_us", "year": 2020, "z": [1., 2., 3.], "available": pd.to_datetime(["2020-04-01", "2020-04-09", "2020-04-17"])})
    assert s1.newest_ndvi(z, "kansas_us", pd.Timestamp("2020-04-16")) == (2, 1)
    assert s1.newest_ndvi(z, "kansas_us", pd.Timestamp("2020-04-17")) == (3, 1)


def test_ratings_become_one_index():
    rec = lambda v: [{"week_ending": "2024-04-07", "Value": v}]
    d = sources.parse_ratings({"VERY POOR": rec("10"), "POOR": rec("20"), "FAIR": rec("30"), "GOOD": rec("30"), "EXCELLENT": rec("10")}, "kansas_us")
    assert d["index"].tolist() == [52.5]
    assert sources.parse_ratings({"GOOD": rec("30")}, "kansas_us").empty


def weekly(effect, seed=0):
    """Rating changes driven by rain, and by NDVI if `effect`."""
    rng = np.random.default_rng(seed)
    z = {(g, d.year, s): (rng.normal(), rng.normal()) for g, d, s in s1.sundays(range(2005, 2022))}
    rows = [{"region_id": g, "year": d.year, "slot": s, "day": d, "last_change": rng.normal(), "level": rng.normal(), "rain7": (r := rng.normal()),
             "rain14": rng.normal(), "heat7": rng.normal(), "target": r + effect * z[g, d.year, s][0] + rng.normal()}
            for g, d, s in s1.sundays(range(2005, 2022))]
    return pd.DataFrame(rows), z


def test_planted_information_is_found_and_noise_is_not():
    t, z = weekly(.6)
    found, _ = s1.run_test(t, z, s1.TESTS["A"], 2021, 99)
    assert found["ndvi_gain"] > .1 and found["p"] <= .02 and found["years"] == 12
    noise = [s1.run_test(*weekly(0, seed), s1.TESTS["A"], 2021, 39)[0] for seed in range(6)]
    assert not any(n["ndvi_gain"] >= .03 for n in noise)


def test_predictions_use_earlier_years_only_and_the_holdout_stays_shut():
    t, z = weekly(.6)
    u = t.copy(); u.loc[u.year == 2021, "target"] *= 50
    a, b = (s1.run_test(x, z, s1.TESTS["A"], 2021, 0)[1] for x in (t, u))
    assert np.allclose(a.full.dropna(), b.full.dropna())
    assert s1.run_test(t, z, s1.TESTS["A"], 2018, 0)[1].year.max() == 2018


def test_holm():
    assert {k: round(v, 3) for k, v in s1.holm({"A": .01, "B": .04, "C": .03}).items()} == {"A": .03, "C": .06, "B": .06}


def test_better_wheat_shorts_kansas_city():
    days = pd.bdate_range("2020-04-01", "2020-06-20")
    prices = pd.DataFrame({"date": days, "KC": 100., "CHI": 100.})
    prices.loc[prices.date == "2020-04-14", "KC"] = 98.               # falls on Tuesday, after the ratings
    sig = pd.DataFrame({"day": pd.to_datetime(["2020-04-12", "2020-04-19", "2020-05-17"]), "year": 2020, "size": [1., .2, 1.]})
    t = s2.trades(sig, prices, "A")
    assert len(t) == 2 and t.kansas_city[0] == "SHORT" and np.isclose(t.net[0], .01 - s2.COST)
    assert str(t.enter[0]) == "2020-04-13" and str(t.enter[1]) == "2020-05-18"
