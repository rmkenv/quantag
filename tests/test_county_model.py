"""The county model, its data and the backtest. Offline."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "quantagri"))

import quantagri_backtest as bt
import quantagri_county_model as cm
import quantagri_weather as we
import quantagri_yields_updater as up
from quantagri_rotation import expected


def world(effect=1.0, seed=0, first=2000, ndvi_from=2016, last=2025):
    """Corn in two states. Hot, dry summers cut yields; NDVI sees part of it. Weather is shared by all counties."""
    rng = np.random.default_rng(seed)
    cells = we.cells()
    counties = cells[cells.fips // 1000 == 19].head(40).assign(region_id="iowa_us")
    counties = pd.concat([counties, cells[cells.fips // 1000 == 17].head(40).assign(region_id="illinois_us")])
    y_rows, w_rows, n_rows = [], [], {"iowa_us": [], "illinois_us": []}
    base = {f: rng.normal(170, 15) for f in counties.fips}
    for year in range(first, last + 1):
        hot, wet = rng.normal(), rng.normal()
        for c in counties.itertuples():
            h, r = hot + rng.normal(0, .3), wet + rng.normal(0, .3)
            hurt = effect * (-.08 * h + .05 * r)
            y_rows.append({"commodity": "corn", "region_id": c.region_id, "fips": c.fips, "year": year,
                           "yield": (base[c.fips] + 2 * (year - 2000)) * (1 + hurt + rng.normal(0, .04)), "harvested_acres": 1e5})
            for m in (7, 8):
                w_rows.append({"cell": c.cell, "year": year, "month": m, "kdd": 40 + 12 * h, "rain_mm": 90 + 25 * r, "days": 31})
            if year >= ndvi_from:
                for start in (f"{year}-07-04", f"{year}-08-05"):
                    n_rows[c.region_id].append({"commodity": "corn", "region_id": c.region_id, "season_year": year, "window": 0,
                                                "window_start": start, "fips": c.fips, "ndvi": .8 + .3 * hurt + rng.normal(0, .01),
                                                "lswi": .3, "area": 100, "cover": .9, "method_version": 4})
    y = pd.DataFrame(y_rows)
    w = pd.DataFrame(w_rows).groupby(["cell", "year", "month"], as_index=False).mean()
    state = y.groupby(["commodity", "region_id", "year"], as_index=False)["yield"].mean().rename(columns={"yield": "official_yield"})
    forecasts = pd.concat([state.assign(month=m, forecast=state.official_yield * (1 + rng.normal(0, .04, len(state)))) for m in (8, 9)])
    return dict(counties=y, ndvi_files={k: pd.DataFrame(v) for k, v in n_rows.items()}, monthly=w, cells=cells,
                state_yields=state, forecasts=forecasts)


def test_a_real_effect_is_found():
    s = cm.evaluate(cm.Panel("corn", **world()), cm.SETS["both"], 99)
    for r in ("iowa_us", "illinois_us"):
        assert s[r]["n_seasons"] == 10 and s[r]["skill"] > .5 and s[r]["p_value"] <= .05 and s[r]["skill_vs_usda"] > 0


def test_hundreds_of_counties_do_not_make_noise_significant():
    """Eight worlds where weather does nothing. Testing counties as independent would flag most of them."""
    found = [cm.evaluate(cm.Panel("corn", **world(0, seed)), cm.SETS["both"], 39)["iowa_us"] for seed in range(8)]
    assert sum(f["skill"] >= .1 and f["p_value"] <= .05 for f in found) <= 1


def test_walk_forward_cannot_see_the_future():
    data = world()
    a = cm.walk_forward(cm.Panel("corn", **data), cm.SETS["both"], 5)
    assert a.year.min() == 2021
    for k, col in (("counties", "yield"), ("state_yields", "official_yield")):
        data[k] = data[k].copy()
        data[k].loc[data[k].year >= 2023, col] *= 3
    b = cm.walk_forward(cm.Panel("corn", **data), cm.SETS["both"], 5)
    same = a.year <= 2023
    assert np.allclose(a[same].predicted, b[same].predicted) and not np.allclose(a[~same].predicted, b[~same].predicted)


def test_live_season_is_predicted_without_its_yield():
    data = world(last=2026)
    data["counties"], data["state_yields"] = (data[k][data[k].year < 2026] for k in ("counties", "state_yields"))
    p = cm.Panel("corn", **data)
    guess, trend = cm.predict(p, cm.SETS["both"], 2026, p.years < 2026)["iowa_us"]
    assert 100 < guess < 300 and abs(guess / trend - 1) < .4
    data["monthly"] = data["monthly"][~((data["monthly"].year == 2026) & (data["monthly"].month == 8))]
    assert cm.predict(cm.Panel("corn", **data), cm.SETS["both"], 2026, p.years < 2026) == {}


def test_rotation_uses_the_two_years_before():
    corn, soy, grass = 1, 5, 176
    last, before = np.array([soy, corn, corn, grass, soy]), np.array([corn, corn, soy, grass, soy])
    assert expected("corn", last, before).tolist() == [True, True, False, False, False]
    assert expected("soy", last, before).tolist() == [False, False, True, False, False]


def test_weather_drops_missing_days():
    got = we.reduce({"T2M_MAX": {"20240701": 32, "20240702": 25, "20240703": -999, "20240101": 40},
                     "PRECTOTCORR": {"20240701": 5, "20240702": 1, "20240703": 9, "20240101": 9}}, "c")
    assert got[["month", "kdd", "rain_mm", "days"]].values.tolist() == [[7, 3, 6, 2]]


def test_weather_asks_for_finished_years_once(tmp_path, monkeypatch):
    asked = []
    def fake(cell, lat, lon, start, end):
        asked.append((start, end))
        return pd.DataFrame([{"cell": cell, "year": y, "month": 9, "kdd": 1, "rain_mm": 1, "days": 30} for y in range(start, int(end[:4]) + 1)])
    monkeypatch.setattr(we, "fetch", fake)
    f = str(tmp_path / "w/monthly.csv")
    assert we.update(f, "2026-12-01") == 0 and set(asked) == {(2000, "20261201")}
    asked.clear(); we.update(f, "2027-02-01"); assert asked == []
    we.update(f, "2027-08-01"); assert set(asked) == {(2027, "20270801")}


def test_county_records():
    row = lambda c, v, p="YEAR": {"reference_period_desc": p, "state_fips_code": "19", "county_code": c, "year": "2024", "Value": v}
    d = up.parse_counties([row("001", "201.5"), row("998", "180"), row("003", "(D)"), row("005", "190", "YEAR - AUG FORECAST")],
                          [row("001", "120,000")], "corn", "iowa_us")
    assert d.values.tolist() == [["corn", "iowa_us", 19001, 2024, 201.5, 120000.0]]


def test_conab_years_and_units():
    text = ("ano_agricola;dsc_safra_previsao;uf;produto;id_produto;area_plantada_mil_ha;producao_mil_t;produtividade_mil_ha_mil_t\n"
            "2023/24;UNICA;MT;SOJA;1;12000;39000;3,25\n2023/24;2ª SAFRA;MT;MILHO 2ª SAFRA;2;7000;45500,0;6,5\n"
            "2023/24;1ª SAFRA;MT;MILHO 1ª SAFRA;2;30;240;8\n2023/24;UNICA;PR;SOJA;1;5000;18000;3,6\n")
    d = up.parse_conab(text)
    assert d[["commodity", "year", "official_yield"]].values.tolist() == [["soy", 2023, 3.25], ["corn", 2024, 6.5]]


def test_argentina_adds_departments_and_drops_provisional_years():
    text = "cultivo_nombre,anio,campania,provincia_nombre,provincia_id,departamento_nombre,superficie_cosechada_ha,produccion_tm,rendimiento_kgxha\n" + "".join(
        f"Soja,{y},{y}/{y+1},{p},6,{d},{a},{t},0\n" for y in (2021, 2022, 2023) for p, d, a, t in
        (("Buenos Aires", "A", 100, 300), ("Buenos Aires", "B", 300, 500), ("Cordoba", "A", 9, 99)))
    d = up.parse_argentina(text)
    assert d[["year", "official_yield"]].values.tolist() == [[2021, 2.0]]


def test_backtest_shorts_a_big_crop_and_pays_costs():
    p = cm.Panel("corn", **world())
    days = pd.bdate_range("2000-01-03", "2026-12-31")
    prices = pd.DataFrame({"date": days.strftime("%Y-%m-%d"), "commodity": "corn", "close": np.where((days.month == 10) & (days.day >= 16), 90., 100.)})
    t = bt.trades_for(p, prices, world()["forecasts"])
    short, long = t[t.signal == "SHORT"], t[t.signal == "LONG"]
    assert (short.gap_to_usda > 0).all() and np.allclose(short.net_return, .1 - bt.COST) and np.allclose(long.net_return, -.1 - bt.COST)
    assert t[t.strategy == "NDVI and weather"].year.min() == 2021
    assert set(bt.summarise(t).strategy) == {"perfect foresight", "NDVI and weather", "weather only"}


@pytest.mark.parametrize("r, low, high", [([.05] * 12, 0, .01), ([.05, -.05] * 6, .3, .8)])
def test_sign_flip(r, low, high):
    assert low <= bt.sign_flip_p(np.array(r)) <= high


def test_weather_model_runs_before_any_ndvi_exists():
    data = world()
    data["ndvi_files"] = {}
    p = cm.Panel("corn", **data)
    assert cm.evaluate(p, cm.SETS["both"], 9)["iowa_us"] == {"n_seasons": 0}
    assert cm.evaluate(p, cm.SETS["weather"], 9)["iowa_us"]["n_seasons"] == 26
    assert set(cm.report({"corn": p}, 9).model) == {"weather since 2000"}


def test_forecasts_are_logged_once_and_only_before_the_final():
    import quantagri_forecast_log as fl
    data = world(last=2026)
    data["counties"], data["state_yields"] = (data[k][data[k].year < 2026] for k in ("counties", "state_yields"))
    panels = {"corn": cm.Panel("corn", **data)}
    comp = pd.DataFrame([{"commodity": "corn", "region_id": "iowa_us", "season_year": 2026, "composite_date": d, "ndvi": .8, "provisional": False,
                          "method_version": 4} for d in ("2026-07-04", "2026-08-05", "2026-09-06")])
    empty = pd.DataFrame(columns=fl.COLUMNS)
    got = fl.due(panels, comp, empty, "2026-09-25")
    assert got[["region_id", "season_year"]].values.tolist() == [["iowa_us", 2026]] and got.typical_error[0] > 0
    assert fl.due(panels, comp, got, "2026-10-02").empty
    assert fl.due(panels, comp[:2], empty, "2026-08-25").empty
