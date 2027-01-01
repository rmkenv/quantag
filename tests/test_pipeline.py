"""Offline checks. Imagery tests run on small synthetic scenes. Run: pytest tests"""
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds
from shapely.geometry import box, mapping

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "quantagri"))

import quantagri_historical_monthly as hist
import quantagri_imagery as im
import quantagri_live_monitor as live
import quantagri_merge_live as mg
import quantagri_monthly_analysis as an
import quantagri_stats as st
import quantagri_yield_model as ym
from quantagri_commodity_config import COMMODITY_SEASONS, get_season
from quantagri_yields_updater import parse, update

WHEAT = get_season("wheat", "kansas_us")


# ── Synthetic archive ────────────────────────────────────────────────────────

class World:
    """Two small 'tiles' in Kansas. West half is wheat, east half is grass."""
    SIZE, EPSG = 90, 32614
    ORIGIN = {"14SNH": (500000, 4250000), "14SPH": (520000, 4250000)}

    def __init__(self, folder):
        self.dir, self.scenes, self.reads = folder, [], 0
        for tile, (x, y) in self.ORIGIN.items():
            count = np.full((90, 90), 255, "uint8"); count[:, :45] = 7    # wheat in 7 of 14 years, else background
            self.write(f"cdl_{tile}", count, 20, x, y, nodata=None)
        self.land = [NS(id=t, geometry=self.footprint(t), assets={"wheat": NS(href=str(folder / f"cdl_{t}.tif"))})
                     for t in self.ORIGIN]

    def write(self, name, a, res, x, y, nodata=0):
        with rasterio.open(self.dir / f"{name}.tif", "w", driver="GTiff", height=a.shape[0], width=a.shape[1], count=1,
                           dtype=a.dtype, crs=f"EPSG:{self.EPSG}", transform=from_origin(x, y, res, res), nodata=nodata) as d:
            d.write(a, 1)

    def footprint(self, tile):
        x, y = self.ORIGIN[tile]
        return mapping(box(*transform_bounds(f"EPSG:{self.EPSG}", "EPSG:4326", x, y - 1800, x + 1800, y)))

    def add(self, tile, day, ndvi, baseline="05.10", cloud=None, grass=0.9):
        """A scene whose wheat has the given NDVI. `cloud` marks a slice of rows."""
        x, y = self.ORIGIN[tile]
        name = f"S2_{day}_T{tile}_{len(self.scenes)}"
        field = np.full((180, 180), grass); field[:, :90] = ndvi
        nir = np.full((180, 180), 4000.0)
        red = nir * (1 - field) / (1 + field)
        scl = np.full((90, 90), 4, "uint8")
        if cloud is not None:
            scl[cloud] = 9
            red[slice(cloud.start * 2, cloud.stop * 2)] = 4000           # clouds look bright
        add = 1000 if float(baseline) >= 4 else 0
        for band, a, res in (("B04", red, 10), ("B08", nir, 10), ("B11", np.full((90, 90), 2000.0), 20)):
            self.write(f"{name}_{band}", (a + add).round().astype("uint16"), res, x, y)
        self.write(f"{name}_SCL", scl, 20, x, y)
        self.scenes.append(NS(id=name, datetime=datetime.fromisoformat(day).replace(hour=17, tzinfo=timezone.utc),
                              properties={"s2:processing_baseline": baseline, "eo:cloud_cover": 10},
                              assets={b: NS(href=str(self.dir / f"{name}_{b}.tif")) for b in ("B04", "B08", "B11", "SCL")}))

    def search(self, collection, geom, when=None, query=None):
        if collection == "usda-cdl":
            return self.land
        a, b = when.split("/")
        found = [s for s in self.scenes if a <= f"{s.datetime:%Y-%m-%d}" <= b]
        self.reads += len(found)
        return found


@pytest.fixture
def world(tmp_path, monkeypatch):
    w = World(tmp_path)
    for t in w.ORIGIN:
        w.add(t, "2021-06-10", 0.5)
    monkeypatch.setattr(im, "search", w.search)
    monkeypatch.chdir(tmp_path)
    return w


def series(w, until, **kw):
    return im.season_series(WHEAT, "2024-03-01", until, **kw)


# ── Imagery ──────────────────────────────────────────────────────────────────

def test_only_the_crop_is_measured_and_the_offset_is_removed(world):
    for t in world.ORIGIN:
        world.add(t, "2024-03-05", 0.40, baseline="03.00")
        world.add(t, "2024-03-21", 0.40, baseline="05.10")
    s = series(world, "2024-05-01")
    assert s.NDVI.tolist() == pytest.approx([0.40, 0.40], abs=1e-3)      # not pulled to the 0.9 grass
    assert s.time.dt.strftime("%m-%d").tolist() == ["03-01", "03-17"]    # anchored to the season
    assert s.NDVI_velocity.iloc[1] == pytest.approx(0, abs=1e-4)
    assert s.coverage.tolist() == pytest.approx([1, 1])


def test_cloudy_cells_are_dropped_not_averaged(world):
    for t in world.ORIGIN:
        world.add(t, "2024-03-05", 0.40, cloud=slice(0, 45))
    s = series(world, "2024-05-01")
    assert s.NDVI.iloc[0] == pytest.approx(0.40, abs=1e-3)
    assert s.coverage.iloc[0] == pytest.approx(0.5)


def test_velocity_uses_real_days_between_looks(world):
    for t in world.ORIGIN:
        world.add(t, "2024-03-02", 0.30)
        world.add(t, "2024-04-01", 0.60)       # 30 days later, next window
    s = series(world, "2024-05-10")
    assert s.NDVI_velocity.iloc[-1] == pytest.approx(0.01, abs=1e-4)


def test_daily_run_rereads_only_recent_windows_and_marks_provisional(world):
    for t in world.ORIGIN:
        for d in ("2024-03-05", "2024-03-21", "2024-04-06", "2024-04-22"):
            world.add(t, d, 0.4)
    first = series(world, "2024-04-23")
    assert first.provisional.tolist() == [False, False, False, True]
    world.scenes = [s for s in world.scenes if f"{s.datetime:%m-%d}" not in ("03-05", "03-21")]
    again = series(world, "2024-04-23")          # settled windows come from disk
    pd.testing.assert_frame_equal(first, again, atol=1e-3)


def test_masks_rebuild_identically_when_the_cache_is_lost(world):
    for t in world.ORIGIN:
        world.add(t, "2024-03-05", 0.4)
    a = series(world, "2024-05-01", save=False)
    for f in Path("quantagri_panel/masks").glob("*.npz"):
        f.unlink()
    pd.testing.assert_frame_equal(a, series(world, "2024-05-01", save=False))


def test_unreadable_archive_stops_the_run(world, monkeypatch):
    monkeypatch.setattr(im.time, "sleep", lambda s: None)
    world.add("14SNH", "2024-03-05", 0.4)
    Path(world.scenes[-1].assets["B08"].href).unlink()
    with pytest.raises(RuntimeError, match="refusing"):
        series(world, "2024-05-01")


def test_changing_cloud_cover_does_not_fake_green_up():
    """A green tile hidden early and a bare one hidden late. True change is zero."""
    y = np.array([[.8, .8, .8, .8], [.2, .2, .2, .2], [.5, .5, .5, .5]])
    w = np.array([[0, 1, 1, 1], [1, 1, 0, 0], [1, 1, 1, 1]], float)
    area = np.ones(3)
    naive = (y * w).sum(0) / w.sum(0)
    assert np.ptp(naive) > 0.2
    assert im.additive_means(y, w, area) == pytest.approx([0.5] * 4, abs=1e-6)
    # With nothing missing it is the plain area-weighted mean
    area = np.array([3., 1., 1.])
    full = np.repeat(area[:, None], 4, 1)
    assert im.additive_means(y, full, area) == pytest.approx(np.average(y, axis=0, weights=area))


def test_jackknife_error_matches_theory():
    rng = np.random.default_rng(1)
    v = rng.normal(.5, .1, 12)
    tiles = pd.DataFrame({"tile": [f"t{i:02d}" for i in range(12)], "window": 0, "window_start": "2024-03-01",
                          "ndvi": v, "lswi": v, "cover": 1.0, "obs_day": 5.0})
    s = im.region_series(tiles, pd.DataFrame({"tile": tiles.tile, "crop_area": 1.0}), "2024-06-01")
    assert s.NDVI_se[0] == pytest.approx(v.std(ddof=1) / np.sqrt(12), rel=1e-6)


def test_every_region_has_a_boundary_and_key_months():
    for s in COMMODITY_SEASONS:
        assert im.region_geometry(s).area > 0
        months = {(s.start_month - 1 + i) % 12 + 1 for i in range((s.end_month - s.start_month) % 12 + 1)}
        assert set(s.yield_months) | set(s.greenup_months) <= months
        assert bool(s.yield_months) == bool(s.greenup_months)


# ── Statistics ───────────────────────────────────────────────────────────────

def test_anomaly_false_alarm_rate_is_honest():
    rng = np.random.default_rng(0)
    p = [st.anomaly(x[0], x[1:])[1] for x in rng.normal(size=(4000, 6))]
    assert np.mean(np.array(p) < .05) == pytest.approx(.05, abs=.012)
    assert np.isnan(st.anomaly(1, [1, 2, 3])[0])


def test_q_values():
    assert st.q_values([.01, .04, .03, np.nan])[:3] == pytest.approx([.03, .04, .04])


def yields_for(years, x, slope, noise=1.0, seed=0):
    rng = np.random.default_rng(seed)
    return pd.Series({y: 150 + 2 * (y - 2000) + (slope * (x[y] - .7) if y in x else 0) + rng.normal(0, noise) for y in years})


def test_skill_finds_signal_and_rejects_trend_only():
    rng = np.random.default_rng(3)
    x = pd.Series({y: .7 + rng.normal(0, .03) for y in range(2016, 2026)})
    real = ym.skill(x, yields_for(range(2000, 2026), x, 250))
    none = ym.skill(x, yields_for(range(2000, 2026), x, 0, noise=6))
    assert real["skill"] > .5 and real["p_value"] < .01
    assert none["skill"] < .1
    # Both rising over time is not skill
    drift = pd.Series({y: .6 + .01 * (y - 2016) for y in range(2016, 2026)})
    assert ym.skill(drift, yields_for(range(2000, 2026), drift, 0, noise=4))["p_value"] > .05


def test_held_out_year_never_reaches_its_own_forecast():
    x = pd.Series(np.linspace(.6, .8, 10), index=range(2016, 2026))
    y = yields_for(range(2000, 2026), x, 200)
    a = ym.fit_predict(x.to_numpy(), list(x.index), y, 2020, .7)
    y.loc[2020] = 9999
    assert ym.fit_predict(x.to_numpy(), list(x.index), y, 2020, .7) == a


def scenario(now_ndvi, usda=None):
    rng = np.random.default_rng(3)
    x = {y: .7 + rng.normal(0, .03) for y in range(2016, 2026)}
    key = {"commodity": "corn", "region_id": "iowa_us", "method_version": 4}
    history = pd.DataFrame([{**key, "season_year": y, "year": y, "month": m, "ndvi_mean": v, "velocity_mean": .01}
                            for y, v in x.items() for m in range(5, 10)])
    composites = pd.DataFrame([{**key, "season_year": 2026, "composite_date": d, "ndvi": now_ndvi, "ndvi_velocity": .01,
                                "provisional": False} for d in ("2026-07-04", "2026-07-20", "2026-08-05", "2026-08-21", "2026-09-06")])
    y = yields_for(range(2000, 2026), x, 250)
    yields = pd.DataFrame({"commodity": "corn", "region_id": "iowa_us", "year": y.index, "official_yield": y.values, "source": "test"})
    f = pd.DataFrame([{"commodity": "corn", "region_id": "iowa_us", "year": k, "month": 8, "forecast": v} for k, v in (usda or {}).items()])
    live_ = pd.DataFrame([{"commodity": "corn", "region_id": "iowa_us", "as_of_date": "2026-09-08"}])
    out = ym.scorecard(history, composites, yields, f, live_)
    return out[out.region_id == "iowa_us"].iloc[0], y, composites, history, yields


def test_good_crop_is_short_and_poor_crop_is_long():
    good, *_ = scenario(.80)
    poor, *_ = scenario(.60)
    assert (good.status, good.signal) == ("published", "SHORT")
    assert (poor.status, poor.signal) == ("published", "LONG")
    assert good.benchmark == "trend"


def test_usda_benchmark_needs_a_record_of_beating_usda():
    _, y, *_ = scenario(.8)
    weak = {k: v + (8 if k % 2 else -8) for k, v in y.items() if k >= 2016} | {2026: 200}
    exact = {k: v for k, v in y.items() if k >= 2016} | {2026: 200}
    assert scenario(.8, weak)[0].benchmark == "USDA forecast"
    beaten = scenario(.8, exact)[0]
    assert beaten.status == "withheld" and "USDA's own forecast" in beaten.reason


def test_signal_waits_and_unsourced_yields_are_ignored():
    row, y, comp, history, yields = scenario(.8)
    early = ym.scorecard(history, comp[comp.composite_date < "2026-08-10"], yields, pd.DataFrame(), pd.DataFrame())
    assert "not complete" in early[early.region_id == "iowa_us"].iloc[0].reason
    bare = ym.scorecard(history, comp, yields.assign(source=""), pd.DataFrame(), pd.DataFrame())
    assert "named source" in bare[bare.region_id == "iowa_us"].iloc[0].reason
    old = ym.scorecard(history.drop(columns="method_version"), comp, yields, pd.DataFrame(), pd.DataFrame())
    assert "current method" in old[old.region_id == "iowa_us"].iloc[0].reason


# ── Files and runs ───────────────────────────────────────────────────────────

def test_live_run_writes_once_per_season_and_alerts_on_the_unusual(world, monkeypatch):
    days = ["2024-03-05", "2024-03-21", "2024-04-06", "2024-04-22"]
    for t in world.ORIGIN:
        for i, d in enumerate(days):
            world.add(t, d, .3 + .15 * i)
    monkeypatch.setattr(live, "active_seasons", lambda today: [(WHEAT, "2024-03-01", "2024-06-30")])
    past = pd.DataFrame([{"commodity": "wheat", "region_id": "kansas_us", "season_year": y, "month": 4, "ndvi_mean": .5,
                          "velocity_mean": .002 + .0001 * (y % 3), "method_version": 4} for y in range(2016, 2024)])
    past.to_csv("hist.csv", index=False)
    for day in ("2024-05-12", "2024-05-13"):
        assert live.run(["wheat"], "out", "hist.csv", today=day) == 0
    assert len(pd.read_csv("out/quantagri_live_results.csv")) == 2
    assert len(pd.read_csv("out/quantagri_composites.csv")) == 4
    assert "VELOCITY_FAST" in pd.read_csv("out/quantagri_live_alerts.csv").alert[0]
    months = an.current_months(pd.read_csv("out/quantagri_composites.csv"), past)
    assert months.month.tolist() == [3, 4] and months.newest.tolist() == [False, True]


def test_live_rows_append_to_the_old_file(tmp_path):
    f = tmp_path / "r.csv"
    f.write_bytes((ROOT / "quantagri_live" / "quantagri_live_results.csv").read_bytes())
    old = pd.read_csv(f)
    live.append(pd.DataFrame([{"commodity": "soy", "current_ndvi": .7, "method_version": 3}]), str(f))
    d = pd.read_csv(f)
    assert len(d) == len(old) + 1 and d.method_version.notna().sum() == old.method_version.notna().sum() + 1


def test_history_replaces_old_method_rows_and_resumes(world):
    Path("quantagri_historical").mkdir()
    pd.DataFrame([{"commodity": "wheat", "region_id": "kansas_us", "season_year": 2019, "year": 2019, "month": 4,
                   "ndvi_mean": .3}]).to_csv("quantagri_historical/quantagri_monthly_wheat_kansas_us.csv", index=False)
    for t in world.ORIGIN:
        world.add(t, "2024-04-10", .5)
        world.add(t, "2024-06-25", .5)
    assert hist.run(None, ["kansas_us"], 2024, 2024, "quantagri_historical", "2025-01-01") == 0
    d = pd.read_csv("quantagri_historical/quantagri_monthly_ALL.csv")
    assert set(d.season_year) == {2024} and (d.method_version == 4).all()
    counties = pd.read_csv("quantagri_counties/wheat_kansas_us.csv")
    assert set(counties.fips // 1000) == {20} and np.allclose(counties.ndvi, .5, atol=.01)
    before = world.reads
    hist.run(None, ["kansas_us"], 2024, 2024, "quantagri_historical", "2025-01-01")
    assert world.reads == before


def test_merge_reports_an_alert_once_and_takes_each_jobs_own_tiles(tmp_path):
    job, out = tmp_path / "art" / "live-soy-1", tmp_path / "live"
    (job / "quantagri_live").mkdir(parents=True)
    (job / "quantagri_tiles").mkdir()
    for name in ("soy_mt", "wheat_ks"):
        (job / "quantagri_tiles" / f"{name}.csv").write_text("x\n1\n")
    mg.copy_measurements(str(tmp_path / "art"), str(tmp_path))
    assert [p.name for p in (tmp_path / "quantagri_tiles").iterdir()] == ["soy_mt.csv"]
    f = job / "quantagri_live" / "quantagri_live_alerts.csv"
    counts = []
    for day, comp in (("2026-12-21", "2026-12-20"), ("2026-12-22", "2026-12-20"), ("2027-01-06", "2027-01-05")):
        pd.DataFrame([{"timestamp": day, "commodity": "soy", "region_id": "mt", "as_of_date": day,
                       "alert": f"VELOCITY_FAST: soy/mt, as of {comp}"}]).to_csv(f, index=False)
        counts.append(len(mg.merge(str(tmp_path / "art"), str(out))))
    assert counts == [1, 0, 1]


def test_nass_separates_finals_from_forecasts():
    r = lambda p, v, y=2024: {"year": y, "reference_period_desc": p, "Value": v}
    records = [r("YEAR", "211"), r("YEAR - AUG FORECAST", "209"), r("YEAR", "(D)", 2023), r("YEAR - AUG FORECAST", "1,209", 2025)]
    assert parse(records) == ({2024: 211.0}, {(2024, 8): 209.0, (2025, 8): 1209.0})
    old = pd.DataFrame([{"commodity": "corn", "region_id": "iowa_us", "year": 2022, "official_yield": 173.3, "source": ""},
                        {"commodity": "soy", "region_id": "x", "year": 2022, "official_yield": 50, "source": ""}])
    y, f = update(old, pd.DataFrame(columns=["commodity", "region_id", "year", "month", "forecast"]), "corn", "iowa_us", records)
    assert sorted(y.official_yield) == [50, 211] and len(f) == 2
    # On 1 January the figure for last year is still the November forecast
    both = [r("YEAR", "219", 2026), r("YEAR", "210", 2025)]
    for today, years in (("2027-01-01", [2025]), ("2027-01-25", [2025, 2026])):
        y, _ = update(old.iloc[:0], f.iloc[:0], "corn", "iowa_us", both, today)
        assert sorted(y.year) == years


def test_region_jobs_keep_the_season_the_daily_monitor_added(tmp_path):
    from quantagri_historical_monthly import merge_regions
    row = lambda y, v: {"season_year": y, "window": 0, "tile": "15TUG", "ndvi": v}
    for folder, rows in (("main", [row(2024, .1), row(2026, .9)]), ("jobs", [row(2024, .5), row(2025, .6), row(2026, .2)])):
        d = tmp_path / folder / "quantagri_tiles"
        d.mkdir(parents=True)
        pd.DataFrame(rows).to_csv(d / "soy_x.csv", index=False)
    merge_regions(str(tmp_path / "jobs"), 2025, str(tmp_path / "main"))
    out = pd.read_csv(tmp_path / "main/quantagri_tiles/soy_x.csv")
    assert dict(zip(out.season_year, out.ndvi)) == {2024: .5, 2025: .6, 2026: .9}


def test_daily_merge_leaves_past_seasons_alone(tmp_path):
    row = lambda y, v: {"season_year": y, "window": 0, "tile": "15TUG", "ndvi": v}
    for folder, rows in (("main", [row(2025, .7), row(2026, .1)]), ("art/live-soy-1", [row(2025, .2), row(2026, .9)])):
        d = tmp_path / folder / "quantagri_tiles"
        d.mkdir(parents=True)
        pd.DataFrame(rows).to_csv(d / "soy_x.csv", index=False)
    mg.copy_measurements(str(tmp_path / "art"), str(tmp_path / "main"))
    out = pd.read_csv(tmp_path / "main/quantagri_tiles/soy_x.csv")
    assert dict(zip(out.season_year, out.ndvi)) == {2025: .7, 2026: .9}
