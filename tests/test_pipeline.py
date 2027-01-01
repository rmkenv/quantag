"""Offline checks for the fixes in pipeline version 2. Run: pytest tests"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "quantagri"), str(ROOT / "quantagri" / "ml")]

from quantagri_merge_live import merge
from quantagri_radiometry import is_offset_affected
from quantagri_yields_updater import parse_nass
from score import combine, gate


def test_offset_rows():
    df = pd.DataFrame({"year": [2021, 2022, 2022, 2024], "month": [7, 1, 2, 7],
                       "pipeline_version": [None, None, None, 2]})
    assert is_offset_affected(df).tolist() == [False, False, True, False]


def test_harmonize_recovers_same_ndvi():
    xr = pytest.importorskip("xarray")
    pytest.importorskip("stackstac")
    from quantagri_spectral_velocity_pc import calculate_indices, calculate_velocity, harmonize_offset
    truth = np.array([500, 4000, 2000, 4], float)                # B04 B08 B11 SCL
    shifted = truth + [1000, 1000, 1000, 0]
    nodata = np.zeros(4)
    t = pd.to_datetime(["2021-07-01", "2024-07-01", "2024-07-01"])   # shared timestamp
    da = xr.DataArray(np.stack([truth, shifted, nodata])[:, :, None, None],
                      dims=("time", "band", "y", "x"),
                      coords={"time": t, "band": ["B04", "B08", "B11", "SCL"],
                              "s2:processing_baseline": ("time", ["03.00", "05.10", "05.10"])})
    out = harmonize_offset(da)
    assert (out.sel(band="SCL").values[:2] == 4).all()
    nd = calculate_indices(out.to_dataset(dim="band"))["NDVI"].values.ravel()
    assert nd[0] == pytest.approx(nd[1]) == pytest.approx(3500 / 4500)
    assert np.isnan(nd[2])

    # A single shared baseline arrives as a scalar coordinate
    one = da.isel(time=[1]).drop_vars("s2:processing_baseline").assign_coords(
        {"s2:processing_baseline": "05.10"})
    assert harmonize_offset(one).sel(band="B04").item() == 500

    ds = xr.Dataset({"NDVI": ("time", [0.2, 0.36])},
                    coords={"time": pd.to_datetime(["2024-05-01", "2024-05-17"])})
    assert calculate_velocity(ds)["NDVI_velocity"].values[1] == pytest.approx(0.01)


@pytest.mark.parametrize("conf,z", [("high", 2.0), ("high", -2.0), ("medium", 2.0), ("low", None)])
def test_score_is_symmetric(conf, z):
    long_, _ = combine("LONG", conf, z)
    short, _ = combine("SHORT", conf, None if z is None else -z)
    assert long_ == -short
    assert combine("SHORT", "high", -2.0)[0] == -4
    assert combine("NEUTRAL", "low", -3.0)[0] == 0


def test_gate():
    assert gate(None, 90) == "No trained model"
    m = lambda acc: {"metrics": {"classifier": {"loo_accuracy": acc, "base_rate": .6, "n_seasons": 9}}}
    assert "no skill" in gate(m(.6), 90)
    assert "Too early" in gate(m(.8), 30)
    assert gate(m(.8), 90) is None


def test_merge_reports_an_alert_once(tmp_path):
    live, art = tmp_path / "live", tmp_path / "art"
    (art / "live-soy-1").mkdir(parents=True)
    row = lambda day, comp: {"timestamp": f"{day} 06:00 UTC", "commodity": "soy", "region_id": "mt",
                             "alert": f"VELOCITY_GREENUP: soy/mt dNDVI/dt = +0.0100/day as of {comp}",
                             "as_of_date": day, "yield_surprise": None, "current_ndvi_velocity": .01}
    f = art / "live-soy-1" / "quantagri_live_alerts.csv"
    pd.DataFrame([row("2026-12-21", "2026-12-20")]).to_csv(f, index=False)
    assert len(merge(str(art), str(live))) == 1
    pd.DataFrame([row("2026-12-22", "2026-12-20")]).to_csv(f, index=False)
    assert len(merge(str(art), str(live))) == 0
    pd.DataFrame([row("2027-01-06", "2027-01-05")]).to_csv(f, index=False)
    assert len(merge(str(art), str(live))) == 1


def test_nass_prefers_final():
    r = lambda p, v, t: {"year": 2024, "reference_period_desc": p, "Value": v, "load_time": t}
    assert parse_nass([r("YEAR", "211", "2025-01-10"), r("YEAR - NOV FORECAST", "214", "2025-02-01")]) == {2024: 211.0}
    assert parse_nass([r("YEAR - AUG FORECAST", "209", "a"), r("YEAR - SEP FORECAST", "213", "b")]) == {2024: 213.0}
    assert parse_nass([r("YEAR", "(D)", "a")]) == {}


def test_history_rerun_replaces_season(tmp_path):
    pytest.importorskip("stackstac")
    from quantagri_historical_monthly import append_rows, load_completed
    p = tmp_path / "quantagri_monthly_corn_iowa_us.csv"
    base = {"commodity": "corn", "region_id": "iowa_us", "month": 7, "ndvi_mean": .5}
    pd.DataFrame([{**base, "season_year": y, "year": y} for y in (2019, 2023)]).to_csv(p, index=False)
    assert load_completed(str(tmp_path)) == {"corn__iowa_us__2019"}
    append_rows([{**base, "season_year": 2023, "year": 2023, "ndvi_mean": .7, "pipeline_version": 2}], str(p))
    d = pd.read_csv(p)
    assert len(d) == 2 and d.ndvi_mean.tolist() == [.5, .7]
    assert "corn__iowa_us__2023" in load_completed(str(tmp_path))


def test_train_then_score_end_to_end(tmp_path):
    """Invented numbers with a built-in link, only to prove the path runs."""
    pytest.importorskip("lightgbm")
    from score import compute_signal_score
    from train import train_all
    rng = np.random.default_rng(0)
    hist, yld = [], []
    for y in range(2014, 2026):
        good = y % 2
        yld.append({"commodity": "corn", "region_id": "iowa_us", "year": y,
                    "official_yield": 180 + 30 * good, "source": "test"})
        for m in range(5, 10):
            n = .4 + .2 * good + rng.normal(0, .01)
            hist.append({"commodity": "corn", "region_id": "iowa_us", "season_year": y, "year": y,
                         "month": m, "ndvi_mean": n, "ndvi_max": n + .02, "lswi_mean": n / 2,
                         "lswi_max": n / 2, "velocity_mean": .001, "velocity_max": .002,
                         "pipeline_version": 2})
    live = [{"run_timestamp": f"2026-0{m}-20", "as_of_date": f"2026-0{m}-20", "commodity": "corn",
             "region_id": "iowa_us", "season_start": "2026-05-01", "season_year": 2026,
             "season_pct_elapsed": 90, "latest_composite_date": f"2026-0{m}-16", "current_ndvi": .4,
             "current_lswi": .2, "peak_ndvi": .42, "peak_lswi": .2, "current_ndvi_velocity": .001,
             "velocity_mean": .001, "velocity_max": .002, "yield_surprise": None,
             "pipeline_version": 2} for m in range(5, 10)]
    f = {k: str(tmp_path / f"{k}.csv") for k in ("live", "hist", "yld")}
    pd.DataFrame(live).to_csv(f["live"], index=False)
    pd.DataFrame(hist).to_csv(f["hist"], index=False)
    pd.DataFrame(yld).to_csv(f["yld"], index=False)
    train_all(f["live"], f["yld"], str(tmp_path / "m"), f["hist"])
    out = compute_signal_score(f["live"], str(tmp_path / "none.csv"), str(tmp_path / "m"), f["hist"])
    r = out.iloc[0]
    assert r.status == "published", r.reason
    assert r.ml_signal == "SHORT" and r.conviction_score < 0


def test_monitor_writes_row_and_series(tmp_path, monkeypatch):
    xr = pytest.importorskip("xarray")
    pytest.importorskip("stackstac")
    import quantagri_live_monitor as m
    season = next(s for s in m.COMMODITY_SEASONS if s.region_id == "mato_grosso_br")
    monkeypatch.setattr(m, "get_active_seasons", lambda today: [(season, "2026-10-01", "2027-03-31")])
    monkeypatch.setattr(m, "fetch_incremental_scenes", lambda *a: [1])
    t = pd.date_range("2026-10-01", periods=4, freq="16D")
    cube = lambda v: (("time", "y", "x"), np.array(v, float)[:, None, None])
    ds = xr.Dataset({"NDVI": cube([.3, .4, .5, .7]), "LSWI": cube([.1] * 4),
                     "NDVI_velocity": cube([np.nan, .006, .006, .0125])}, coords={"time": t})
    monkeypatch.setattr(m, "get_spectral_audit", lambda **k: ds)
    for _ in range(2):
        m.run_monitor("daily", str(tmp_path), "none.csv", historical_csv="none.csv")
    live = pd.read_csv(tmp_path / m.LIVE_RESULTS_CSV)
    comp = pd.read_csv(tmp_path / m.COMPOSITES_CSV)
    assert live.season_year.tolist() == [2026, 2026] and (live.pipeline_version == 2).all()
    assert len(comp) == 4 and comp.ndvi.tolist() == [.3, .4, .5, .7]
    assert "0.0125/day" in pd.read_csv(tmp_path / m.ALERTS_CSV).alert[0]
