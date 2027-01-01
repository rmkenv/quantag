"""
QUANTAGRI IMAGERY ENGINE (method version 3)
-------------------------------------------
Estimates mean crop NDVI and LSWI for a region, every 16 days, from Sentinel-2.

Design, and why:

1. Fixed crop mask. Averages use only land that grows the crop, and the same
   land every year. US masks come from the USDA crop-frequency layers
   (years planted, 2008-2021). Elsewhere it is ESA WorldCover cropland.
2. Fixed panel of image tiles. The old engine kept the single clearest tile
   per day, so the area measured changed every day.
3. Cloud-safe pixels. A 180 m cell counts only if at least 95% of its native
   20 m pixels are vegetation or bare soil in the scene classification.
4. Windows anchored to the season start, so the same window covers the same
   calendar days each year.
5. Composition-safe averaging. Clouds hide different tiles at different times.
   An additive tile + window model separates "a greener tile was visible"
   from "the crop got greener".
6. Standard errors from leaving out one tile at a time.

See METHODS.md.
"""
import json
import os
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.features import geometry_mask, rasterize
from rasterio.transform import Affine
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds, transform_geom
from shapely.geometry import box, mapping, shape

METHOD_VERSION = 3       # the base method. Each region's own version is season.method_version
STAC_URL       = "https://planetarycomputer.microsoft.com/api/stac/v1"

WINDOW_DAYS    = 16
SETTLE_DAYS    = 3        # late scenes still arrive: a window is provisional until then
CELL           = 9        # native 20 m pixels per side of an analysis cell (180 m)
SCL_KEEP       = (4, 5)   # vegetation, bare soil
MIN_PURITY     = 0.95
MAX_CLOUD      = 90       # scene level only; clouds are really removed per pixel
MAX_SCENES     = 6        # per tile and window, least cloudy first
MAX_TILES      = 30       # per region, spread evenly over the eligible tiles
MIN_TILE_COVER = 0.05     # share of a tile's crop area that must be seen
MIN_REGION_COVER = 0.25   # share of the region's crop area that must be seen
MAX_FAILED     = 0.10     # stop rather than report numbers from a broken archive

# Minimum crop share of a cell. Rotations mean no US field is one crop every year.
CDL_YEARS      = 14
CDL_ASSET      = {"corn": "corn", "soy": "soybeans", "wheat": "wheat", "cotton": "cotton"}
MIN_SHARE_CDL  = 0.30
MIN_SHARE_WC   = 0.60
MIN_SHARE_ROTATION = 0.60   # of a cell expected to carry the crop this year

OFFSET_BASELINE, OFFSET_DN = 4.0, 1000

# Environment variables, not rasterio.Env: its settings do not reach worker threads
for _k, _v in dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="5",
                   GDAL_HTTP_RETRY_DELAY="2", GDAL_HTTP_TIMEOUT="60").items():
    os.environ.setdefault(_k, _v)

TILE_COLUMNS = ["commodity", "region_id", "season_year", "window", "window_start", "tile",
                "ndvi", "lswi", "obs_day", "cover", "n_scenes", "method_version"]
COUNTY_COLUMNS = ["commodity", "region_id", "season_year", "window", "window_start", "fips",
                  "ndvi", "lswi", "area", "cover", "method_version"]


# ---------------------------------------------------------------------------
# REGION AND ARCHIVE
# ---------------------------------------------------------------------------

def region_geometry(season):
    """Administrative boundary cut to the region's box."""
    path = Path(__file__).with_name("region_boundaries.geojson")
    shapes = {f["properties"]["id"]: shape(f["geometry"]) for f in json.loads(path.read_text())["features"]}
    lat0, lon0, lat1, lon1 = season.geometry
    return shapes[season.boundary].intersection(box(lon0, lat0, lon1, lat1))


def search(collection: str, geom, when: str = None, query: dict = None) -> list:
    import pystac_client
    client = pystac_client.Client.open(STAC_URL)
    return list(client.search(collections=[collection], intersects=mapping(geom.simplify(0.05)),
                              datetime=when, query=query, limit=250).items())


def sign(href: str) -> str:
    """Signed at read time: tokens expire during long runs."""
    if not href.startswith("http"):
        return href
    import planetary_computer
    return planetary_computer.sign(href)


def tile_id(item) -> str:
    found = re.search(r"_T(\d{2}[A-Z]{3})(?:_|$)", item.id)
    if not found:
        raise ValueError(f"No MGRS tile in scene id {item.id}")
    return found.group(1)


# ---------------------------------------------------------------------------
# CROP MASK AND TILE PANEL
# ---------------------------------------------------------------------------

def crop_share(items: list, asset: str, crs, transform, size: int, decode) -> np.ndarray:
    """Share of each analysis cell under the crop, sampled on a 6 x 6 sub-grid."""
    fine = np.zeros((size * 6, size * 6), "float32")
    for item in items:
        with rasterio.open(sign(item.assets[asset].href)) as src:
            with WarpedVRT(src, crs=crs, transform=transform * Affine.scale(1 / 6), width=size * 6,
                           height=size * 6, resampling=Resampling.nearest) as vrt:
                fine = np.maximum(fine, decode(vrt.read(1, masked=True)))
    return fine.reshape(size, 6, size, 6).mean(axis=(1, 3))


def decode_cdl(a):
    """Years planted, 1 to 14. Any other code is background, whatever the file says about nodata."""
    years = a.filled(0).astype("float32")
    return np.where((years >= 1) & (years <= CDL_YEARS), years / CDL_YEARS, 0).astype("float32")


def decode_worldcover(a):
    return (a.filled(0) == 40).astype("float32")


def land_layer(season, geom) -> tuple:
    """(scenes, asset, decoder, minimum share) of the crop map for a region."""
    if season.region_id.endswith("_us"):
        found = search("usda-cdl", geom, query={"usda_cdl:type": {"eq": "frequency"}})
        layer = (found, CDL_ASSET[season.commodity], decode_cdl, MIN_SHARE_CDL)
    else:
        found = search("esa-worldcover", geom, query={"esa_worldcover:product_version": {"eq": "2.0.0"}})
        layer = (found, "map", decode_worldcover, MIN_SHARE_WC)
    if not found:
        raise RuntimeError(f"No crop layer found for {season.region_id}")
    return layer


def make_mask(grid: dict, layer: tuple, geom) -> np.ndarray:
    """Crop share of each analysis cell of one tile, 0 outside the region or under the minimum."""
    land, asset, decode, floor = layer
    size, crs = int(grid["size"]), f"EPSG:{int(grid['epsg'])}"
    step = grid["cell_m"]
    transform = Affine(step, 0, grid["left"], 0, -step, grid["top"])
    here = box(*transform_bounds(crs, "EPSG:4326", grid["left"], grid["top"] - size * step,
                                 grid["left"] + size * step, grid["top"]))
    share = crop_share([i for i in land if shape(i.geometry).intersects(here)], asset, crs, transform, size, decode)
    inside = geometry_mask([transform_geom("EPSG:4326", crs, mapping(geom))], (size, size), transform, invert=True)
    return np.where(inside & (share >= floor), share, 0).astype("float32")


def build_panel(season, panel_dir: str, max_tiles: int = MAX_TILES) -> pd.DataFrame:
    """Choose the tiles once and store the choice. Every later run reuses it."""
    index = Path(panel_dir) / f"{season.commodity}_{season.region_id}.csv"
    if index.exists():
        return pd.read_csv(index)

    geom, scenes = region_geometry(season), {}
    for item in sorted(search("sentinel-2-l2a", geom, "2021-06-01/2021-06-30"), key=lambda i: i.id):
        scenes.setdefault(tile_id(item), item)
    if not scenes:
        raise RuntimeError(f"No tiles found for {season.region_id}")
    layer = land_layer(season, geom)

    def one(tile):
        with rasterio.open(sign(scenes[tile].assets["SCL"].href)) as src:
            grid = {"tile": tile, "epsg": src.crs.to_epsg(), "left": src.bounds.left, "top": src.bounds.top,
                    "cell_m": src.transform.a * CELL, "size": src.width // CELL}
        mask = make_mask(grid, layer, geom)
        return {**grid, "crop_area": round(float(mask.sum()), 1)}, mask

    with ThreadPoolExecutor(8) as pool:
        built = list(pool.map(one, sorted(scenes)))

    # Neighbouring tiles overlap by about 10 km and count that strip twice.
    # It is the same strip every year, so it does not affect comparisons.
    total = sum(g["crop_area"] for g, _ in built)
    if total == 0:
        raise RuntimeError(f"Crop mask is empty for {season.commodity}/{season.region_id}")
    eligible = [x for x in built if x[0]["crop_area"] >= 0.002 * total]
    step = max(1.0, len(eligible) / max_tiles)
    chosen = [eligible[int(i * step)] for i in range(min(max_tiles, len(eligible)))]

    for grid, mask in chosen:
        save_mask(panel_dir, season, grid["tile"], mask)
    panel = pd.DataFrame([g for g, _ in chosen])
    panel["eligible_tiles"] = len(eligible)
    panel.to_csv(index, index=False)
    print(f"  Panel: {len(chosen)} of {len(eligible)} tiles, {panel.crop_area.sum() / total:.0%} of crop area, "
          f"{panel.crop_area.sum() * (panel.cell_m.iloc[0] ** 2) / 1e10:.2f} Mha a year")
    return panel


def mask_path(panel_dir: str, season, tile: str) -> Path:
    return Path(panel_dir) / "masks" / f"{season.commodity}_{season.region_id}_{tile}.npz"


def save_mask(panel_dir: str, season, tile: str, mask: np.ndarray) -> None:
    path = mask_path(panel_dir, season, tile)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, share=mask)


def season_masks(panel_dir: str, season, panel: pd.DataFrame, year: int) -> dict:
    """{tile: crop share of each cell} for one season."""
    if not season.rotates:
        return load_masks(panel_dir, season, panel)
    from quantagri_rotation import rotation_masks
    return rotation_masks(season, panel, year, region_geometry(season))


def load_masks(panel_dir: str, season, panel: pd.DataFrame) -> dict:
    """Masks are cached, not committed. Missing ones are rebuilt from the same static layer."""
    missing = [g for g in panel.to_dict("records") if not mask_path(panel_dir, season, g["tile"]).exists()]
    if missing:
        geom = region_geometry(season)
        layer = land_layer(season, geom)
        with ThreadPoolExecutor(8) as pool:
            for g, mask in zip(missing, pool.map(lambda g: make_mask(g, layer, geom), missing)):
                if abs(mask.sum() - g["crop_area"]) > 0.01 * g["crop_area"] + 1:
                    raise RuntimeError(f"Mask for {g['tile']} no longer matches the panel")
                save_mask(panel_dir, season, g["tile"], mask)
    out = {}
    for tile in panel["tile"]:
        with np.load(mask_path(panel_dir, season, tile)) as z:
            out[tile] = z["share"]
    return out


# ---------------------------------------------------------------------------
# ONE SCENE, ONE TILE-WINDOW
# ---------------------------------------------------------------------------

def read_scene(item) -> tuple[np.ndarray, np.ndarray]:
    """NDVI and LSWI on the analysis grid, NaN where not clearly land."""
    with rasterio.open(sign(item.assets["SCL"].href)) as src:
        scl = src.read(1)                      # native: class codes must not be averaged
    size = scl.shape[0] // CELL
    clear = np.isin(scl, SCL_KEEP).reshape(size, CELL, size, CELL).mean(axis=(1, 3)) >= MIN_PURITY
    empty = np.full((size, size), np.nan, "float32")
    if not clear.any():
        return empty, empty

    # From baseline 04.00 (25 Jan 2022) every band carries +1000. Decided per
    # scene, because older scenes are reprocessed over time.
    offset = OFFSET_DN if float(item.properties["s2:processing_baseline"]) >= OFFSET_BASELINE else 0
    band = {}
    for name in ("B04", "B08", "B11"):
        with rasterio.open(sign(item.assets[name].href)) as src:
            dn = src.read(1, out_shape=(size, size), resampling=Resampling.average).astype("float32")
        band[name] = np.where(clear, np.clip(dn - offset, 1, None), np.nan)
    ndvi = (band["B08"] - band["B04"]) / (band["B08"] + band["B04"])
    lswi = (band["B08"] - band["B11"]) / (band["B08"] + band["B11"])
    return ndvi, lswi


def read_with_retry(item, tries: int = 3):
    for attempt in range(tries):
        try:
            return read_scene(item)
        except rasterio.errors.RasterioIOError as e:
            if attempt == tries - 1:
                print(f"    Could not read {item.id}: {str(e)[:100]}")
                return None
            time.sleep(5 * 2 ** attempt)


def tile_window(items: list, share: np.ndarray, start: pd.Timestamp, county: np.ndarray = None) -> dict:
    """
    Median of each cell over the window, then the crop-weighted tile mean.
    `county` holds a county number per cell, 0 for none; each gets its own mean.
    """
    got = [(i, r) for i in items if (r := read_with_retry(i)) is not None]
    out = {"failed": len(items) - len(got), "n_scenes": len(got)}
    if not got:
        return out
    ndvi = np.stack([r[0] for _, r in got])
    lswi = np.stack([r[1] for _, r in got])
    day  = np.array([(pd.Timestamp(i.datetime).tz_localize(None) - start).total_seconds() / 86400 for i, _ in got])
    seen = np.isfinite(ndvi)
    w = np.where(seen.any(0), share, 0)
    cover = float(w.sum() / share.sum())
    if cover < MIN_TILE_COVER:
        return {**out, "cover": cover}
    use = w > 0
    weight = w[use]
    days = (seen * day[:, None, None]).sum(0)[use] / seen.sum(0)[use]
    cell_ndvi, cell_lswi = np.nanmedian(ndvi[:, use], axis=0), np.nanmedian(lswi[:, use], axis=0)
    if county is not None:
        n, where = int(county.max()) + 1, county[use]
        add = lambda ids, v: np.bincount(ids, v, minlength=n)
        got_w, all_w = add(where, weight), add(county.ravel(), share.ravel())
        out["counties"] = [(c, add(where, weight * cell_ndvi)[c] / got_w[c], add(where, weight * cell_lswi)[c] / got_w[c],
                            got_w[c], all_w[c]) for c in np.flatnonzero(got_w > 0) if c]
    return {**out, "cover": cover,
            "ndvi": float(np.average(cell_ndvi, weights=weight)),
            "lswi": float(np.average(cell_lswi, weights=weight)),
            "obs_day": float(np.average(days, weights=weight))}


# ---------------------------------------------------------------------------
# SEASON
# ---------------------------------------------------------------------------

def measure_tiles(season, season_start: str, until: str, panel_dir: str,
                  done: pd.DataFrame = None, workers: int = 16, counties: list = None) -> pd.DataFrame:
    """
    Tile-by-window measurements from the season start to `until`.
    Settled windows already in `done` are reused, so a daily run only reads
    the newest ones. County rows, where the region has them, go into `counties`.
    """
    start, last = pd.Timestamp(season_start), pd.Timestamp(until)
    panel = build_panel(season, panel_dir)
    settled = set()
    if done is not None and not done.empty:
        ends = pd.to_datetime(done["window_start"]) + pd.Timedelta(days=WINDOW_DAYS + SETTLE_DAYS)
        done = done[(done["method_version"] == season.method_version) & (ends <= last - pd.Timedelta(days=WINDOW_DAYS))]
        settled = set(done["window"])

    first = next((k for k in range((last - start).days // WINDOW_DAYS + 1) if k not in settled), None)
    if first is None:
        return done
    since = start + pd.Timedelta(days=first * WINDOW_DAYS)
    items = search("sentinel-2-l2a", region_geometry(season), f"{since:%Y-%m-%d}/{last:%Y-%m-%d}",
                   {"eo:cloud_cover": {"lt": MAX_CLOUD}})

    # The same pass can be listed twice after reprocessing: keep the newest baseline
    unique = {}
    for i in items:
        key = (tile_id(i), i.datetime.replace(microsecond=0))
        if key not in unique or float(i.properties["s2:processing_baseline"]) > float(unique[key].properties["s2:processing_baseline"]):
            unique[key] = i
    groups = defaultdict(list)
    wanted = set(panel["tile"])
    for (tile, _), i in unique.items():
        k = (pd.Timestamp(i.datetime).tz_localize(None) - start).days // WINDOW_DAYS
        if tile in wanted and k not in settled and k >= 0:
            groups[tile, k].append(i)
    jobs = {key: sorted(v, key=lambda i: i.properties["eo:cloud_cover"])[:MAX_SCENES] for key, v in groups.items()}
    masks = season_masks(panel_dir, season, panel, start.year) if jobs else {}
    grids = county_grids(season, panel) if jobs and season.is_county else {}

    def one(job):
        (tile, k), scenes = job
        w0 = start + pd.Timedelta(days=k * WINDOW_DAYS)
        return {"commodity": season.commodity, "region_id": season.region_id, "season_year": start.year,
                "window": k, "window_start": f"{w0:%Y-%m-%d}", "tile": tile, "method_version": season.method_version,
                **tile_window(scenes, masks[tile], w0, grids.get(tile))}

    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(one, sorted(jobs.items())))
    read, failed = sum(len(v) for v in jobs.values()), sum(r["failed"] for r in rows)
    print(f"    {read} scenes over {len(jobs)} tile-windows, {failed} unreadable")
    if read and failed / read > MAX_FAILED:
        raise RuntimeError(f"{failed} of {read} scenes could not be read: refusing to report partial data")

    if counties is not None and season.is_county:
        counties.append(county_means(rows))
    new = pd.DataFrame(rows).reindex(columns=TILE_COLUMNS)
    new = new.dropna(subset=["ndvi"])
    return new if done is None or done.empty else pd.concat([done, new], ignore_index=True)


# ---------------------------------------------------------------------------
# COUNTIES
# ---------------------------------------------------------------------------

def county_shapes(region_id: str) -> dict:
    """{FIPS number: geometry} for one state."""
    found = json.loads(Path(__file__).with_name("us_counties.geojson").read_text())["features"]
    return {int(f["properties"]["fips"]): shape(f["geometry"]) for f in found if f["properties"]["region_id"] == region_id}


def county_grids(season, panel: pd.DataFrame) -> dict:
    """{tile: FIPS number of each analysis cell, 0 outside the state}."""
    shapes, out = county_shapes(season.region_id), {}
    for g in panel.to_dict("records"):
        crs, size = f"EPSG:{int(g['epsg'])}", int(g["size"])
        transform = Affine(g["cell_m"], 0, g["left"], 0, -g["cell_m"], g["top"])
        here = box(*transform_bounds(crs, "EPSG:4326", g["left"], g["top"] - size * g["cell_m"],
                                     g["left"] + size * g["cell_m"], g["top"]))
        parts = [(transform_geom("EPSG:4326", crs, mapping(s)), fips) for fips, s in shapes.items() if s.intersects(here)]
        out[g["tile"]] = rasterize(parts, (size, size), transform=transform, dtype="int32") if parts \
            else np.zeros((size, size), "int32")
    return out


def county_means(rows: list) -> pd.DataFrame:
    """One row per county and window, joining the tiles a county falls on."""
    flat = [{**{k: r[k] for k in ("commodity", "region_id", "season_year", "window", "window_start", "method_version")},
             "fips": int(c), "n": n * seen, "l": l * seen, "seen": seen, "area": total}
            for r in rows for c, n, l, seen, total in r.get("counties", [])]
    if not flat:
        return pd.DataFrame(columns=COUNTY_COLUMNS)
    keys = ["commodity", "region_id", "season_year", "window", "window_start", "method_version", "fips"]
    d = pd.DataFrame(flat).groupby(keys, as_index=False).sum()
    d["ndvi"], d["lswi"], d["cover"] = d["n"] / d["seen"], d["l"] / d["seen"], d["seen"] / d["area"]
    return d[COUNTY_COLUMNS]


# ---------------------------------------------------------------------------
# REGION ESTIMATE
# ---------------------------------------------------------------------------

def additive_means(y: np.ndarray, w: np.ndarray, area: np.ndarray, tol=1e-9, steps=5000) -> np.ndarray:
    """
    Fit y[tile, window] = tile + window by weighted least squares and return
    the window means for the full panel. With no gaps and weights
    proportional to area this is exactly the area-weighted mean.
    """
    y0 = np.where(w > 0, y, 0.0)
    tile, win = np.zeros(y.shape[0]), np.zeros(y.shape[1])
    per_tile, per_win = w.sum(1), w.sum(0)
    for _ in range(steps):
        new_tile = np.divide((w * (y0 - win)).sum(1), per_tile, out=np.zeros_like(tile), where=per_tile > 0)
        new_win = np.divide((w * (y0 - new_tile[:, None])).sum(0), per_win, out=np.zeros_like(win), where=per_win > 0)
        done = max(np.abs(new_tile - tile).max(), np.abs(new_win - win).max()) < tol
        tile, win = new_tile, new_win
        if done:
            break
    known = per_tile > 0
    return np.where(per_win > 0, win + np.average(tile[known], weights=area[known]), np.nan)


def region_series(tiles: pd.DataFrame, panel: pd.DataFrame, as_of: str) -> pd.DataFrame:
    """One row per window: NDVI, LSWI, standard error, coverage and velocity per day."""
    columns = ["time", "NDVI", "LSWI", "NDVI_velocity", "NDVI_se", "coverage", "n_tiles", "provisional"]
    if tiles is None or tiles.empty:
        return pd.DataFrame(columns=columns)
    area = panel.set_index("tile")["crop_area"]
    grid = lambda c: tiles.pivot(index="tile", columns="window", values=c)
    ndvi, lswi, cover, day = (grid(c) for c in ("ndvi", "lswi", "cover", "obs_day"))
    a = area.reindex(ndvi.index).to_numpy(float)
    w = np.where(ndvi.notna(), cover.fillna(0), 0) * a[:, None]
    mean = additive_means(ndvi.to_numpy(), w, a)

    # Jackknife over tiles: how much would another set of tiles have said?
    n = len(a)
    if n >= 3:
        drop = np.array([additive_means(np.delete(ndvi.to_numpy(), i, 0), np.delete(w, i, 0), np.delete(a, i), 1e-6)
                         for i in range(n)])
        ok = np.isfinite(drop)
        centre = np.nanmean(drop, axis=0)
        k = ok.sum(0)
        se = np.sqrt((k - 1) / k * np.nansum((drop - centre) ** 2, axis=0))
    else:
        se = np.full(mean.shape, np.nan)

    starts = pd.to_datetime(tiles.drop_duplicates("window").set_index("window")["window_start"]).reindex(ndvi.columns)
    seen_day = np.nansum(np.nan_to_num(day.to_numpy()) * w, axis=0) / w.sum(0)
    out = pd.DataFrame({
        "time": starts.to_numpy(), "NDVI": mean, "LSWI": additive_means(lswi.to_numpy(), w, a), "NDVI_se": se,
        "coverage": w.sum(0) / area.sum(), "n_tiles": (w > 0).sum(0),
    })
    out["provisional"] = out["time"] + pd.Timedelta(days=WINDOW_DAYS + SETTLE_DAYS) > pd.Timestamp(as_of)
    out["_seen"] = starts.to_numpy() + pd.to_timedelta(seen_day, unit="D").to_numpy()
    out = out[out["coverage"] >= MIN_REGION_COVER].sort_values("time").reset_index(drop=True)
    # Divide by the real gap between observations, and look back only, so a
    # live value and a historical one are computed from the same information.
    gap = out["_seen"].diff().dt.total_seconds() / 86400
    out["NDVI_velocity"] = out["NDVI"].diff() / gap.where(gap.between(WINDOW_DAYS / 2, WINDOW_DAYS * 2.5))
    return out[columns]


# ---------------------------------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------------------------------

def tiles_path(data_dir: str, season) -> str:
    return os.path.join(data_dir, f"{season.commodity}_{season.region_id}.csv")


def save_counties(new: pd.DataFrame, folder: str, season, year: int) -> None:
    """Replace the windows just measured, keep the rest."""
    if new.empty:
        return
    os.makedirs(folder, exist_ok=True)
    path = tiles_path(folder, season)
    if os.path.exists(path):
        old = pd.read_csv(path)
        again = (old["season_year"] == year) & old["window"].isin(new["window"]) | (old["method_version"] != season.method_version)
        new = pd.concat([old[~again], new], ignore_index=True) if (~again).any() else new
    new.sort_values(["season_year", "window", "fips"]).round(
        {"ndvi": 4, "lswi": 4, "area": 1, "cover": 3}).to_csv(path, index=False)


def season_series(season, season_start: str, until: str, data_dir: str = "quantagri_tiles",
                  panel_dir: str = "quantagri_panel", save: bool = True, as_of: str = None,
                  county_dir: str = "quantagri_counties") -> pd.DataFrame:
    """
    Measure, store the tile values, and return the region series.
    `as_of` is the run date, if later than `until` (a finished season).
    """
    path, year = tiles_path(data_dir, season), pd.Timestamp(season_start).year
    stored = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=TILE_COLUMNS)
    counties = []
    tiles = measure_tiles(season, season_start, until, panel_dir, stored[stored["season_year"] == year], counties=counties)
    if save and counties:
        save_counties(counties[0], county_dir, season, year)
    if save and tiles is not None and not tiles.empty:
        os.makedirs(data_dir, exist_ok=True)
        keep = stored[stored["season_year"] != year]
        both = pd.concat([keep, tiles], ignore_index=True) if len(keep) else tiles
        both.sort_values(["season_year", "window", "tile"]).round(
            {"ndvi": 4, "lswi": 4, "obs_day": 2, "cover": 3}).to_csv(path, index=False)
    return region_series(tiles, build_panel(season, panel_dir), as_of or until)
