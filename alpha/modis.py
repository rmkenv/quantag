"""
MODIS NDVI over wheat, by county, for Kansas, Oklahoma and Colorado.

    python alpha/modis.py --years 2000 2001 2002

Writes alpha/data/ndvi_<year>.csv: satellite, start, fips, ndvi, cover, area.
A finished year is not measured again.
"""
import argparse
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import Affine
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds, transform_geom
from rasterio.windows import Window
from shapely.geometry import box, mapping, shape
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "quantagri"))
from quantagri_imagery import county_shapes, decode_cdl, search, sign

STATES = ("kansas_us", "oklahoma_us", "colorado_us")
TILES = ("h09v04", "h09v05", "h10v05")
FIRST_DAY, LAST_DAY = 33, 177        # day of year on which a composite may start
MIN_SHARE, SUB = 0.30, 4
NDVI, QUALITY = "250m_16_days_NDVI", "250m_16_days_pixel_reliability"
DATA = Path(__file__).parent / "data"


def parse_id(item_id: str):
    """('terra' or 'aqua', start date, tile, production stamp) from a granule name."""
    m = re.match(r"(MOD|MYD)13Q1\.A(\d{4})(\d{3})\.(h\d{2}v\d{2})\.\d{3}\.(\d+)", item_id)
    if not m:
        return None
    start = pd.Timestamp(int(m[2]), 1, 1) + pd.Timedelta(days=int(m[3]) - 1)
    return {"MOD": "terra", "MYD": "aqua"}[m[1]], start, m[4], m[5]


def newest(items: list) -> dict:
    """{(satellite, start, tile): item}, newest production of each."""
    out = {}
    for i in items:
        p = parse_id(i.id)
        if p and p[2] in TILES and FIRST_DAY <= p[1].dayofyear <= LAST_DAY:
            key = p[:3]
            if key not in out or p[3] > out[key][0]:
                out[key] = (p[3], i)
    return {k: v[1] for k, v in out.items()}


def wheat_grid(path: str, layers: list, shapes: dict):
    """(flat pixel positions, wheat share, county) of one MODIS tile."""
    with rasterio.open(sign(path)) as src:
        crs, transform, size = src.crs, src.transform, src.width
    share = np.zeros((size, size), "float32")
    fine = transform * Affine.scale(1 / SUB)
    for item in layers:
        footprint = shape(item.geometry)
        with rasterio.open(sign(item.assets["wheat"].href)) as src:
            with WarpedVRT(src, crs=crs, transform=fine, width=size * SUB, height=size * SUB, resampling=Resampling.nearest) as vrt:
                step = 300
                for row in range(0, size, step):
                    n = min(step, size - row)
                    w, s, e, nn = rasterio.windows.bounds(Window(0, row, size, n), transform)
                    if not box(*transform_bounds(crs, "EPSG:4326", w, s, e, nn)).intersects(footprint):
                        continue
                    a = decode_cdl(vrt.read(1, window=Window(0, row * SUB, size * SUB, n * SUB), masked=True))
                    share[row:row + n] = np.maximum(share[row:row + n], a.reshape(n, SUB, size, SUB).mean(axis=(1, 3)))
    county = rasterize([(transform_geom("EPSG:4326", crs, mapping(g)), f) for f, g in shapes.items()], (size, size),
                       transform=transform, dtype="int32")
    keep = np.flatnonzero((share.ravel() >= MIN_SHARE) & (county.ravel() > 0))
    return keep, share.ravel()[keep], county.ravel()[keep]


def read(item, tries: int = 4):
    for attempt in range(tries):
        try:
            with rasterio.open(sign(item.assets[NDVI].href)) as src:
                v = src.read(1).ravel()
            with rasterio.open(sign(item.assets[QUALITY].href)) as src:
                q = src.read(1).ravel()
            return v, q
        except rasterio.errors.RasterioIOError:
            if attempt == tries - 1:
                raise
            time.sleep(5 * 2 ** attempt)


def by_county(v, q, grid) -> pd.DataFrame:
    """Share-weighted sums per county over good pixels."""
    keep, share, county = grid
    v, q = v[keep].astype("float32"), q[keep]
    good = np.isin(q, (0, 1)) & (v > -2000) & (v <= 10000)
    d = pd.DataFrame({"fips": county, "area": share, "seen": share * good, "sum": np.where(good, share * v / 10000, 0)})
    return d.groupby("fips", as_index=False).sum()


def measure(year: int) -> pd.DataFrame:
    shapes = {f: g for s in STATES for f, g in county_shapes(s).items()}
    area = unary_union(list(shapes.values()))
    found = newest(search("modis-13Q1-061", area, f"{year}-01-15/{year}-07-15"))
    if not found:
        raise RuntimeError(f"No MODIS scenes for {year}")
    layers = search("usda-cdl", area, query={"usda_cdl:type": {"eq": "frequency"}})
    grids = {}
    for tile in TILES:
        sample = next((i for k, i in found.items() if k[2] == tile), None)
        if sample is None:
            raise RuntimeError(f"No scenes for {tile} in {year}")
        grids[tile] = wheat_grid(sample.assets[NDVI].href, layers, shapes)
    print(f"{year}: {len(found)} scenes, {sum(g[1].sum() for g in grids.values()) * 231.656 ** 2 / 1e10:.2f} Mha of wheat a year", flush=True)

    def one(job):
        (sat, start, tile), item = job
        return by_county(*read(item), grids[tile]).assign(satellite=sat, start=f"{start:%Y-%m-%d}", tile=tile)

    with ThreadPoolExecutor(6) as pool:
        d = pd.concat(pool.map(one, sorted(found.items(), key=lambda kv: kv[0])))
    # A date is used only if every tile was there: otherwise the area would change
    full = d.groupby(["satellite", "start"])["tile"].transform("nunique") == len(TILES)
    d = d[full].groupby(["satellite", "start", "fips"], as_index=False)[["area", "seen", "sum"]].sum()
    d["ndvi"] = (d["sum"] / d["seen"].where(d["seen"] > 0)).round(4)
    d["cover"] = (d["seen"] / d["area"]).round(3)
    return d.assign(area=d["area"].round(1))[["satellite", "start", "fips", "ndvi", "cover", "area"]]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--years", nargs="+", type=int, required=True)
    a = p.parse_args()
    DATA.mkdir(exist_ok=True)
    failed = []
    for year in a.years:
        out = DATA / f"ndvi_{year}.csv"
        if out.exists():
            continue
        try:
            d = measure(year)
            d.to_csv(out, index=False)
            print(f"  {d.start.nunique()} dates, mean NDVI {np.average(d.ndvi.fillna(0), weights=d.area * d.cover):.3f}", flush=True)
        except Exception as e:
            failed.append(year)
            print(f"  {year} FAILED: {type(e).__name__}: {str(e)[:300]}", flush=True)
    sys.exit(f"Failed: {failed}" if failed else 0)
