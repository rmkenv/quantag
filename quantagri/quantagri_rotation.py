"""
WHERE THE CROP IS THIS YEAR
---------------------------
Corn and soybeans swap fields, so a map of "land that often grows corn" is
also a map of land that often grows soybeans, and the two read the same.

USDA's crop map for a season comes out after harvest. Using it for past
seasons and something else for the live one would compare two different
things, and would use hindsight. So every season, past or live, uses the two
maps that existed before planting:

    corn       corn two years ago, then soybeans or corn
    soybeans   corn last year and soybeans the year before

Where the season's own map has since come out, it is used only to report how
often that guess was right.
"""
import io
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.transform import Affine
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds, transform_geom
from shapely.geometry import box, mapping, shape

from quantagri_imagery import MIN_SHARE_ROTATION, search, sign

CORN, SOY = (1, 12, 13), (5,)       # codes of the Cropland Data Layer
ARCHIVE_ENDS = 2021                 # Planetary Computer holds 2008 to 2021
FIPS = {"iowa_us": 19, "illinois_us": 17, "indiana_us": 18, "minnesota_us": 27, "nebraska_us": 31, "ohio_us": 39}
CACHE = Path("/tmp/quantagri_cdl")
_lock = threading.Lock()


def expected(crop: str, last: np.ndarray, before: np.ndarray) -> np.ndarray:
    """Fields expected to carry the crop, from the codes of the last two years."""
    corn1, soy1, corn2, soy2 = np.isin(last, CORN), np.isin(last, SOY), np.isin(before, CORN), np.isin(before, SOY)
    # Soybeans two years running say little: in Ohio most such fields grow them again
    return corn2 & (soy1 | corn1) if crop == "corn" else soy2 & corn1


def download_state(year: int, region_id: str) -> str:
    """Local path of one state's crop map, for years the archive does not hold."""
    fips = FIPS[region_id]
    path = CACHE / f"CDL_{year}_{fips:02d}.tif"
    with _lock:
        if path.exists():
            return str(path)
        CACHE.mkdir(parents=True, exist_ok=True)
        host, errors = "https://nassgeodata.gmu.edu", []
        for how in ("cache", "service"):
            try:
                if how == "cache":
                    r = requests.get(f"{host}/nass_data_cache/byfips/CDL_{year}_{fips:02d}.zip", timeout=600)
                    r.raise_for_status()
                    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                        data = z.read(next(n for n in z.namelist() if n.lower().endswith(".tif")))
                else:
                    r = requests.get(f"{host}/axis2/services/CDLService/GetCDLFile", timeout=600,
                                     params={"year": year, "fips": f"{fips:02d}"})
                    r.raise_for_status()
                    link = r.text.split("<returnURL>")[1].split("</returnURL>")[0]
                    r = requests.get(link.replace("http://", "https://"), timeout=600)
                    r.raise_for_status()
                    data = r.content
                path.write_bytes(data)
                with rasterio.open(path):
                    return str(path)
            except Exception as e:
                path.unlink(missing_ok=True)
                errors.append(f"{how}: {type(e).__name__} {str(e)[:120]}")
        raise RuntimeError(f"No crop map for {region_id} {year} ({'; '.join(errors)})")


def crop_maps(season, year: int, geom) -> list:
    """Rasters of USDA crop codes for one year: [(path or URL, geometry or None)]."""
    if year > ARCHIVE_ENDS:
        return [(download_state(year, season.region_id), None)]
    items = search("usda-cdl", geom, f"{year}-01-01/{year}-12-31", {"usda_cdl:type": {"eq": "cropland"}})
    items = [i for i in items if "cropland" in i.assets and str(year) in i.id] or [i for i in items if "cropland" in i.assets]
    if not items:
        raise RuntimeError(f"No crop map for {season.region_id} {year}")
    return [(i.assets["cropland"].href, shape(i.geometry)) for i in items]


def read_codes(maps: list, crs, transform, size: int, here) -> np.ndarray:
    """Crop codes on a 6 x 6 sub-grid of each analysis cell."""
    fine = np.zeros((size * 6, size * 6), "uint8")
    for href, footprint in maps:
        if footprint is not None and not footprint.intersects(here):
            continue
        with rasterio.open(sign(href)) as src:
            with WarpedVRT(src, crs=crs, transform=transform * Affine.scale(1 / 6), width=size * 6, height=size * 6,
                           resampling=Resampling.nearest, src_nodata=0, nodata=0) as vrt:
                fine = np.maximum(fine, vrt.read(1))
    return fine


def rotation_masks(season, panel, year: int, geom) -> dict:
    """{tile: share of each cell expected to carry the crop in `year`}."""
    last, before = crop_maps(season, year - 1, geom), crop_maps(season, year - 2, geom)
    actual = None
    if year < pd.Timestamp.now().year:
        try:
            actual = crop_maps(season, year, geom)
        except Exception as e:
            print(f"    Cannot check the {year} mask: {e}")
    codes = CORN if season.commodity == "corn" else SOY

    def one(g):
        size, crs = int(g["size"]), f"EPSG:{int(g['epsg'])}"
        transform = Affine(g["cell_m"], 0, g["left"], 0, -g["cell_m"], g["top"])
        edge = size * g["cell_m"]
        here = box(*transform_bounds(crs, "EPSG:4326", g["left"], g["top"] - edge, g["left"] + edge, g["top"]))
        read = lambda maps: read_codes(maps, crs, transform, size, here)
        by_cell = lambda a: a.reshape(size, 6, size, 6).mean(axis=(1, 3))
        share = by_cell(expected(season.commodity, read(last), read(before)))
        inside = geometry_mask([transform_geom("EPSG:4326", crs, mapping(geom))], (size, size), transform, invert=True)
        mask = np.where(inside & (share >= MIN_SHARE_ROTATION), share, 0).astype("float32")
        hit = float((by_cell(np.isin(read(actual), codes)) * (mask > 0)).sum()) if actual else 0.0
        return g["tile"], mask, hit

    with ThreadPoolExecutor(8) as pool:
        done = list(pool.map(one, panel.to_dict("records")))
    out = {tile: mask for tile, mask, _ in done}
    hit, total = sum(d[2] for d in done), sum(float((m > 0).sum()) for m in out.values())
    area = sum(m.sum() for m in out.values()) * panel["cell_m"].iloc[0] ** 2 / 1e10
    if area == 0:
        raise RuntimeError(f"Rotation mask is empty for {season.label} {year}")
    right = f", {hit / total:.0%} of it was {season.commodity}" if actual and total else ""
    print(f"    Mask {year}: {area:.2f} Mha{right}")
    return out
