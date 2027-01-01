"""
Regions and seasons. Keep web/lib/regions.ts in step; a test checks it.

`yield_months` are fixed in advance from crop biology. They are never chosen
by looking for the best correlation.
"""
from dataclasses import dataclass
from typing import Tuple

import pandas as pd


@dataclass
class GrowingSeason:
    label: str
    commodity: str
    region_id: str
    geometry: Tuple[float, float, float, float]   # min_lat, min_lon, max_lat, max_lon
    start_month: int
    end_month: int                                # before start_month if the season crosses New Year
    boundary: str                                 # id in region_boundaries.geojson
    yield_months: Tuple[int, ...]                 # when yield is set
    greenup_months: Tuple[int, ...]               # for spectral velocity

    @property
    def is_county(self) -> bool:
        """US grain: USDA publishes county yields, so it is measured and modelled by county."""
        return self.region_id.endswith("_us") and self.commodity in ("corn", "soy", "wheat")

    @property
    def rotates(self) -> bool:
        """Corn and soybeans swap fields, so the mask has to follow the rotation."""
        return self.is_county and self.commodity in ("corn", "soy")

    @property
    def active(self) -> bool:
        """Measured daily. The rest are paused: no sourced yields to test them against."""
        return self.is_county or (self.commodity, self.region_id) in TESTABLE_ABROAD

    @property
    def method_version(self) -> int:
        return 4 if self.is_county else 3

    def crosses_year(self) -> bool:
        return self.end_month < self.start_month


TESTABLE_ABROAD = {("soy", "mato_grosso_br"), ("corn", "mato_grosso_br"), ("soy", "buenos_aires_ar")}
WORLD = (-90.0, -180.0, 90.0, 180.0)              # no box: use the whole boundary
CORN, SOY = ((7, 8), (6, 7)), ((8,), (6, 7))


def _region(commodity, region_id, label, start, end, months, box=WORLD, boundary=None):
    return GrowingSeason(label, commodity, region_id, box, start, end,
                         boundary or region_id.rsplit("_", 1)[0], *months)


COMMODITY_SEASONS = [
    # US corn and soy: silking and grain fill, pod fill
    _region("corn", "iowa_us",      "Corn, Iowa",      5, 9, CORN),
    _region("corn", "illinois_us",  "Corn, Illinois",  5, 9, CORN),
    _region("corn", "indiana_us",   "Corn, Indiana",   5, 9, CORN),
    _region("corn", "minnesota_us", "Corn, Minnesota", 5, 9, CORN),
    _region("corn", "nebraska_us",  "Corn, Nebraska",  5, 9, CORN),
    _region("corn", "ohio_us",      "Corn, Ohio",      5, 9, CORN),
    _region("soy",  "iowa_us",      "Soybeans, Iowa",      5, 10, SOY),
    _region("soy",  "illinois_us",  "Soybeans, Illinois",  5, 10, SOY),
    _region("soy",  "indiana_us",   "Soybeans, Indiana",   5, 10, SOY),
    _region("soy",  "minnesota_us", "Soybeans, Minnesota", 5, 10, SOY),
    _region("soy",  "nebraska_us",  "Soybeans, Nebraska",  5, 10, SOY),
    _region("corn", "heilongjiang_cn", "Corn, Heilongjiang", 5, 9, CORN),

    # Southern hemisphere
    _region("soy",  "mato_grosso_br",  "Soybeans, Mato Grosso",        10, 3, ((12, 1), (11, 12))),
    _region("corn", "mato_grosso_br",  "Second-crop corn, Mato Grosso", 2, 7, ((4, 5), (3, 4))),
    _region("soy",  "buenos_aires_ar", "Soybeans, Buenos Aires",       11, 4, ((2,), (12, 1))),

    # Winter wheat around heading; Saskatchewan is spring wheat
    _region("wheat", "kansas_us",       "Winter wheat, Kansas",       3, 6, ((4, 5), (3, 4))),
    _region("wheat", "oklahoma_us",     "Winter wheat, Oklahoma",     2, 6, ((3, 4), (2, 3))),
    _region("wheat", "colorado_us",     "Winter wheat, Colorado",     3, 7, ((5, 6), (4, 5))),
    _region("wheat", "rostov_ru",       "Winter wheat, Rostov",       3, 7, ((5, 6), (4, 5))),
    _region("wheat", "saskatchewan_ca", "Spring wheat, Saskatchewan", 5, 9, ((7,), (6, 7))),
    _region("wheat", "grand_est_fr",    "Winter wheat, Grand Est",    3, 7, ((4, 5), (3, 4))),

    # Sugarcane, main growth in the wet season
    _region("sugar", "sao_paulo_br",     "Sugarcane, São Paulo",     10, 4, ((1, 2), (11, 12))),
    _region("sugar", "uttar_pradesh_in", "Sugarcane, Uttar Pradesh",  2, 11, ((8, 9), (6, 7))),

    # Cotton is split where planting dates differ by weeks within one state
    _region("cotton", "south_texas_us",    "Cotton, South Texas",    4, 9,  ((6, 7), (5, 6)), (25.8, -106.6, 31.5, -93.5), "texas"),
    _region("cotton", "north_texas_us",    "Cotton, North Texas",    5, 10, ((7, 8), (6, 7)), (31.5, -106.6, 36.5, -93.5), "texas"),
    _region("cotton", "xinjiang_tarim_cn", "Cotton, Tarim Basin",    4, 9,  ((7, 8), (6, 7)), (34.3, 73.5, 41.5, 96.4), "xinjiang"),
    _region("cotton", "xinjiang_north_cn", "Cotton, North Xinjiang", 5, 9,  ((7, 8), (6, 7)), (41.5, 73.5, 49.2, 96.4), "xinjiang"),
]


ACTIVE_SEASONS = [s for s in COMMODITY_SEASONS if s.active]


def get_season_date_range(season: GrowingSeason, year: int) -> Tuple[str, str]:
    """First and last day of the season that starts in `year`."""
    start = pd.Timestamp(year=year, month=season.start_month, day=1)
    end = pd.Timestamp(year=year + season.crosses_year(), month=season.end_month, day=1) + pd.offsets.MonthEnd(1)
    return f"{start:%Y-%m-%d}", f"{end:%Y-%m-%d}"


def get_season(commodity: str, region_id: str) -> GrowingSeason:
    for s in COMMODITY_SEASONS:
        if (s.commodity, s.region_id) == (commodity, region_id):
            return s
    raise ValueError(f"No region {commodity}/{region_id}")
