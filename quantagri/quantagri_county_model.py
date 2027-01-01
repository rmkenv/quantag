"""
COUNTY YIELD MODEL
------------------
Ten state seasons cannot support more than one predictor. Counties add
hundreds of observations, so heat and rain can join NDVI:

    yield, % from the county's own trend  =  a + b NDVI + c heat + d rain + e rain^2

Every predictor is measured from that county's own average, over key months
fixed in advance from crop biology. One equation is fitted per crop, across
all its counties, weighted by harvested area.

Counties in one summer share the same weather, so a hundred counties are NOT a
hundred independent tests. The unit of testing is therefore the year:
  - each score leaves a whole year out, in every state
  - the permutation test shuffles whole years, keeping the map intact
  - county predictions are added up to the state, where USDA's own figure is
    the yardstick
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from quantagri_commodity_config import ACTIVE_SEASONS
from quantagri_stats import current_method, month_of

SETS = {"ndvi": ["ndvi"], "weather": ["heat", "rain", "rain2"], "both": ["ndvi", "heat", "rain", "rain2"]}
MODEL = "both"             # decided before any result was seen. The others are only reported
MIN_SEASONS, PERMUTATIONS = 8, 499
MIN_TREND_YEARS, MIN_FEATURE_YEARS = 10, 4
MIN_COVER = 0.2            # share of a county's crop that must be seen in a window
MIN_STATE_AREA = 0.5       # share of a state's harvested area the predictors must cover


# ---------------------------------------------------------------------------
# DATA
# ---------------------------------------------------------------------------

def key_month_ndvi(rows: pd.DataFrame, months: list) -> pd.Series:
    """{(fips, season): mean NDVI over the key months}, only where every key month was seen."""
    if rows.empty:
        return pd.Series(dtype=float)
    d = current_method(rows)
    d = d[d["cover"] >= MIN_COVER]
    if d.empty:
        return pd.Series(dtype=float)
    d = d.assign(month=month_of(d["window_start"]).dt.month.to_numpy())
    wide = d[d["month"].isin(months)].pivot_table(index=["fips", "season_year"], columns="month", values="ndvi")
    return wide.reindex(columns=months).dropna().mean(axis=1)


def key_month_weather(monthly: pd.DataFrame, cells: pd.DataFrame, months: list) -> pd.DataFrame:
    """Heat and rain over the key months by (fips, year), only where every day but a few is in."""
    if monthly.empty:
        return pd.DataFrame(columns=["heat", "rain"])
    d = monthly[monthly["month"].isin(months) & (monthly["days"] >= 28)]
    g = d.groupby(["cell", "year"]).agg(heat=("kdd", "sum"), rain=("rain_mm", "sum"), n=("month", "nunique"))
    g = g[g["n"] == len(months)].drop(columns="n").reset_index()
    return g.merge(cells[["fips", "cell"]], on="cell").set_index(["fips", "year"])[["heat", "rain"]]


class Panel:
    """Counties by years, for one crop."""

    def __init__(self, commodity, counties, ndvi_files, monthly, cells, state_yields, forecasts):
        self.commodity = commodity
        self.seasons = [s for s in ACTIVE_SEASONS if s.is_county and s.commodity == commodity]
        y = counties[counties["commodity"] == commodity]
        frames = []
        for s in self.seasons:
            months = list(s.yield_months)
            mine = y[y["region_id"] == s.region_id].set_index(["fips", "year"])
            if mine.empty:
                continue
            f = key_month_weather(monthly, cells, months)
            f = f[f.index.get_level_values(0).isin(mine.index.get_level_values(0))]
            n = key_month_ndvi(ndvi_files.get(s.region_id, pd.DataFrame()), months).rename("ndvi")
            n.index = n.index.set_names(["fips", "year"]) if len(n) else mine.index[:0]
            d = mine[["yield", "harvested_acres"]].join([f, n], how="outer")
            frames.append(d.assign(region_id=s.region_id))
        d = pd.concat(frames) if frames else pd.DataFrame()
        self.empty = d.empty
        if self.empty:
            return
        d.index = d.index.set_names(["fips", "year"])
        self.years = np.arange(d.index.get_level_values("year").min(), d.index.get_level_values("year").max() + 1)
        region = d.reset_index().groupby("fips")["region_id"].first()
        self.fips, self.region = region.index.to_numpy(), region.to_numpy()
        grid = lambda c: d[c].unstack("year").reindex(index=self.fips, columns=self.years).to_numpy(float)
        self.y = grid("yield")
        with np.errstate(all="ignore"):
            acres = np.array([np.nanmean(r[-10:]) if np.isfinite(r[-10:]).any() else np.nan for r in grid("harvested_acres")])
        self.area = np.nan_to_num(acres)
        self.x = {"ndvi": grid("ndvi"), "heat": grid("heat"), "rain": grid("rain")}
        pick = lambda t, col: {s.region_id: t[(t["commodity"] == commodity) & (t["region_id"] == s.region_id)]
                               .groupby("year")[col].last().reindex(self.years).to_numpy(float) for s in self.seasons}
        self.state = pick(state_yields, "official_yield")
        self.usda = {s.region_id: pick(forecasts[forecasts["month"] == s.yield_months[-1]], "forecast")[s.region_id]
                     for s in self.seasons} if len(forecasts) else {}
        # The model sees the whole last key month, USDA's figure of that month only its start.
        # The fair rival is the report that comes out next.
        self.next = {s.region_id: pick(forecasts[forecasts["month"] == s.yield_months[-1] + 1], "forecast")[s.region_id]
                     for s in self.seasons} if len(forecasts) else {}

    def features(self, names: list, train: np.ndarray, order: np.ndarray = None) -> np.ndarray:
        """
        counties x years x predictors, each measured from the county's average
        over `train`. `order` takes each year's map from another year.
        """
        take = lambda a: a if order is None else a[:, order]
        out = []
        for name in names:
            raw = take(self.x["rain" if name == "rain2" else name])
            seen = np.isfinite(raw) & train
            count = seen.sum(1)
            mean = np.divide(np.where(seen, raw, 0).sum(1), count, out=np.full(len(raw), np.nan), where=count >= MIN_FEATURE_YEARS)
            v = raw - mean[:, None]
            if name.startswith("rain"):
                v = v / np.maximum(mean, 1)[:, None]
            out.append(v ** 2 if name == "rain2" else v)
        return np.stack(out, axis=-1)


def line(y: np.ndarray, years: np.ndarray, use: np.ndarray, at: int, least: int) -> tuple:
    """Straight-line fit per row over the years in `use`. (fitted values, value at index `at`)."""
    w = (np.isfinite(y) & use).astype(float)
    n = w.sum(1)
    t = years - years[at]
    yy = np.where(w > 0, y, 0)
    st, stt, sy, sty = (w * t).sum(1), (w * t * t).sum(1), yy.sum(1), (yy * t).sum(1)
    with np.errstate(all="ignore"):
        slope = (n * sty - st * sy) / (n * stt - st ** 2)
        base = (sy - slope * st) / n
    base[n < least] = np.nan
    return base[:, None] + slope[:, None] * t, base


def predict(p: Panel, names: list, year: int, train: np.ndarray, order=None, cache: dict = None) -> dict:
    """{region: (prediction, trend)} for one year, fitted on the years in `train` only."""
    at = int(year - p.years[0])
    train = train.copy()
    train[at] = False
    if cache is None or at not in cache:
        fit, _ = line(p.y, p.years, train, at, MIN_TREND_YEARS)
        with np.errstate(all="ignore"):
            off = np.where(train & (fit > 0), p.y / fit - 1, np.nan)
        trends = {r: line(v[None], p.years, train, at, MIN_TREND_YEARS)[1][0] for r, v in p.state.items()}
        if cache is not None:
            cache[at] = (off, trends)
    else:
        off, trends = cache[at]
    x = p.features(names, train, order)
    ok = np.isfinite(off) & np.isfinite(x).all(-1) & (p.area > 0)[:, None]
    if ok.sum() < 30:
        return {}
    w = np.broadcast_to(p.area[:, None], off.shape)[ok]
    a = np.column_stack([np.ones(ok.sum()), x[ok]])
    try:
        beta = np.linalg.solve((a * w[:, None]).T @ a, (a * w[:, None]).T @ off[ok])
    except np.linalg.LinAlgError:
        return {}
    new = x[:, at]
    known = np.isfinite(new).all(-1) & (p.area > 0)
    guess = beta[0] + np.where(known[:, None], np.nan_to_num(new), 0) @ beta[1:]
    out = {}
    for region in p.state:
        here = p.region == region
        area = p.area * here
        if area.sum() == 0 or area[known].sum() < MIN_STATE_AREA * area.sum() or not np.isfinite(trends[region]):
            continue
        shift = (area * known * guess).sum() / (area * known).sum()
        out[region] = (trends[region] * (1 + shift), trends[region])
    return out


def usable_years(p: Panel, names: list) -> np.ndarray:
    """Years with final yields and predictors for at least part of the crop."""
    have = np.ones(len(p.years), bool)
    for n in {"rain" if n == "rain2" else n for n in names}:
        have &= (np.isfinite(p.x[n]) * p.area[:, None]).sum(0) >= 0.2 * p.area.sum()
    final = np.any([np.isfinite(v) for v in p.state.values()], axis=0)
    return p.years[have & final]


def evaluate(p: Panel, names: list, permutations: int = PERMUTATIONS, years=None, seed: int = 0) -> dict:
    """{region: scores}, leaving one year out at a time."""
    years = usable_years(p, names) if years is None else years
    train = np.any([np.isfinite(v) for v in p.state.values()], axis=0)
    cache, rng = {}, np.random.default_rng(seed)
    run = lambda order=None: {int(y): predict(p, names, int(y), train, order, cache) for y in years}
    real = run()
    index = {r: [i for i, y in enumerate(years) if r in real[int(y)] and np.isfinite(p.state[r][y - p.years[0]])] for r in p.state}

    def errors(pred: dict, r: str) -> np.ndarray:
        return np.array([(p.state[r][years[i] - p.years[0]] - pred[int(years[i])].get(r, (np.nan, 0))[0]) for i in index[r]])

    out = {}
    for r in p.state:
        out[r] = {"n_seasons": len(index[r])}
        if len(index[r]) < MIN_SEASONS:
            continue
        ys = [int(years[i]) for i in index[r]]
        actual = np.array([p.state[r][y - p.years[0]] for y in ys])
        e, t = errors(real, r), actual - np.array([real[y][r][1] for y in ys])
        out[r].update(skill=1 - (e ** 2).sum() / (t ** 2).sum(), rmse=float(np.sqrt((e ** 2).mean())))
        for name, rival in (("skill_vs_usda", p.usda), ("skill_vs_next_usda", p.next)):
            u = np.array([rival[r][y - p.years[0]] for y in ys]) if r in rival else np.full(len(ys), np.nan)
            both = np.isfinite(u)
            if both.sum() >= MIN_SEASONS:
                out[r][name] = 1 - (e[both] ** 2).sum() / ((actual - u)[both] ** 2).sum()
    tested = [r for r in out if "skill" in out[r]]
    if tested and permutations:
        at = np.array([y - p.years[0] for y in years])
        as_good = dict.fromkeys(tested, 0)
        for _ in range(permutations):
            order = np.arange(len(p.years))
            order[at] = rng.permutation(at)
            fake = run(order)
            for r in tested:
                e = errors(fake, r)
                as_good[r] += np.nansum(e ** 2) * len(e) / max(np.isfinite(e).sum(), 1) <= (errors(real, r) ** 2).sum()
        for r in tested:
            out[r]["p_value"] = (1 + as_good[r]) / (permutations + 1)
    return out


def walk_forward(p: Panel, names: list, least: int) -> pd.DataFrame:
    """What the model would have said each year knowing only earlier years."""
    rows, years = [], usable_years(p, names)
    for y in years[least:]:
        for r, (pred, trend) in predict(p, names, int(y), p.years < y).items():
            rows.append({"commodity": p.commodity, "region_id": r, "year": int(y), "predicted": pred, "trend": trend})
    return pd.DataFrame(rows, columns=["commodity", "region_id", "year", "predicted", "trend"])


def read(path: str) -> pd.DataFrame:
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()


def load_panels(root: str = ".") -> dict:
    """{crop: Panel} from the repository's files. Empty if county yields were never fetched."""
    from quantagri_weather import cells
    here = lambda f: os.path.join(root, f)
    counties, state, forecasts = read(here("county_yields.csv")), read(here("official_yields.csv")), read(here("usda_forecasts.csv"))
    if counties.empty or state.empty:
        return {}
    state = state[state["source"].fillna("").str.strip() != ""]
    out = {}
    for commodity in ("corn", "soy", "wheat"):
        ndvi = {s.region_id: read(here(f"quantagri_counties/{commodity}_{s.region_id}.csv"))
                for s in ACTIVE_SEASONS if s.is_county and s.commodity == commodity}
        p = Panel(commodity, counties, ndvi, read(here("quantagri_weather/monthly.csv")), cells(), state, forecasts)
        if not p.empty:
            out[commodity] = p
    return out


def report(panels: dict, permutations: int = PERMUTATIONS) -> pd.DataFrame:
    """Scores of every version on the same seasons, plus weather alone over its longer record."""
    rows = []
    for commodity, p in panels.items():
        same = usable_years(p, SETS["both"])
        for name, years in (("both", same), ("ndvi", same), ("weather", same), ("weather since 2000", usable_years(p, SETS["weather"]))):
            if len(years) == 0:
                continue
            for r, s in evaluate(p, SETS[name.split()[0]], permutations, years).items():
                rows.append({"commodity": commodity, "region_id": r, "model": name, **s})
    return pd.DataFrame(rows, columns=["commodity", "region_id", "model", "n_seasons", "skill", "p_value", "rmse", "skill_vs_usda", "skill_vs_next_usda"])
