"""Small-sample statistics shared by the monitor, the analysis and the yield model."""
import numpy as np
import pandas as pd
from scipy import stats

from quantagri_commodity_config import COMMODITY_SEASONS
from quantagri_imagery import METHOD_VERSION, WINDOW_DAYS

VERSIONS = {(s.commodity, s.region_id): s.method_version for s in COMMODITY_SEASONS}

MIN_SEASONS = 4      # past seasons needed before a value can be called unusual


def month_of(window_start) -> pd.Series:
    """A window belongs to the month holding its midpoint."""
    return pd.to_datetime(pd.Series(window_start)) + pd.Timedelta(days=WINDOW_DAYS // 2)


def current_method(df: pd.DataFrame) -> pd.DataFrame:
    """Rows measured the current way. Older ones covered other land and carry the 2022 offset."""
    if "method_version" not in df:
        return df.iloc[0:0]
    version = pd.to_numeric(df["method_version"], errors="coerce")
    if "region_id" not in df or "commodity" not in df:
        return df[version == METHOD_VERSION]
    wanted = [VERSIONS.get(k, METHOD_VERSION) for k in zip(df["commodity"], df["region_id"])]
    return df[version == np.array(wanted, float)]


def anomaly(value: float, past) -> tuple[float, float]:
    """
    (z, p) for one new value against n past ones. Uses the prediction
    interval, t with n - 1 degrees of freedom, because the mean and spread
    are themselves estimated from few seasons. A plain z-score of 2 from five
    seasons happens by chance about 14% of the time, not 5%.
    z is the normal score with the same p, so it is comparable across n.
    """
    past = np.asarray(past, float)
    past = past[np.isfinite(past)]
    n = len(past)
    if n < MIN_SEASONS or not np.isfinite(value) or past.std(ddof=1) == 0:
        return np.nan, np.nan
    t = (value - past.mean()) / (past.std(ddof=1) * np.sqrt(1 + 1 / n))
    p = 2 * stats.t.sf(abs(t), n - 1)
    return float(np.sign(t) * stats.norm.isf(p / 2)), float(p)


def q_values(p) -> np.ndarray:
    """Benjamini-Hochberg. With ten regions, one false alarm at p < 0.1 is expected."""
    p = np.asarray(p, float)
    q = np.full(p.shape, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    if len(ok):
        order = ok[np.argsort(p[ok])]
        ranked = p[order] * len(ok) / np.arange(1, len(ok) + 1)
        q[order] = np.minimum(np.minimum.accumulate(ranked[::-1])[::-1], 1)
    return q


def detrend(y, years) -> np.ndarray:
    return np.asarray(y, float) - np.polyval(np.polyfit(years, y, 1), years)
