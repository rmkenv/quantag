"""
QUANTAGRI MONTHLY ANALYSIS
--------------------------
Compares each region's newest complete month with the same month in past
seasons, and tests whether monthly NDVI is related to yield.

Writes to quantagri_analysis/:
  quantagri_monthly_summary.csv   every month of the current seasons
  quantagri_anomaly_report.csv    newest months that remain unusual after
                                  correcting for the number of regions tested
  quantagri_correlations.csv      detrended NDVI against detrended yield
  quantagri_stats_report.txt      the same, readable
"""
import argparse
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy import stats

from quantagri_stats import anomaly, current_method, detrend, month_of, q_values
from quantagri_yield_model import read, sourced

MAX_Q = 0.10
MIN_CORRELATION_YEARS = 6
KEYS = ["commodity", "region_id"]


def current_months(composites: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Monthly means of the newest season per region, from settled windows."""
    c = current_method(composites)
    if c.empty:
        return pd.DataFrame()
    c = c[c["season_year"] == c.groupby(KEYS)["season_year"].transform("max")]
    c = c[~c["provisional"].astype(bool)].copy()
    if c.empty:
        return pd.DataFrame()
    mid = pd.DatetimeIndex(month_of(c["composite_date"]))
    c["year"], c["month"] = mid.year, mid.month
    out = c.groupby(KEYS + ["season_year", "year", "month"]).agg(
        ndvi_mean=("ndvi", "mean"), ndvi_se=("ndvi_se", "mean"), velocity_mean=("ndvi_velocity", "mean"),
        coverage=("coverage", "mean"), n_composites=("ndvi", "size")).reset_index()

    def compare(r):
        past = history[(history.commodity == r.commodity) & (history.region_id == r.region_id) &
                       (history.month == r.month) & (history.season_year != r.season_year)]
        z, p = anomaly(r.ndvi_mean, past["ndvi_mean"])
        vz, _ = anomaly(r.velocity_mean, past["velocity_mean"])
        return pd.Series({"hist_mean": past["ndvi_mean"].mean(), "hist_seasons": past["ndvi_mean"].notna().sum(),
                          "ndvi_zscore": z, "p_value": p, "velocity_zscore": vz})

    out = pd.concat([out, out.apply(compare, axis=1)], axis=1).sort_values(KEYS + ["year", "month"])
    # Only the newest month is a live question, so only those are tested together
    out["newest"] = ~out.duplicated(KEYS, keep="last")
    out["q_value"] = np.nan
    out.loc[out["newest"], "q_value"] = q_values(out.loc[out["newest"], "p_value"])
    return out.round(4)


def correlations(history: pd.DataFrame, yields: pd.DataFrame) -> pd.DataFrame:
    """
    Both series are detrended first. Yields rise every year and so can NDVI,
    which makes raw values correlate even when neither informs the other.
    """
    rows = []
    for (commodity, region, month), g in history.groupby(KEYS + ["month"]) if len(history) else []:
        y = yields[(yields.commodity == commodity) & (yields.region_id == region)].set_index("year")["official_yield"]
        g = g.dropna(subset=["ndvi_mean"]).set_index("season_year")
        both = g.index.intersection(y.index)
        n = len(both)
        if n < MIN_CORRELATION_YEARS:
            continue
        r = np.corrcoef(detrend(g.loc[both, "ndvi_mean"], both), detrend(y.loc[both], both))[0, 1]
        t = r * np.sqrt((n - 3) / max(1 - r ** 2, 1e-12))      # one degree lost to the trend
        rows.append({"commodity": commodity, "region_id": region, "month": month, "r": r, "r2": r ** 2,
                     "n_years": n, "p_value": 2 * stats.t.sf(abs(t), n - 3)})
    out = pd.DataFrame(rows, columns=KEYS + ["month", "r", "r2", "n_years", "p_value"])
    out["q_value"] = q_values(out["p_value"])
    return out.round(3)


def report(months: pd.DataFrame, flagged: pd.DataFrame, corr: pd.DataFrame) -> str:
    lines = [f"QuantAgri monthly report, {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC", "", "Newest complete month"]
    if months.empty:
        lines.append("  No season has been measured with the current method yet.")
    for r in months[months["newest"]].itertuples() if len(months) else []:
        against = f"z {r.ndvi_zscore:+.1f}, q {r.q_value:.2f}" if pd.notna(r.ndvi_zscore) else "too few past seasons"
        lines.append(f"  {r.commodity}/{r.region_id} {r.year}-{r.month:02d}: NDVI {r.ndvi_mean:.3f}, {against} ({int(r.hist_seasons)} seasons)")
    lines += ["", f"Unusual after correction (q <= {MAX_Q}): {len(flagged)}"]
    lines += [f"  {r.commodity}/{r.region_id}: {'above' if r.ndvi_zscore > 0 else 'below'} normal" for r in flagged.itertuples()]
    lines += ["", "Detrended NDVI against detrended yield, by month"]
    if corr.empty:
        lines.append(f"  Needs {MIN_CORRELATION_YEARS} seasons with sourced yields.")
    lines += [f"  {r.commodity}/{r.region_id} month {r.month}: r {r.r:+.2f}, n {r.n_years}, q {r.q_value:.2f}" for r in corr.itertuples()]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--composites_csv", default="quantagri_live/quantagri_composites.csv")
    p.add_argument("--historical_csv", default="quantagri_historical/quantagri_monthly_ALL.csv")
    p.add_argument("--yields_csv", default="official_yields.csv")
    p.add_argument("--output_dir", default="quantagri_analysis")
    a = p.parse_args()
    os.makedirs(a.output_dir, exist_ok=True)
    past = current_method(read(a.historical_csv))
    months = current_months(read(a.composites_csv), past)
    flagged = months[months["q_value"] <= MAX_Q] if len(months) else months
    corr = correlations(past, sourced(read(a.yields_csv)))
    months.to_csv(f"{a.output_dir}/quantagri_monthly_summary.csv", index=False)
    flagged.to_csv(f"{a.output_dir}/quantagri_anomaly_report.csv", index=False)
    corr.to_csv(f"{a.output_dir}/quantagri_correlations.csv", index=False)
    text = report(months, flagged, corr)
    with open(f"{a.output_dir}/quantagri_stats_report.txt", "w") as f:
        f.write(text)
    print(text)
