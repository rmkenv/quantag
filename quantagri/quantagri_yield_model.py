"""
QUANTAGRI YIELD MODEL AND SIGNAL
--------------------------------
Question: does crop NDVI in a pre-chosen window say anything about yield
that the trend, or USDA, does not already say?

Ten seasons of Sentinel-2 support one predictor, not a dozen. So:
  - one predictor, mean NDVI in key months fixed in advance from crop biology,
    never picked by looking for the best correlation
  - yield is measured from its own trend, fitted without the season being tested
  - every score leaves the tested season out
  - a permutation test asks how often shuffled NDVI does as well
  - regions are corrected for multiple testing

US corn, soybeans and wheat have county yields, so they use the larger model in
quantagri_county_model.py. Everything after the score is the same for both.

Price direction: a yield ABOVE the benchmark means more supply, which is
bearish, so the signal is SHORT. Below it is LONG.
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

from quantagri_commodity_config import ACTIVE_SEASONS
from quantagri_county_model import MODEL, SETS, evaluate, load_panels, predict, report
from quantagri_stats import current_method, month_of, q_values

MIN_SEASONS  = 8
MIN_SKILL    = 0.10      # share of squared error removed, against the benchmark
MAX_Q        = 0.10
PERMUTATIONS = 999
LONG_SHORT   = 0.65      # probability needed either way


# ---------------------------------------------------------------------------
# PREDICTORS
# ---------------------------------------------------------------------------

def season_predictor(monthly: pd.DataFrame, months: list, column: str) -> pd.Series:
    """Season means over the key months, only where every key month was observed."""
    m = monthly[monthly["month"].isin(months)].dropna(subset=[column])
    wide = m.pivot_table(index="season_year", columns="month", values=column)
    return wide.reindex(columns=months).dropna().mean(axis=1)


def live_predictor(composites: pd.DataFrame, months: list, column: str) -> float | None:
    """The same quantity for a season in progress, or None until it is complete."""
    c = composites.assign(month=month_of(composites["composite_date"]).dt.month.to_numpy())
    c = c[c["month"].isin(months)]
    if set(c["month"]) != set(months) or c["provisional"].astype(bool).any():
        return None
    # A later window must exist, or the last key month may still be filling up
    newest = pd.to_datetime(composites["composite_date"]).max()
    if newest <= pd.to_datetime(c["composite_date"]).max():
        return None
    return float(c.groupby("month")[column].mean().mean())


# ---------------------------------------------------------------------------
# MODEL
# ---------------------------------------------------------------------------

def fit_predict(x, years, yields: pd.Series, year: int, x_new: float) -> dict:
    """Yield = trend + slope * (NDVI - mean), fitted without `year`."""
    yld = yields.drop(index=year, errors="ignore")
    trend = np.polyfit(yld.index, yld, 1)
    keep = [i for i, y in enumerate(years) if y != year and y in yld.index]
    xs, ys = np.asarray(x, float)[keep], np.asarray(years)[keep]
    resid = yld.loc[ys].to_numpy() - np.polyval(trend, ys)
    xbar, sxx = xs.mean(), ((xs - xs.mean()) ** 2).sum()
    slope = ((xs - xbar) * resid).sum() / sxx if sxx > 0 else 0.0
    base = resid.mean()
    err = resid - base - slope * (xs - xbar)
    df = len(xs) - 2
    at_trend = float(np.polyval(trend, year))
    return {"trend": at_trend, "pred": at_trend + base + slope * (x_new - xbar), "slope": float(slope), "df": df,
            "se": float(np.sqrt((err ** 2).sum() / max(df, 1) * (1 + 1 / len(xs) + (x_new - xbar) ** 2 / max(sxx, 1e-12))))}


def skill(x: pd.Series, yields: pd.Series, usda: pd.Series = None, seed: int = 0) -> dict:
    """Leave-one-season-out error against trend, and against USDA where known."""
    years = [y for y in x.index if y in yields.index]
    out = {"n_seasons": len(years)}
    if len(years) < MIN_SEASONS:
        return out
    xs, actual = x.loc[years].to_numpy(), yields.loc[years].to_numpy()
    run = lambda v: np.array([fit_predict(v, years, yields, y, v[i])["pred"] for i, y in enumerate(years)])
    trend = np.array([fit_predict(xs, years, yields, y, xs[i])["trend"] for i, y in enumerate(years)])
    sse = lambda guess: float(((actual - guess) ** 2).sum())
    pred = run(xs)
    rng = np.random.default_rng(seed)
    shuffled = np.array([sse(run(rng.permutation(xs))) for _ in range(PERMUTATIONS)])
    out.update(skill=1 - sse(pred) / sse(trend), rmse=float(np.sqrt(sse(pred) / len(years))),
               p_value=float((1 + (shuffled <= sse(pred)).sum()) / (PERMUTATIONS + 1)))
    if usda is not None:
        both = [i for i, y in enumerate(years) if y in usda.index]
        if len(both) >= MIN_SEASONS:
            g = usda.loc[[years[i] for i in both]].to_numpy()
            out["skill_vs_usda"] = float(1 - ((actual[both] - pred[both]) ** 2).sum() / ((actual[both] - g) ** 2).sum())
    return out


def decide(prob_above: float) -> str:
    return "SHORT" if prob_above >= LONG_SHORT else "LONG" if prob_above <= 1 - LONG_SHORT else "NEUTRAL"


# ---------------------------------------------------------------------------
# DATA
# ---------------------------------------------------------------------------

def read(path: str) -> pd.DataFrame:
    return pd.read_csv(path) if path and os.path.exists(path) else pd.DataFrame()


def sourced(yields: pd.DataFrame) -> pd.DataFrame:
    if yields.empty or "source" not in yields:
        return yields.iloc[0:0]
    return yields[(yields["official_yield"] > 0) & (yields["source"].fillna("").str.strip() != "")]


def pick(df: pd.DataFrame, commodity: str, region: str) -> pd.DataFrame:
    return df[(df["commodity"] == commodity) & (df["region_id"] == region)] if len(df) else df


def put(table: pd.DataFrame, i, **values) -> None:
    """Set cells of mixed type, adding columns as needed."""
    for k, v in values.items():
        table[k] = table[k].astype(object) if k in table else pd.Series(None, index=table.index, dtype=object)
        table.at[i, k] = v


def scorecard(history, composites, yields, forecasts, live, panels: dict = None) -> pd.DataFrame:
    """`panels` are the county panels by crop. None scores every region with the state model."""
    history, composites, yields = current_method(history), current_method(composites), sourced(yields)
    rows = []
    county = {c: evaluate(p, SETS[MODEL]) for c, p in (panels or {}).items()}
    for season in ACTIVE_SEASONS:
        if not season.yield_months:
            continue
        commodity, region = season.commodity, season.region_id
        months, greenup = list(season.yield_months), list(season.greenup_months)
        h, c = pick(history, commodity, region), pick(composites, commodity, region)
        y = pick(yields, commodity, region)
        y = y.groupby("year")["official_yield"].last() if len(y) else pd.Series(dtype=float)
        f = pick(forecasts, commodity, region)
        # The last USDA figure already public when the key months are complete
        f = f[f["month"] == months[-1]].groupby("year")["forecast"].last() if len(f) else pd.Series(dtype=float)
        seen = pick(live, commodity, region)
        row = {"commodity": commodity, "region_id": region,
               "as_of_date": seen["as_of_date"].max() if len(seen) else None, "status": "withheld", "reason": "",
               "signal": None, "n_seasons": 0}
        rows.append(row)

        if h.empty:
            row["reason"] = "No past seasons measured with the current method"
            continue
        if y.empty:
            row["reason"] = "No yields with a named source"
            continue
        if panels is not None and season.is_county:
            row["model"] = "counties, NDVI and weather"
            scores = county.get(commodity, {}).get(region, {})
            row.update(scores)
            if "skill" not in scores:
                row["reason"] = f"Only {row['n_seasons']} seasons with yield, NDVI and weather by county, {MIN_SEASONS} needed"
                continue
            row["_ready"] = (None, y, f, c, months)
            continue
        row["model"] = "region, NDVI"
        x = season_predictor(h, months, "ndvi_mean")
        row.update(skill(x, y, f))
        velocity = skill(season_predictor(h, greenup, "velocity_mean"), y)
        row["velocity_skill"], row["velocity_p"] = velocity.get("skill"), velocity.get("p_value")
        if "skill" not in row:
            row["reason"] = f"Only {row['n_seasons']} complete seasons, {MIN_SEASONS} needed"
            continue
        row["_ready"] = (x, y, f, c, months)

    table = pd.DataFrame(rows)
    table["q_value"] = q_values(table["p_value"]) if "p_value" in table else np.nan
    for i, row in table.iterrows():
        ready = row.get("_ready")
        if not isinstance(ready, tuple):
            continue
        x, y, f, c, months = ready
        if row["skill"] < MIN_SKILL or row["q_value"] > MAX_Q:
            put(table, i, reason=f"No proven skill: the model removes {max(row['skill'], 0):.0%} of the error left by the trend "
                        f"(q = {row['q_value']:.2f})")
            continue
        rival = row.get("skill_vs_next_usda", np.nan)
        rival = row.get("skill_vs_usda", np.nan) if pd.isna(rival) else rival
        if rival <= 0:
            put(table, i, reason="Beats the trend but not USDA's own forecast, which the market already has")
            continue
        season = c["season_year"].max() if len(c) else None
        now = live_predictor(c[c["season_year"] == season], months, "ndvi") if season is not None else None
        if now is None:
            put(table, i, reason="The months that set yield are not complete yet")
            continue
        if x is None:
            p = panels[row["commodity"]]
            guess = predict(p, SETS[MODEL], int(season), p.years < season).get(row["region_id"]) if season in p.years else None
            if guess is None:
                put(table, i, reason="Weather or county NDVI for the key months is not in yet")
                continue
            fit = {"pred": guess[0], "trend": guess[1], "se": 0.0, "df": max(int(row["n_seasons"]) - 5, 3)}
        else:
            fit = fit_predict(x.to_numpy(), list(x.index), y, int(season), now)
        # Judge against USDA only if the model has beaten USDA before
        usda_ok = season in f.index and row.get("skill_vs_usda", np.nan) > 0
        bench = float(f.loc[season]) if usda_ok else fit["trend"]
        spread = max(fit["se"], row["rmse"])
        above = float(stats.t.sf((bench - fit["pred"]) / spread, fit["df"]))
        put(table, i, status="published", signal=decide(above), prob_above=round(above, 3), predicted_yield=round(fit["pred"], 1),
             prediction_se=round(spread, 1), benchmark="USDA forecast" if usda_ok else "trend", benchmark_yield=round(bench, 1))
    return table.drop(columns="_ready", errors="ignore").round(
        {"skill": 3, "rmse": 2, "p_value": 3, "q_value": 3, "skill_vs_usda": 3, "skill_vs_next_usda": 3, "velocity_skill": 3, "velocity_p": 3})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--historical_csv", default="quantagri_historical/quantagri_monthly_ALL.csv")
    p.add_argument("--composites_csv", default="quantagri_live/quantagri_composites.csv")
    p.add_argument("--live_csv",       default="quantagri_live/quantagri_live_results.csv")
    p.add_argument("--yields_csv",     default="official_yields.csv")
    p.add_argument("--forecasts_csv",  default="usda_forecasts.csv")
    p.add_argument("--report_csv", help="Also compare NDVI, weather and both, and write the table here")
    p.add_argument("--output_csv",     default="quantagri_live/quantagri_signal_scorecard.csv")
    a = p.parse_args()

    before, panels = read(a.output_csv), load_panels()
    out = scorecard(read(a.historical_csv), read(a.composites_csv), read(a.yields_csv), read(a.forecasts_csv), read(a.live_csv), panels)
    out.to_csv(a.output_csv, index=False)
    print(out[["commodity", "region_id", "status", "signal", "reason"]].to_string(index=False))

    if a.report_csv and panels:
        compared = report(panels).round(3)
        compared.to_csv(a.report_csv, index=False)
        print(compared.to_string(index=False))

    # Tell the workflow only about signals that changed since the last run
    act = out[out["signal"].isin(["LONG", "SHORT"])]
    old = {(r.commodity, r.region_id): r.signal for r in before.itertuples()} if "signal" in before else {}
    new = act[[old.get((r.commodity, r.region_id)) != r.signal for r in act.itertuples()]]
    new.to_csv("new_signals.csv", index=False)
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as fh:
            fh.write(f"new_signals={'true' if len(new) else 'false'}\nsignal_count={len(new)}\n")
