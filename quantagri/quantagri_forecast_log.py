"""
Write each season's yield forecast down once, before the harvest is known.

forecasts.csv is only ever added to. Git records when each line appeared, so
nobody, including us, can improve a forecast afterwards. Every modelled US
region is logged as soon as its key months are in, whether or not it has
passed the checks for a signal.
"""
import os

import pandas as pd

from quantagri_commodity_config import ACTIVE_SEASONS
from quantagri_county_model import MODEL, SETS, evaluate, load_panels, predict
from quantagri_stats import current_method
from quantagri_yield_model import live_predictor, pick, read

LOG = "forecasts.csv"
COLUMNS = ["logged_on", "commodity", "region_id", "season_year", "predicted_yield", "typical_error", "trend", "usda_then", "method_version"]


def due(panels: dict, composites: pd.DataFrame, held: pd.DataFrame, today: str) -> pd.DataFrame:
    rows, done = [], set(zip(held["commodity"], held["region_id"], held["season_year"]))
    composites = current_method(composites)
    scores = {}
    for s in ACTIVE_SEASONS:
        c = pick(composites, s.commodity, s.region_id)
        if not s.is_county or s.commodity not in panels or c.empty:
            continue
        year, p = int(c["season_year"].max()), panels[s.commodity]
        if (s.commodity, s.region_id, year) in done or year not in p.years or live_predictor(c[c["season_year"] == year], list(s.yield_months), "ndvi") is None:
            continue
        guess = predict(p, SETS[MODEL], year, p.years < year).get(s.region_id)
        if guess is None or pd.notna(p.state[s.region_id][year - p.years[0]]):
            continue                      # not ready, or the final yield is already out
        if s.commodity not in scores:
            scores[s.commodity] = evaluate(p, SETS[MODEL], 0)
        usda = p.usda[s.region_id][year - p.years[0]] if s.region_id in p.usda else None
        rows.append([today, s.commodity, s.region_id, year, round(guess[0], 1), round(scores[s.commodity][s.region_id].get("rmse", float("nan")), 1),
                     round(guess[1], 1), usda, s.method_version])
    return pd.DataFrame(rows, columns=COLUMNS)


if __name__ == "__main__":
    held = pd.read_csv(LOG) if os.path.exists(LOG) else pd.DataFrame(columns=COLUMNS)
    new = due(load_panels(), read("quantagri_live/quantagri_composites.csv"), held, f"{pd.Timestamp.now():%Y-%m-%d}")
    (pd.concat([held, new], ignore_index=True) if len(held) else new).to_csv(LOG, index=False)
    print(new.to_string(index=False) if len(new) else "No new forecast is ready.")
