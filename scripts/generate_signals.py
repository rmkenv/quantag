"""
Writes data/signals/latest.json for the newsletter and podcast from the
engine's measurements and scorecard. No
language model is involved.
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import ENGINE_DIR, ROOT, SIG_DIR

sys.path.insert(0, str(ENGINE_DIR))
from quantagri_commodity_config import COMMODITY_SEASONS
from quantagri_imagery import METHOD_VERSION

NAMES = {"corn": "Corn", "soy": "Soybeans", "wheat": "Wheat", "sugar": "Sugar", "cotton": "Cotton"}
STALE_DAYS = 20          # older than this and a region is out of season, not "current"


def read(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame()


def value(row, key, digits=None):
    v = None if row is None else row.get(key)
    if v is None or pd.isna(v):
        return None
    if digits is None:
        return v.item() if hasattr(v, "item") else v
    return round(float(v), digits)


def last(df: pd.DataFrame, season, order: str):
    if df.empty:
        return None
    d = df[(df["commodity"] == season.commodity) & (df["region_id"] == season.region_id)]
    return None if d.empty else d.sort_values(order).iloc[-1]


def build(live: pd.DataFrame, scores: pd.DataFrame, months: pd.DataFrame, today: str) -> dict:
    # Files written before method 3 have neither column
    months = months[months["newest"].astype(bool)] if "newest" in months else months.iloc[:0]
    live = live[live["method_version"] == METHOD_VERSION] if "method_version" in live else live.iloc[:0]
    out = []
    for s in COMMODITY_SEASONS:
        now, score, month = last(live, s, "as_of_date"), last(scores, s, "commodity"), last(months, s, "season_year")
        current = now is not None and (pd.Timestamp(today) - pd.Timestamp(now["as_of_date"])).days <= STALE_DAYS
        signal = value(score, "signal") if value(score, "status") == "published" and current else None
        above = value(score, "prob_above")
        newest = month is not None and now is not None and month["season_year"] == now["season_year"]
        out.append({
            "commodity": NAMES[s.commodity], "region": s.label.split(", ", 1)[1], "label": s.label,
            "inSeason": bool(current), "asOf": value(now, "as_of_date"),
            "ndvi": value(now, "current_ndvi", 3) if current else None,
            "ndviError": value(now, "current_ndvi_se", 3) if current else None,
            "velocityPerDay": value(now, "current_ndvi_velocity", 4) if current else None,
            "provisional": bool(value(now, "provisional")) if current else None,
            "cropAreaSeen": value(now, "coverage", 2) if current else None,
            "anomalyZ": value(month, "ndvi_zscore", 2) if newest else None,
            "action": signal, "sentiment": {"LONG": "Bullish", "SHORT": "Bearish", "NEUTRAL": "Neutral"}.get(signal),
            "confidence": round(max(above, 1 - above), 3) if signal and above is not None else None,
            "predictedYield": value(score, "predicted_yield") if signal else None,
            "benchmark": value(score, "benchmark") if signal else None,
            "benchmarkYield": value(score, "benchmark_yield") if signal else None,
            "withheldBecause": None if signal else (value(score, "reason") or ("Out of season" if not current else "Not scored yet")),
        })
    return {
        "generatedAt": datetime.now(timezone.utc).isoformat(), "date": today, "version": "v3",
        "source": "Sentinel-2 L2A, Planetary Computer", "measuredCount": sum(r["inSeason"] for r in out),
        "signalCount": sum(r["action"] in ("LONG", "SHORT") for r in out), "signals": out,
    }


if __name__ == "__main__":
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    snap = build(read(ROOT / "quantagri_live/quantagri_live_results.csv"),
                 read(ROOT / "quantagri_live/quantagri_signal_scorecard.csv"),
                 read(ROOT / "quantagri_analysis/quantagri_monthly_summary.csv"), day)
    text = json.dumps(snap, indent=2, allow_nan=False)
    (SIG_DIR / "latest.json").write_text(text)
    (SIG_DIR / f"{day}.json").write_text(text)
    print(f"{snap['measuredCount']} regions measured, {snap['signalCount']} LONG or SHORT signals")
