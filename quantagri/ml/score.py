"""
Signal scorer: one conviction score per commodity and region, or an explicit
"withheld" row saying why there is none.

A score is published only when all of these hold:
  - a trained classifier exists for the region
  - it beats always guessing the commoner outcome, leaving one season out
  - at least 60% of the season has passed, so features resemble full seasons

Score, -4 to +4. Every part is signed in the direction of the signal:
  direction (LONG or SHORT)    2
  high confidence              1
  monthly z-score agrees       1, or -1 if it contradicts

An anomaly is reported but not scored: unusual does not mean bullish or bearish.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MIN_SEASON_PCT = 60
MIN_SKILL      = 0.10      # accuracy above the base rate, leaving one season out
LABELS = {4: "STRONG", 3: "STRONG", 2: "MILD", 1: "LEAN"}


def combine(signal: str, confidence: str, zscore) -> tuple[int, dict]:
    """Return (score, components). Symmetric: LONG and SHORT mirror each other."""
    sign = {"LONG": 1, "SHORT": -1}.get(signal, 0)
    parts = {"ml_signal": 2 * sign, "ml_confidence": sign if confidence == "high" else 0, "zscore": 0}
    if sign and zscore is not None and pd.notna(zscore) and abs(zscore) > 1.0:
        # Agreement pushes away from zero, contradiction pulls towards it
        parts["zscore"] = 1 if zscore > 0 else -1
    return sum(parts.values()), parts


def label(score: int) -> str:
    if score == 0:
        return "NEUTRAL"
    return f"{LABELS[abs(score)]} {'LONG' if score > 0 else 'SHORT'}"


def gate(meta: dict | None, season_pct: float) -> str | None:
    """Reason to withhold the signal, or None when it may be published."""
    clf = (meta or {}).get("metrics", {}).get("classifier", {})
    if "loo_accuracy" not in clf:
        return "No trained model"
    if clf["loo_accuracy"] < clf["base_rate"] + MIN_SKILL:
        return (f"Model has no skill: {clf['loo_accuracy']:.0%} correct on {clf['n_seasons']} "
                f"held-out seasons, guessing gets {clf['base_rate']:.0%}")
    if season_pct < MIN_SEASON_PCT:
        return f"Too early: {season_pct:.0f}% of the season has passed"
    return None


def _load(path: Path, reader):
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return reader(f)


def _latest_zscore(analysis: pd.DataFrame | None, commodity: str, region: str):
    if analysis is None or "ndvi_zscore" not in analysis:
        return None
    sub = analysis[(analysis.commodity == commodity) & (analysis.region_id == region)]
    return None if sub.empty else sub.sort_values(["year", "month"])["ndvi_zscore"].iloc[-1]


def compute_signal_score(live_csv, analysis_csv, model_dir, historical_csv) -> pd.DataFrame:
    live     = pd.read_csv(live_csv)
    analysis = pd.read_csv(analysis_csv) if Path(analysis_csv).exists() else None
    models   = Path(model_dir)
    rows     = []

    for (commodity, region), grp in live.groupby(["commodity", "region_id"]):
        latest = grp.sort_values("as_of_date").iloc[-1]
        stem   = f"{commodity}_{region}"
        z      = _latest_zscore(analysis, commodity, region)
        reason = gate(_load(models / f"{stem}_meta.json", json.load), latest["season_pct_elapsed"])
        row = {
            "commodity": commodity, "region_id": region, "as_of_date": latest["as_of_date"],
            "status": "withheld" if reason else "published", "reason": reason or "",
            "conviction_score": None, "conviction": "WITHHELD" if reason else None,
            "ml_signal": None, "ml_beat_prob": None, "ml_confidence": None,
            "anomaly_score": None, "ndvi_zscore": z,
            "yield_surprise": latest.get("yield_surprise"),
        }
        if not reason:
            from features import add_lagged_features, build_season_features
            from phenology import PhenologyExtractor
            from train import load_sat_data

            sat    = load_sat_data(live_csv, historical_csv)
            feats  = add_lagged_features(build_season_features(sat, commodity, region))
            pheno  = PhenologyExtractor().batch_extract(
                sat[(sat.commodity == commodity) & (sat.region_id == region)])
            feats  = feats.merge(pheno.drop(columns=["commodity", "region_id"]), on="season_year", how="left")
            season = pd.to_datetime(latest["season_start"]).year
            now    = feats[feats.season_year == season]
            if now.empty:
                row.update(status="withheld", conviction="WITHHELD",
                           reason="This season has no usable features yet")
            else:
                clf = _load(models / f"{stem}_classifier.pkl", pickle.load)
                det = _load(models / f"{stem}_anomaly.pkl", pickle.load)
                out = clf.predict_signal(now.iloc[-1])
                score, parts = combine(out["signal"], out["confidence"], z)
                row.update(conviction_score=score, conviction=label(score), ml_signal=out["signal"],
                           ml_beat_prob=out["beat_probability"], ml_confidence=out["confidence"],
                           anomaly_score=round(det.score(now.iloc[-1]), 3) if det else None,
                           **{f"component_{k}": v for k, v in parts.items()})
        rows.append(row)

    return pd.DataFrame(rows).sort_values(["status", "commodity", "region_id"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--live_csv",       default="quantagri_live/quantagri_live_results.csv")
    p.add_argument("--analysis_csv",   default="quantagri_analysis/quantagri_monthly_summary.csv")
    p.add_argument("--historical_csv", default="quantagri_historical/quantagri_monthly_ALL.csv")
    p.add_argument("--model_dir",      default="ml_models")
    p.add_argument("--output_csv",     default="quantagri_live/quantagri_signal_scorecard.csv")
    a = p.parse_args()

    df = compute_signal_score(a.live_csv, a.analysis_csv, a.model_dir, a.historical_csv)
    df.to_csv(a.output_csv, index=False)
    print(df[["commodity", "region_id", "conviction", "reason"]].to_string(index=False))
