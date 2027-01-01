"""
Stage 2 of PREREGISTRATION.md: does it pay? Runs only for tests that passed
stage 1, and opens the holdout only if the development years pass here.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import stage1 as s1

COST, THRESHOLD = 0.002, 0.5


def sign_flip(r: np.ndarray, draws: int = 9999, seed: int = 0) -> float:
    flips = np.random.default_rng(seed).choice([-1, 1], (draws, len(r)))
    return float((1 + ((flips * r).mean(1) >= r.mean()).sum()) / (draws + 1))


def signals(t: pd.DataFrame, acres: pd.DataFrame, first: int) -> pd.DataFrame:
    """One line per day: NDVI model minus baseline over the states, in units of its own earlier spread."""
    weight = acres[acres["year"] < first].groupby("region_id")["harvested"].mean()
    t = t.dropna(subset=["base", "full"]).assign(w=lambda x: x["region_id"].map(weight))
    g = t.assign(v=(t["full"] - t["base"]) * t["w"]).groupby(["day", "year"])[["v", "w"]].sum().reset_index().sort_values("day")
    g["gap"] = g["v"] / g["w"]
    sd = {y: g.loc[g["year"] < y, "gap"].std() for y in g["year"].unique()}
    g["size"] = g["gap"] / g["year"].map(sd)
    return g.dropna(subset=["size"])


def trades(sig: pd.DataFrame, prices: pd.DataFrame, kind: str) -> pd.DataFrame:
    """More favourable than the baseline: short Kansas City, long Chicago."""
    p = prices.assign(date=pd.to_datetime(prices["date"])).set_index("date").sort_index()
    rows = []
    for s in sig.itertuples():
        if abs(s.size) < THRESHOLD:
            continue
        if kind == "A":
            enter, leave = s.day + pd.Timedelta(days=1), s.day + pd.Timedelta(days=2)
            if enter not in p.index or leave not in p.index or any(d.month == 5 and 13 <= d.day <= 17 for d in (enter, leave)):
                continue
        else:
            at = lambda d: next((i for i in p.index[p.index >= d][:1] if (i - d).days <= 6), None)
            enter, leave = at(pd.Timestamp(s.year, 5, 6)), at(pd.Timestamp(s.year, 5, 13))
            if enter is None or leave is None:
                continue
        kc, chi = p.loc[leave, "KC"] / p.loc[enter, "KC"] - 1, p.loc[leave, "CHI"] / p.loc[enter, "CHI"] - 1
        side = -1 if s.size > 0 else 1
        rows.append({"enter": enter.date(), "leave": leave.date(), "year": s.year, "size": round(s.size, 2),
                     "kansas_city": "SHORT" if side < 0 else "LONG", "net": side * (kc - chi) / 2 - COST})
    return pd.DataFrame(rows, columns=["enter", "leave", "year", "size", "kansas_city", "net"])


def score(t: pd.DataFrame) -> dict:
    if len(t) < 2:
        return {"trades": len(t), "passed": False}
    r = t["net"].to_numpy()
    p = sign_flip(r)
    return {"trades": len(r), "won": round(float((r > 0).mean()), 3), "mean_net": round(float(r.mean()), 5), "p": round(p, 4),
            "passed": bool(r.mean() > 0 and p < 0.05)}


if __name__ == "__main__":
    opened = json.loads((s1.RESULTS / "stage1.json").read_text())["stage2_opens_for"]
    out = {"opened_for": opened, "development": {}, "holdout": {}}
    if not opened:
        print("Stage 1 found no added information, so stage 2 is not run.")
    for k in opened:
        prices, acres = pd.read_csv(s1.DATA / "futures.csv"), pd.read_csv(s1.DATA / "acres.csv")
        spec = s1.TESTS[k]
        dev = trades(signals(pd.read_csv(s1.RESULTS / f"stage1_{k}.csv", parse_dates=["day"]), acres, spec["first"]), prices, k)
        dev.to_csv(s1.RESULTS / f"stage2_{k}.csv", index=False)
        out["development"][k] = score(dev)
        if out["development"][k]["passed"]:
            t, z = s1.tables(s1.LAST_HOLDOUT)
            _, rows = s1.run_test(t[k], z[k], spec, s1.LAST_HOLDOUT, draws=0)
            held = trades(signals(rows, acres, spec["first"]), prices, k)
            held = held[held["year"] > s1.LAST_DEV]
            held.to_csv(s1.RESULTS / f"holdout_{k}.csv", index=False)
            out["holdout"][k] = score(held)
    (s1.RESULTS / "stage2.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
