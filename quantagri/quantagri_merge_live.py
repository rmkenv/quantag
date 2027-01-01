"""
Merge the per-commodity job outputs into quantagri_live/.

Also decides which alerts are NEW. The alerts file only ever grows, so testing
whether it has rows opened a GitHub issue every day, whatever happened.
"""
import argparse
import glob
import os
import shutil

import pandas as pd

RESULTS, ALERTS, COMPOSITES = (
    "quantagri_live_results.csv", "quantagri_live_alerts.csv", "quantagri_composites.csv")


def _gather(name: str, artifacts: str, live_dir: str) -> pd.DataFrame:
    paths = [os.path.join(live_dir, name)] + sorted(glob.glob(f"{artifacts}/live-*/quantagri_live/{name}"))
    frames = [pd.read_csv(p) for p in paths if os.path.exists(p)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def alert_key(df: pd.DataFrame) -> pd.Series:
    """One alert per kind, region and composite, however many days repeat it."""
    kind = df["alert"].str.split(":").str[0]
    comp = df["alert"].str.extract(r"as of (\d{4}-\d{2}-\d{2})")[0].fillna(df["as_of_date"])
    return kind + "|" + df["commodity"] + "|" + df["region_id"] + "|" + comp


def copy_measurements(artifacts: str, root: str) -> None:
    """
    Tile values and panels. Each job also carries copies of other files as
    they were at checkout, so take only its own commodity, and only the season
    in progress: past seasons may have been measured again meanwhile.
    """
    for job in sorted(glob.glob(f"{artifacts}/live-*")):
        commodity = os.path.basename(job).split("-")[1]
        for folder in ("quantagri_tiles", "quantagri_counties", "quantagri_panel"):
            for path in glob.glob(f"{job}/{folder}/{commodity}_*.csv"):
                target = os.path.join(root, folder, os.path.basename(path))
                os.makedirs(os.path.dirname(target), exist_ok=True)
                if folder != "quantagri_panel" and os.path.exists(target):
                    new, held = pd.read_csv(path), pd.read_csv(target)
                    season = new["season_year"].max()
                    pd.concat([held[held["season_year"] != season], new[new["season_year"] == season]]).sort_values(
                        ["season_year", "window"], kind="stable").to_csv(target, index=False)
                elif not os.path.exists(target):
                    shutil.copy(path, target)


def merge(artifacts: str, live_dir: str) -> pd.DataFrame:
    """Write merged files and return the alerts not seen before this run."""
    os.makedirs(live_dir, exist_ok=True)

    res = _gather(RESULTS, artifacts, live_dir)
    if not res.empty:
        res = (res.sort_values("run_timestamp")
                  .drop_duplicates(["commodity", "region_id", "as_of_date"], keep="last")
                  .sort_values(["as_of_date", "commodity", "region_id"]))
        res.to_csv(os.path.join(live_dir, RESULTS), index=False)

    comp = _gather(COMPOSITES, artifacts, live_dir)
    if not comp.empty:
        # Keep the newest run of each season whole. Mixing runs would leave
        # behind composites that a later run no longer produces.
        keys = ["commodity", "region_id", "season_year"]
        newest = comp.groupby(keys)["run_timestamp"].transform("max")
        comp = (comp[comp["run_timestamp"] == newest]
                .drop_duplicates(keys + ["composite_date"], keep="last")
                .sort_values(keys + ["composite_date"]))
        comp.to_csv(os.path.join(live_dir, COMPOSITES), index=False)

    alert_path = os.path.join(live_dir, ALERTS)
    seen = set(alert_key(pd.read_csv(alert_path))) if os.path.exists(alert_path) else set()
    alerts = _gather(ALERTS, artifacts, live_dir)
    if alerts.empty:
        return alerts
    alerts = alerts.sort_values("timestamp", kind="stable")
    alerts = alerts[~alert_key(alerts).duplicated()]
    alerts.to_csv(alert_path, index=False)
    return alerts[~alert_key(alerts).isin(seen)]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--artifacts", default="all_artifacts")
    p.add_argument("--live_dir",  default="quantagri_live")
    p.add_argument("--new_alerts_csv", default="new_alerts.csv")
    a = p.parse_args()

    copy_measurements(a.artifacts, ".")
    new = merge(a.artifacts, a.live_dir)
    new.to_csv(a.new_alerts_csv, index=False)
    print(f"{len(new)} new alerts")
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"alerts_fired={'true' if len(new) else 'false'}\nalert_count={len(new)}\n")
