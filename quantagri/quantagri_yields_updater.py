"""
QUANTAGRI YIELD UPDATER
-----------------------
Updates official_yields.csv with state-level yields from USDA NASS Quick Stats
and records where each figure came from. Needs NASS_API_KEY (free).

Regions without a state-level source are entered by hand. Fill in `source`
too: rows without one are ignored by calibration, correlation and training.

Usage:
    python quantagri_yields_updater.py --yields_csv official_yields.csv [--dry_run]
"""

import os
import json
import os
import argparse
import requests
import pandas as pd
from datetime import datetime

# ---------------------------------------------------------------------------
# NASS QUICK STATS: state-level US yields
# PSD only publishes national averages, which must never be written to a state.
# Free key: https://quickstats.nass.usda.gov/api
# ---------------------------------------------------------------------------

NASS_URL = "https://quickstats.nass.usda.gov/api/api_GET/"


def parse_nass(records: list) -> dict:
    """{year: yield}. The final 'YEAR' figure wins, else the newest forecast."""
    best = {}
    for r in records:
        try:
            value = float(str(r['Value']).replace(',', ''))
        except ValueError:                     # "(D)" and "(NA)" are withheld
            continue
        year  = int(r['year'])
        final = r.get('reference_period_desc') == 'YEAR'
        rank  = (final, r.get('load_time', ''))
        if year not in best or rank > best[year][0]:
            best[year] = (rank, value)
    return {y: v for y, (_, v) in best.items()}


def fetch_nass_state(short_desc: str, state: str) -> dict:
    key = os.environ.get('NASS_API_KEY')
    if not key:
        print("  [NASS] NASS_API_KEY not set, leaving state yields unchanged")
        return {}
    try:
        resp = requests.get(NASS_URL, timeout=30, params={
            'key': key, 'source_desc': 'SURVEY', 'agg_level_desc': 'STATE',
            'state_alpha': state, 'short_desc': short_desc,
            'year__GE': MIN_YEAR, 'format': 'JSON',
        })
        resp.raise_for_status()
        return parse_nass(resp.json().get('data', []))
    except Exception as e:
        # Type only: the message of a requests error contains the URL and key
        print(f"  [NASS ERROR] {state}: {type(e).__name__}")
        return {}


# ---------------------------------------------------------------------------
# MAIN UPDATE LOGIC
# ---------------------------------------------------------------------------

FETCH_MAP = {
    ('corn',   'iowa_us'):           lambda: fetch_nass_state('CORN, GRAIN - YIELD, MEASURED IN BU / ACRE', 'IA'),
    ('corn',   'illinois_us'):       lambda: fetch_nass_state('CORN, GRAIN - YIELD, MEASURED IN BU / ACRE', 'IL'),
    ('soy',    'mato_grosso_br'):    None,   # Enter CONAB's Mato Grosso figure by hand, with its source
    ('soy',    'illinois_us'):       lambda: fetch_nass_state('SOYBEANS - YIELD, MEASURED IN BU / ACRE', 'IL'),
    ('wheat',  'kansas_us'):         lambda: fetch_nass_state('WHEAT, WINTER - YIELD, MEASURED IN BU / ACRE', 'KS'),
    ('wheat',  'rostov_ru'):         None,   # PSD only has all Russia
    ('cotton', 'south_texas_us'):    None,   # Sub-state: needs NASS district figures
    ('cotton', 'north_texas_us'):    None,
    ('cotton', 'xinjiang_tarim_cn'): None,   # No free API — update manually
    ('cotton', 'xinjiang_north_cn'): None,
    ('sugar',  'sao_paulo_br'):      None,   # CONAB sugar — update manually
    ('sugar',  'uttar_pradesh_in'):  None,   # Indian sugar — update manually
}

MIN_YEAR = 2016
FORECAST_YEARS = 2   # Add forecast rows this many years into the future


def update_yields(yields_csv: str, dry_run: bool = False) -> None:
    print(f"\n{'='*60}")
    print(f"  QuantAgri Yield Updater — {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}")
    print(f"  {'DRY RUN — no changes written' if dry_run else 'LIVE RUN'}")
    print(f"{'='*60}\n")

    df = pd.read_csv(yields_csv)
    if 'source' not in df:
        df['source'] = ''
    df['source'] = df['source'].fillna('').astype(object)
    current_year = datetime.utcnow().year
    updates = 0
    skipped = 0

    for (commodity, region_id), fetch_fn in FETCH_MAP.items():
        print(f"\n--- {commodity} / {region_id} ---")

        if fetch_fn is None:
            print(f"  [SKIP] No API available — update manually from CONAB/USDA/IGC")
            skipped += 1
            continue

        fetched = fetch_fn()
        if not fetched:
            print(f"  [EMPTY] No data returned from API")
            continue

        for year in range(MIN_YEAR, current_year + FORECAST_YEARS + 1):
            api_val = fetched.get(year)

            # Find existing row
            mask = (
                (df['commodity']  == commodity) &
                (df['region_id']  == region_id) &
                (df['year']       == year)
            )
            existing = df[mask]

            if api_val is None:
                continue

            if existing.empty:
                # Insert new row
                new_row = pd.DataFrame([{
                    'commodity':      commodity,
                    'region_id':      region_id,
                    'year':           year,
                    'official_yield': api_val,
                    'source':         'USDA NASS Quick Stats'
                }])
                df = pd.concat([df, new_row], ignore_index=True)
                print(f"  {year}: ADDED {api_val}")
                updates += 1
            else:
                df.loc[mask, 'source'] = 'USDA NASS Quick Stats'
                old_val = float(existing['official_yield'].iloc[0])
                if old_val == 0.0 or abs(old_val - api_val) > 0.1:
                    df.loc[mask, 'official_yield'] = api_val
                    print(f"  {year}: UPDATED {old_val} → {api_val}")
                    updates += 1
                else:
                    print(f"  {year}: unchanged ({old_val})")

    # Sort and save
    df = df.sort_values(['commodity', 'region_id', 'year']).reset_index(drop=True)

    print(f"\n{'='*60}")
    print(f"  {updates} updates, {skipped} skipped (manual)")
    if not dry_run:
        df.to_csv(yields_csv, index=False)
        print(f"  Saved → {yields_csv}")
    else:
        print(f"  DRY RUN — nothing written")
    print(f"{'='*60}\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description='QuantAgri Yield Updater')
    p.add_argument('--yields_csv', default='official_yields.csv',
                   help='Path to official_yields.csv')
    p.add_argument('--dry_run', action='store_true',
                   help='Print changes without writing to file')
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    update_yields(args.yields_csv, dry_run=args.dry_run)
