#!/usr/bin/env bash
# Refresh the bundled copy of the data that the app uses if GitHub is down.
set -euo pipefail
cd "$(dirname "$0")/.."
cp ../quantagri_live/quantagri_live_results.csv ../quantagri_live/quantagri_signal_scorecard.csv \
   ../quantagri_historical/quantagri_monthly_ALL.csv ../official_yields.csv data/
[ -f ../quantagri_live/quantagri_composites.csv ] && cp ../quantagri_live/quantagri_composites.csv data/ || true
