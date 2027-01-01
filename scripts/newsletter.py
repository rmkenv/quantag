"""
QuantAgri — Weekly Intelligence Newsletter
Reads live prices (yfinance) + NDVI signals, generates newsletter via Ollama Cloud.
Output: data/newsletter/latest.md + data/newsletter/{YYYY-MM-DD}.md
"""

import json, sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from config import SIG_DIR, NEWS_DIR, COMMODITIES, ETFS
from ollama_client import chat
from fetch_prices import PRICE_DIR, format_price_summary


def load_latest_signals() -> dict:
    path = SIG_DIR / "latest.json"
    if not path.exists():
        raise FileNotFoundError("data/signals/latest.json not found — run generate_signals.py first")
    return json.loads(path.read_text())


def load_latest_prices() -> dict:
    path = PRICE_DIR / "latest.json"
    if not path.exists():
        print("  [WARN] No price data — run fetch_prices.py first")
        return {"etfs": {}, "futures": {}, "commodityPrices": {}, "date": "unknown"}
    return json.loads(path.read_text())


def summarise_signals(snapshot: dict) -> str:
    """Only what was measured. Regions out of season are named, never described."""
    lines = []
    for s in snapshot["signals"]:
        if not s["inSeason"]:
            continue
        z = f"{s['anomalyZ']:+.1f} standard deviations from the same month in past seasons" if s["anomalyZ"] is not None \
            else "not enough past seasons to say whether this is unusual"
        call = f"SIGNAL {s['action']}: predicted yield {s['predictedYield']} against {s['benchmarkYield']} ({s['benchmark']})" \
            if s["action"] else f"NO SIGNAL: {s['withheldBecause']}"
        error = f" +/- {s['ndviError']}" if s["ndviError"] is not None else ""
        lines.append(f"- {s['label']}: NDVI {s['ndvi']}{error}{' (provisional)' if s['provisional'] else ''}, "
                     f"change per day {s['velocityPerDay']}, {z}. {call}")
    resting = [s["label"] for s in snapshot["signals"] if not s["inSeason"]]
    return "\n".join(lines) + f"\n\nNOT MEASURED, out of season, do not describe their crops: {'; '.join(resting)}"


def build_etf_table(prices: dict) -> str:
    etfs = prices.get("etfs", {})
    if not etfs:
        return "| Ticker | Price | Day | Week | 52w Low | 52w High | % of High |\n|---|---|---|---|---|---|---|\n| No data | — | — | — | — | — | — |"
    rows = ["| Ticker | Name | Price | Day | Week | 52w Low | 52w High | % of High |",
            "|--------|------|------:|----:|-----:|--------:|---------:|----------:|"]
    for ticker, d in etfs.items():
        # Compute % of high precisely from the actual numbers
        pct = round((d['price'] / d['high52w']) * 100, 1) if d['high52w'] else 0
        day_str = f"{d['dayChg']:+.2f}%" if d.get('dayChg') is not None else "n/a"
        rows.append(
            f"| {ticker} | {d['name']} | ${d['price']:.4f} | {day_str} | "
            f"{d['weekChg']:+.2f}% | ${d['low52w']:.2f} | ${d['high52w']:.2f} | {pct:.1f}% |"
        )
    return "\n".join(rows)


def build_futures_table(prices: dict) -> str:
    futures = prices.get("futures", {})
    if not futures:
        return "| Contract | Price | Day | Week | 52w Low | 52w High | % of High |\n|---|---|---|---|---|---|---|\n| No data | — | — | — | — | — | — |"
    rows = ["| Contract | Name | Price | Day | Week | 52w Low | 52w High | % of High |",
            "|----------|------|------:|----:|-----:|--------:|---------:|----------:|"]
    for ticker, d in futures.items():
        pct = round((d['price'] / d['high52w']) * 100, 1) if d['high52w'] else 0
        day_str = f"{d['dayChg']:+.2f}%" if d.get('dayChg') is not None else "n/a"
        rows.append(
            f"| {ticker} | {d['name']} | ${d['price']:,.4f} | {day_str} | "
            f"{d['weekChg']:+.2f}% | ${d['low52w']:,.2f} | ${d['high52w']:,.2f} | {pct:.1f}% |"
        )
    return "\n".join(rows)


def build_newsletter_prompt(today_str: str, signal_summary: str, prices: dict) -> str:
    etf_table     = build_etf_table(prices)
    futures_table = build_futures_table(prices)
    price_date    = prices.get("date", "unknown")
    cp            = prices.get("commodityPrices", {})

    cplines = []
    for commodity in COMMODITIES:
        if commodity in cp:
            d = cp[commodity]
            pct = round((d['price'] / d['high52w']) * 100, 1) if d.get('high52w') else 0
            day_str = f"{d['dayChg']:+.2f}%" if d.get('dayChg') is not None else "n/a"
            cplines.append(
                f"  {commodity}: {d['ticker']} ${d['price']:,.4f} | "
                f"Day: {day_str} | Week: {d['weekChg']:+.2f}% | "
                f"52wk: ${d['low52w']:,.2f}--${d['high52w']:,.2f} | "
                f"% of 52w high: {pct:.1f}%"
            )
        else:
            cplines.append(f"  {commodity}: price data unavailable this week")

    return f"""You are the lead analyst at QuantAgri writing "The QuantAgri Intelligence Weekly".
Today is {today_str}. Write a complete institutional newsletter in Markdown.

== ACCURACY RULES — FOLLOW PRECISELY ==
1. PRICES: Use ONLY the exact prices from the tables below. Never fabricate or round differently.
   NOTE: If a Day Change cell shows "n/a", omit that figure from the newsletter or note it as unavailable
   rather than inventing a percentage. This occurs when the data gap between sessions exceeds one trading day.
2. PERCENT OF 52-WEEK HIGH: The % of 52w high is pre-calculated in the tables. Use those exact
   figures. Do not recalculate or round — quote them verbatim (e.g. 99.1%, not 100% if the
   table says 99.1%).
3. MEASUREMENTS: Use only the satellite figures listed below. Never add a figure, region, cause,
   growth stage or weather event that is not listed. NDVI rising in green-up and falling at maturity
   is normal. Call a crop unusual only if its listed deviation is beyond 2 in either direction.
4. PRICE DIRECTION: A crop better than expected means more supply, which is bearish for price.
   A crop worse than expected is bullish. Never reverse this.
5. SIGNALS: State a direction only for a region marked SIGNAL, and give its benchmark. For a region
   marked NO SIGNAL say that none is published. Never suggest entries, stops, targets or sizes.
6. UNCERTAINTY: Give the +/- with each NDVI figure and say when it is provisional.
7. LENGTH: As long as the facts allow and no longer. Write one line for a commodity with nothing measured.

== LIVE MARKET DATA (Yahoo Finance, {price_date}) ==

COMMODITY FUTURES (% of 52w high pre-calculated — use verbatim):
{chr(10).join(cplines)}

FUTURES TABLE (reproduce verbatim in newsletter):
{futures_table}

ETF TABLE (reproduce verbatim in newsletter):
{etf_table}

== SATELLITE MEASUREMENTS (Sentinel-2, cropland only) ==
{signal_summary}

== NEWSLETTER STRUCTURE ==

# The QuantAgri Intelligence Weekly
## {today_str}

---

**TEASER:** [The most notable measured fact, or the largest price move if no crop is unusual]

---

## Executive Overview
[Prices first, then what was measured. Say how many regions were measured and how many have a signal.]

## Live Market Snapshot

### Commodity Futures
[Reproduce futures table verbatim. 2-3 sentences on biggest weekly mover.]

### Agricultural ETFs
[Reproduce ETF table verbatim. Note best/worst performer, 52w positioning.
If any ETF is at exactly 100% of 52w high, verify the table says so — if table
shows 99.x%, use that exact figure, not "100%".]

## Commodity Deep Dives
[For each of Soybeans, Corn, Wheat, Sugar, Cotton:]
### [Commodity]
**Current Price:** [exact] | **Weekly Change:** [exact %] | **52w Position:** [exact %]
**Satellite:** [each measured region, or "No region is in season."]
**Signal:** [the published signal and its benchmark, or "None published" and why]

## ETFs
[Each ETF: exact price, exact weekly %, exact % of 52w high from table.
One sentence each.]

## What to Watch Next Week
- [3 bullets at most, only from the measurements and prices above]

---
*The QuantAgri Intelligence Weekly · {today_str}*
*Prices: Yahoo Finance (live, {price_date}). Crop data: Sentinel-2 L2A, cropland only, method version 3.*
*Futures prices: Yahoo Finance continuous front-month (=F) contracts; 52-week ranges span rolled contracts*
*and may differ from specific expiry-contract ranges (e.g., Jul-2026). Not investment advice.*
"""


def run():
    today     = datetime.now(timezone.utc)
    today_str = today.strftime("%B %d, %Y")
    date_str  = today.strftime("%Y-%m-%d")
    print(f"\n[NEWSLETTER] {today_str}\n")

    try:
        snapshot = load_latest_signals()
        print(f"  [SIG ] {snapshot.get('signalCount',0)} signals loaded")
    except FileNotFoundError as e:
        print(f"  [ERR ] {e}"); return

    if snapshot.get("version") != "v3" or not snapshot["measuredCount"]:
        print("  [STOP] No region has been measured, so there is nothing to report. No newsletter written.")
        return

    prices = load_latest_prices()
    print(f"  [PX  ] {len(prices.get('etfs',{}))} ETFs + {len(prices.get('futures',{}))} futures ({prices.get('date','?')})")

    prompt   = build_newsletter_prompt(today_str, summarise_signals(snapshot), prices)
    print(f"  [LLM ] {len(prompt):,} chars — calling Ollama Cloud...")
    markdown = chat(prompt, as_json=False, temperature=0.35)

    (NEWS_DIR / f"{date_str}.md").write_text(markdown)
    (NEWS_DIR / "latest.md").write_text(markdown)
    print(f"  [OUT ] {NEWS_DIR}/latest.md")
    print(f"\n[NEWSLETTER] Done — {len(markdown):,} chars\n")


if __name__ == "__main__":
    run()
