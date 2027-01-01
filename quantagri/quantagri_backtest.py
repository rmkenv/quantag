"""
WOULD IT HAVE MADE MONEY?
-------------------------
Predicting yield pays only if it beats what the market already expects, and
by mid-September the market has USDA's September forecast.

One trade a year for corn and one for soybeans:
  signal   the model against USDA's September forecast, across the states
           modelled, weighted by harvested area. Above: SHORT. Below: LONG
  enter    first close on or after 16 September, once the key months are in
  exit     first close on or after 16 October, after USDA's October report
  cost     0.2% for the round trip

The model is refitted for each year on earlier years only. Dates are fixed
so the front contract is the new-crop one (December corn, November soybeans)
for the whole trade and no roll is crossed.

"perfect foresight" trades on the final yield. It is the ceiling: if knowing
the answer does not pay, no forecast can.
"""
import os

import numpy as np
import pandas as pd

from quantagri_county_model import SETS, load_panels, walk_forward

TICKERS = {"corn": "ZC=F", "soy": "ZS=F"}
PRICES, TRADES, SUMMARY = "data/prices/history.csv", "quantagri_analysis/quantagri_backtest_trades.csv", "quantagri_analysis/quantagri_backtest.csv"
COST = 0.002
ENTER, EXIT = (9, 16), (10, 16)
SETTINGS = {"NDVI and weather": ("both", 5), "weather only": ("weather", 8)}   # predictors, seasons needed first


def update_prices(path: str = PRICES) -> pd.DataFrame:
    held = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=["date", "commodity", "close"])
    try:
        import yfinance as yf
        parts = []
        for commodity, ticker in TICKERS.items():
            d = yf.download(ticker, start="2000-01-01", progress=False, auto_adjust=False)["Close"].squeeze("columns").dropna()
            if len(d) > 1000:
                parts.append(pd.DataFrame({"date": d.index.strftime("%Y-%m-%d"), "commodity": commodity, "close": d.to_numpy().round(4)}))
        if len(parts) == len(TICKERS):
            held = pd.concat(parts)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            held.to_csv(path, index=False)
    except Exception as e:
        print(f"Prices not refreshed: {type(e).__name__} {str(e)[:120]}")
    return held


def close_on(prices: pd.Series, year: int, day: tuple) -> float:
    """First close on or after the day, if within a week of it."""
    when = pd.Timestamp(year, *day)
    d = prices[(prices.index >= when) & (prices.index <= when + pd.Timedelta(days=7))]
    return float(d.iloc[0]) if len(d) else np.nan


def sign_flip_p(r: np.ndarray, draws: int = 9999, seed: int = 0) -> float:
    """One-sided: how often random directions do at least this well."""
    if len(r) < 2:
        return np.nan
    flips = np.random.default_rng(seed).choice([-1, 1], (draws, len(r)))
    return float((1 + ((flips * r).mean(1) >= r.mean()).sum()) / (draws + 1))


def surprise(panel, guess: pd.DataFrame) -> pd.Series:
    """{year: guess against USDA's September forecast}, area-weighted over states with both."""
    rows = {}
    for year, g in guess.groupby("year"):
        top = bottom = 0.0
        for r in g.itertuples():
            usda = panel.september[r.region_id][year - panel.years[0]]
            area = panel.area[panel.region == r.region_id].sum()
            if np.isfinite(usda) and np.isfinite(r.predicted):
                top, bottom = top + area * (r.predicted - usda), bottom + area * usda
        if bottom:
            rows[year] = top / bottom
    return pd.Series(rows, dtype=float)


def trades_for(panel, prices: pd.DataFrame, forecasts: pd.DataFrame) -> pd.DataFrame:
    f = forecasts[(forecasts["commodity"] == panel.commodity) & (forecasts["month"] == 9)]
    panel.september = {r: f[f["region_id"] == r].groupby("year")["forecast"].last().reindex(panel.years).to_numpy(float) for r in panel.state}
    p = prices[prices["commodity"] == panel.commodity]
    p = pd.Series(p["close"].to_numpy(), index=pd.to_datetime(p["date"])).sort_index()
    final = pd.DataFrame([{"region_id": r, "year": int(y), "predicted": v[i]} for r, v in panel.state.items()
                          for i, y in enumerate(panel.years) if np.isfinite(v[i])])
    guesses = {"perfect foresight": final, **{k: walk_forward(panel, SETS[s], n) for k, (s, n) in SETTINGS.items()}}
    rows = []
    for name, guess in guesses.items():
        for year, gap in (surprise(panel, guess) if len(guess) else pd.Series(dtype=float)).items():
            a, b = close_on(p, year, ENTER), close_on(p, year, EXIT)
            if not (np.isfinite(a) and np.isfinite(b)) or gap == 0:
                continue
            side = -1 if gap > 0 else 1
            rows.append({"strategy": name, "commodity": panel.commodity, "year": int(year), "gap_to_usda": round(gap, 4),
                         "signal": "SHORT" if side < 0 else "LONG", "enter": a, "exit": b, "net_return": round(side * (b / a - 1) - COST, 4)})
    return pd.DataFrame(rows)


def summarise(trades: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (name, commodity), t in trades.groupby(["strategy", "commodity"], sort=False):
        r = t["net_return"].to_numpy()
        rows.append({"strategy": name, "commodity": commodity, "trades": len(r), "first_year": t["year"].min(), "last_year": t["year"].max(),
                     "won": round(float((r > 0).mean()), 3), "mean_net_return": round(float(r.mean()), 4),
                     "worst": round(float(r.min()), 4), "p_value": round(sign_flip_p(r), 3)})
    return pd.DataFrame(rows, columns=["strategy", "commodity", "trades", "first_year", "last_year", "won", "mean_net_return", "worst", "p_value"])


if __name__ == "__main__":
    prices, panels = update_prices(), load_panels()
    forecasts = pd.read_csv("usda_forecasts.csv") if os.path.exists("usda_forecasts.csv") else pd.DataFrame()
    parts = [trades_for(panels[c], prices, forecasts) for c in TICKERS if c in panels] if len(prices) and len(forecasts) else []
    parts = [t for t in parts if len(t)]
    if not parts:
        print("Backtest needs county yields, USDA forecasts and prices.")
    else:
        trades = pd.concat(parts, ignore_index=True)
        os.makedirs(os.path.dirname(TRADES), exist_ok=True)
        trades.to_csv(TRADES, index=False)
        summary = summarise(trades)
        summary.to_csv(SUMMARY, index=False)
        print(summary.to_string(index=False))
