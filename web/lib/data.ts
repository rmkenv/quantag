import { readFile } from "node:fs/promises";
import path from "node:path";
import { parseCsv, type Row } from "./csv.ts";
import { buildRegions, readYields } from "./model.ts";

const BASE = process.env.QUANTAG_DATA_BASE ?? "https://raw.githubusercontent.com/rmkenv/quantag/main";
export const REVALIDATE = 3600;

/** Latest from GitHub, else the bundled copy. An optional file may be absent. */
async function load(file: string, optional = false): Promise<{ rows: Row[]; bundled: boolean }> {
  try {
    const res = await fetch(`${BASE}/${file}`, { next: { revalidate: REVALIDATE }, signal: AbortSignal.timeout(8000) });
    if (res.ok) return { rows: parseCsv(await res.text()), bundled: false };
    if (optional && res.status === 404) return { rows: [], bundled: false };
  } catch {
    // Fall through to the bundled copy
  }
  try {
    return { rows: parseCsv(await readFile(path.join(process.cwd(), "data", path.basename(file)), "utf8")), bundled: true };
  } catch (e) {
    if (optional) return { rows: [], bundled: true };
    throw e;
  }
}

async function loadText(file: string): Promise<string | null> {
  try {
    const res = await fetch(`${BASE}/${file}`, { next: { revalidate: REVALIDATE }, signal: AbortSignal.timeout(8000) });
    return res.ok ? await res.text() : null;
  } catch {
    return null;
  }
}

export interface Quote { ticker: string; name: string; price: number; dayChg?: number | null; weekChg: number | null; low52w: number; high52w: number; lastDate: string }

export async function getMarkets() {
  const [prices, newsletter, digest] = await Promise.all([
    loadText("data/prices/latest.json"), loadText("data/newsletter/latest.md"), loadText("data/rs_newsletter/latest.md"),
  ]);
  let futures: Quote[] = [], etfs: Quote[] = [];
  try {
    const p = JSON.parse(prices ?? "{}");
    futures = Object.values(p.futures ?? {});
    etfs = Object.values(p.etfs ?? {});
  } catch {
    // Shown as unavailable
  }
  return { futures, etfs, newsletter, digest };
}

export async function getData() {
  const [live, history, scorecard, composites, yields] = await Promise.all([
    load("quantagri_live/quantagri_live_results.csv"),
    load("quantagri_historical/quantagri_monthly_ALL.csv"),
    load("quantagri_live/quantagri_signal_scorecard.csv"),
    load("quantagri_live/quantagri_composites.csv", true),
    load("official_yields.csv"),
  ]);
  const regions = buildRegions({ live: live.rows, history: history.rows, scorecard: scorecard.rows, composites: composites.rows });
  return {
    regions,
    yields: readYields(yields.rows),
    asOf: regions.map((r) => r.asOf ?? "").sort().at(-1) ?? "",
    bundled: [live, history, scorecard, yields].some((f) => f.bundled),
  };
}
