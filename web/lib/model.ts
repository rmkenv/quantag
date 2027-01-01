import { num, type Row } from "./csv.ts";
import { REGIONS, seasonMonths, type RegionConfig } from "./regions.ts";

/** Days between composites. Version 1 stored velocity per composite, not per day. */
const COMPOSITE_DAYS = 16;
const DAY = 86_400_000;

/**
 * Values may only be compared within one group:
 *   current  fixed crop mask and tiles, offset removed (method 3)
 *   shifted  the first pipeline, February 2022 on: 2022 offset not removed
 *   early    the first pipeline, before that
 */
export type Group = "current" | "shifted" | "early";
export interface Composite {
  date: string; ndvi: number; se: number | null; lswi: number | null; velocity: number | null;
  provisional: boolean; group: Group;
}
export interface PastMonth { season: number; year: number; month: number; ndvi: number; group: Group }
export interface Season { start: string; composites: Composite[] }
export interface Signal {
  published: boolean; reason: string; label: string; probability: number | null;
  predicted: number | null; benchmark: string; benchmarkYield: number | null;
}
export interface Comparison {
  month: number; value: number; seasons: number; low: number; high: number; mean: number;
  verdict: "above" | "within" | "below";
}
export interface Region extends RegionConfig {
  id: string;
  asOf: string | null;
  seasons: Season[];
  past: PastMonth[];
  signal: Signal;
  comparison: Comparison | null;
}
export interface YieldRow { commodity: string; region: string; year: number; value: number; source: string }

export function groupOf(year: number, month: number, method: number | null): Group {
  if ((method ?? 1) >= 3) return "current";
  return year * 12 + month >= 2022 * 12 + 2 ? "shifted" : "early";
}

/** Method 3 gives a window to the month holding its midpoint; before, to the month it began in. */
export function monthOf(date: string, group: Group = "early") {
  const t = new Date(Date.parse(date) + (group === "current" ? (COMPOSITE_DAYS / 2) * DAY : 0));
  return { year: t.getUTCFullYear(), month: t.getUTCMonth() + 1 };
}
const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;

function toComposite(date: string, r: Row, ndviKey: string, lswiKey: string, velKey: string): Composite | null {
  const ndvi = num(r[ndviKey]);
  if (ndvi === null) return null;
  const method = num(r.method_version) ?? 1;
  const raw = num(r[velKey]);
  const { year, month } = monthOf(date);
  return {
    date, ndvi, se: num(r.ndvi_se), lswi: num(r[lswiKey]),
    velocity: raw === null ? null : method >= 3 ? raw : raw / COMPOSITE_DAYS,
    provisional: /^true$/i.test(r.provisional ?? ""),
    group: groupOf(year, month, method),
  };
}

/**
 * Older runs saved only the newest composite each day, so a season is rebuilt
 * from the last value each composite had. Window edges moved between some
 * runs, so dates under half a window apart are one composite: keep the later run.
 */
export function rebuildSeasons(live: Row[]): Season[] {
  const byStart = new Map<string, Row[]>();
  for (const r of live) {
    if (!r.latest_composite_date) continue;
    byStart.set(r.season_start, [...(byStart.get(r.season_start) ?? []), r]);
  }
  return [...byStart].sort().map(([start, rows]) => {
    const kept: Row[] = [];
    for (const r of [...rows].sort((a, b) => b.as_of_date.localeCompare(a.as_of_date))) {
      const t = Date.parse(r.latest_composite_date);
      if (kept.every((k) => Math.abs(Date.parse(k.latest_composite_date) - t) >= (COMPOSITE_DAYS / 2) * DAY)) kept.push(r);
    }
    const composites = kept
      .map((r) => toComposite(r.latest_composite_date, r, "current_ndvi", "current_lswi", "current_ndvi_velocity"))
      .filter((c): c is Composite => c !== null)
      .sort((a, b) => a.date.localeCompare(b.date));
    return { start, composites };
  });
}

function readSignal(row: Row | undefined): Signal {
  const none = (reason: string): Signal => ({ published: false, reason, label: "Withheld", probability: null, predicted: null, benchmark: "", benchmarkYield: null });
  if (!row) return none("No scorecard row for this region");
  if (row.status === "withheld") return none(row.reason || "No reason recorded");
  // The first scorer never loaded a model: it wrote 0.5 and NEUTRAL for every region.
  if (row.status === undefined) return none("No trained model");
  return {
    published: true, reason: "", label: row.signal, probability: num(row.prob_above),
    predicted: num(row.predicted_yield), benchmark: row.benchmark, benchmarkYield: num(row.benchmark_yield),
  };
}

export function compare(season: Season | undefined, past: PastMonth[]): Comparison | null {
  const settled = season?.composites.filter((c) => !c.provisional) ?? [];
  const last = settled.at(-1);
  if (!season || !last) return null;
  const { month } = monthOf(last.date, last.group);
  const value = mean(settled.filter((c) => monthOf(c.date, c.group).month === month).map((c) => c.ndvi));
  const like = past.filter((p) => p.month === month && p.group === last.group && p.season !== +season.start.slice(0, 4)).map((p) => p.ndvi);
  if (!like.length) return null;
  const low = Math.min(...like), high = Math.max(...like);
  return { month, value, seasons: like.length, low, high, mean: mean(like), verdict: value > high ? "above" : value < low ? "below" : "within" };
}

export function buildRegions(t: { live: Row[]; history: Row[]; scorecard: Row[]; composites: Row[] }): Region[] {
  return REGIONS.map((cfg) => {
    const mine = (r: Row) => r.commodity === cfg.commodity && r.region_id === cfg.region;
    const live = t.live.filter(mine);
    const seasons = rebuildSeasons(live);

    // The full series, where a newer pipeline wrote one, replaces the rebuild.
    for (const r of t.composites.filter(mine)) {
      const season = seasons.find((s) => s.start.startsWith(r.season_year));
      if (!season) continue;
      const full = t.composites.filter((c) => mine(c) && c.season_year === r.season_year)
        .map((c) => toComposite(c.composite_date, c, "ndvi", "lswi", "ndvi_velocity"))
        .filter((c): c is Composite => c !== null);
      season.composites = full.sort((a, b) => a.date.localeCompare(b.date));
    }

    const past = t.history.filter(mine).flatMap((r): PastMonth[] => {
      const ndvi = num(r.ndvi_mean);
      if (ndvi === null || !seasonMonths(cfg).includes(+r.month)) return [];
      return [{ season: +r.season_year, year: +r.year, month: +r.month, ndvi, group: groupOf(+r.year, +r.month, num(r.method_version)) }];
    });

    return {
      ...cfg, id: `${cfg.commodity}/${cfg.region}`,
      asOf: live.map((r) => r.as_of_date).sort().at(-1) ?? null,
      seasons, past,
      signal: readSignal(t.scorecard.find(mine)),
      comparison: compare(seasons.at(-1), past),
    };
  });
}

/** Mean NDVI either side of the offset, over calendar months present on both. */
export function offsetStep(past: PastMonth[]): { before: number; after: number } | null {
  const months = [...new Set(past.map((p) => p.month))];
  const pairs = months.flatMap((m) => {
    const b = past.filter((p) => p.month === m && p.group === "early").map((p) => p.ndvi);
    const a = past.filter((p) => p.month === m && p.group === "shifted").map((p) => p.ndvi);
    return a.length && b.length ? [{ b: mean(b), a: mean(a) }] : [];
  });
  return pairs.length ? { before: mean(pairs.map((p) => p.b)), after: mean(pairs.map((p) => p.a)) } : null;
}

export const readYields = (rows: Row[]): YieldRow[] =>
  rows.map((r) => ({ commodity: r.commodity, region: r.region_id, year: +r.year, value: num(r.official_yield) ?? 0, source: (r.source ?? "").trim() }))
    .filter((r) => r.value > 0);
