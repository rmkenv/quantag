import assert from "node:assert/strict";
import { test } from "node:test";
import { num, parseCsv } from "./csv.ts";
import { buildRegions, compare, groupOf, monthOf, rebuildSeasons } from "./model.ts";

test("csv handles quotes, CRLF and blanks", () => {
  const r = parseCsv('a,b\r\n"x, ""y""",\r\n');
  assert.deepEqual(r, [{ a: 'x, "y"', b: "" }]);
  assert.equal(num(""), null);
  assert.equal(num("nan"), null);
  assert.equal(num("0"), 0);
});

test("values are grouped by method and, for the old one, by the 2022 offset", () => {
  assert.equal(groupOf(2022, 1, null), "early");
  assert.equal(groupOf(2022, 2, null), "shifted");
  assert.equal(groupOf(2018, 7, 3), "current");
  assert.deepEqual(monthOf("2026-06-28", "current"), { year: 2026, month: 7 });
  assert.deepEqual(monthOf("2026-06-28"), { year: 2026, month: 6 });
});

const live = (asOf: string, comp: string, ndvi: string, v = "") => ({
  commodity: "soy", region_id: "mato_grosso_br", season_start: "2026-10-01", as_of_date: asOf,
  latest_composite_date: comp, current_ndvi: ndvi, current_lswi: "0.1", current_ndvi_velocity: "0.16", method_version: v,
});

test("a composite keeps its latest value, and moved window edges merge", () => {
  const [s] = rebuildSeasons([live("2026-10-20", "2026-10-17", "0.3"), live("2026-10-25", "2026-10-17", "0.4"), live("2026-10-26", "2026-10-19", "0.41"), live("2026-11-05", "2026-11-04", "0.5")]);
  assert.deepEqual(s.composites.map((c) => [c.date, c.ndvi]), [["2026-10-19", 0.41], ["2026-11-04", 0.5]]);
  assert.equal(s.composites[0].velocity, 0.01);
});

test("only like-for-like seasons are compared, and never the season itself", () => {
  const past = [
    { season: 2018, year: 2018, month: 11, ndvi: 0.7, group: "current" as const },
    { season: 2023, year: 2023, month: 11, ndvi: 0.45, group: "shifted" as const },
    { season: 2026, year: 2026, month: 11, ndvi: 0.1, group: "shifted" as const },
  ];
  const [s] = rebuildSeasons([live("2026-11-05", "2026-11-04", "0.5")]);
  const c = compare(s, past)!;
  assert.deepEqual([c.seasons, c.low, c.verdict], [1, 0.45, "above"]);
  const [fixed] = rebuildSeasons([live("2026-11-05", "2026-11-04", "0.7", "3")]);
  assert.equal(compare(fixed, past)!.low, 0.7);
});

test("old scorecard rows are withheld; the full series wins over the rebuild", () => {
  const soy = buildRegions({
    live: [live("2026-11-05", "2026-11-04", "0.5")], history: [],
    scorecard: [{ commodity: "soy", region_id: "mato_grosso_br", conviction: "NEUTRAL", conviction_score: "0", ml_beat_prob: "0.5" }],
    composites: [{ commodity: "soy", region_id: "mato_grosso_br", season_year: "2026", composite_date: "2026-10-03", ndvi: "0.6", lswi: "", ndvi_velocity: "0.002", ndvi_se: "0.01", provisional: "False", method_version: "3" }],
  }).find((r) => r.id === "soy/mato_grosso_br")!;
  assert.equal(soy.signal.published, false);
  assert.deepEqual(soy.seasons[0].composites.map((c) => c.ndvi), [0.6]);
  assert.equal(soy.seasons[0].composites[0].velocity, 0.002);
});

test("a provisional window is shown but never compared", () => {
  const c = (date: string, ndvi: number, provisional: boolean) => ({ date, ndvi, se: 0.01, lswi: null, velocity: null, provisional, group: "current" as const });
  const past = [{ season: 2018, year: 2018, month: 11, ndvi: 0.6, group: "current" as const }];
  const r = compare({ start: "2026-10-01", composites: [c("2026-11-02", 0.6, false), c("2026-12-04", 0.1, true)] }, past)!;
  assert.deepEqual([r.month, r.value, r.verdict], [11, 0.6, "within"]);
});
