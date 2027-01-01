import assert from "node:assert/strict";
import { test } from "node:test";
import { num, parseCsv } from "./csv.ts";
import { buildRegions, compare, hasOffset, rebuildSeasons } from "./model.ts";

test("csv handles quotes, CRLF and blanks", () => {
  const r = parseCsv('a,b\r\n"x, ""y""",\r\n');
  assert.deepEqual(r, [{ a: 'x, "y"', b: "" }]);
  assert.equal(num(""), null);
  assert.equal(num("nan"), null);
  assert.equal(num("0"), 0);
});

test("offset applies from Feb 2022 to version 1 only", () => {
  assert.equal(hasOffset(2022, 1, null), false);
  assert.equal(hasOffset(2022, 2, null), true);
  assert.equal(hasOffset(2026, 7, 2), false);
});

const live = (asOf: string, comp: string, ndvi: string, v = "") => ({
  commodity: "soy", region_id: "mato_grosso_br", season_start: "2026-10-01", as_of_date: asOf,
  latest_composite_date: comp, current_ndvi: ndvi, current_lswi: "0.1", current_ndvi_velocity: "0.16", pipeline_version: v,
});

test("a composite keeps its latest value, and moved window edges merge", () => {
  const [s] = rebuildSeasons([live("2026-10-20", "2026-10-17", "0.3"), live("2026-10-25", "2026-10-17", "0.4"), live("2026-10-26", "2026-10-19", "0.41"), live("2026-11-05", "2026-11-04", "0.5")]);
  assert.deepEqual(s.composites.map((c) => [c.date, c.ndvi]), [["2026-10-19", 0.41], ["2026-11-04", 0.5]]);
  assert.equal(s.composites[0].velocity, 0.01);
});

test("only like-for-like seasons are compared, and never the season itself", () => {
  const past = [
    { season: 2018, year: 2018, month: 11, ndvi: 0.7, offset: false },
    { season: 2023, year: 2023, month: 11, ndvi: 0.45, offset: true },
    { season: 2026, year: 2026, month: 11, ndvi: 0.1, offset: true },
  ];
  const [s] = rebuildSeasons([live("2026-11-05", "2026-11-04", "0.5")]);
  const c = compare(s, past)!;
  assert.deepEqual([c.seasons, c.low, c.verdict], [1, 0.45, "above"]);
  const [fixed] = rebuildSeasons([live("2026-11-05", "2026-11-04", "0.7", "2")]);
  assert.equal(compare(fixed, past)!.low, 0.7);
});

test("old scorecard rows are withheld; the full series wins over the rebuild", () => {
  const regions = buildRegions({
    live: [live("2026-11-05", "2026-11-04", "0.5")], history: [],
    scorecard: [{ commodity: "soy", region_id: "mato_grosso_br", conviction: "NEUTRAL", conviction_score: "0", ml_beat_prob: "0.5" }],
    composites: [{ commodity: "soy", region_id: "mato_grosso_br", season_year: "2026", composite_date: "2026-10-03", ndvi: "0.6", lswi: "", ndvi_velocity: "0.002", pipeline_version: "2" }],
  });
  assert.equal(regions[0].signal.published, false);
  assert.deepEqual(regions[0].seasons[0].composites.map((c) => c.ndvi), [0.6]);
  assert.equal(regions[0].seasons[0].composites[0].velocity, 0.002);
});
