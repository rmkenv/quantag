import type { Metadata } from "next";
import { StepChart } from "@/components/step-chart";
import { getData } from "@/lib/data";
import { PUBLISHED } from "@/lib/nass";
import { offsetStep } from "@/lib/model";

export const revalidate = 3600;
export const metadata: Metadata = { title: "Data health" };

export default async function Health() {
  const { regions: all, yields } = await getData();
  const regions = all.filter((r) => r.active);
  const steps = regions.flatMap((r) => { const s = offsetStep(r.past); return s ? [{ name: `${r.crop}, ${r.place}`, ...s }] : []; });
  const lift = steps.length ? steps.reduce((a, s) => a + s.before - s.after, 0) / steps.length : 0;
  const unsourced = yields.filter((y) => !y.source).length;
  const pairs = PUBLISHED.flatMap((n) => {
    const y = yields.find((v) => v.commodity === n.commodity && v.region === n.region && v.year === n.year);
    return y ? [{ ...n, file: y.value, gap: y.value - n.value }] : [];
  });
  const wrong = pairs.filter((x) => Math.abs(x.gap) > 1);
  const withheld = regions.filter((r) => !r.signal.published);
  const years = Array.from({ length: 10 }, (_, i) => 2016 + i);
  const have = (r: (typeof regions)[number], y: number) => r.past.some((p) => p.season === y && p.group === "current");
  const gaps = regions.reduce((n, r) => n + years.filter((y) => !have(r, y)).length, 0);
  const place = (c: string, g: string) => { const r = regions.find((x) => x.commodity === c && x.region === g); return r ? `${r.crop}, ${r.place}` : g; };

  const older = regions.filter((r) => { const g = r.seasons.at(-1)?.composites.at(-1)?.group; return g && g !== "current"; });

  const il = (c: string) => regions.find((r) => r.commodity === c && r.region === "illinois_us")?.seasons.at(-1)?.composites ?? [];
  const same = il("corn").flatMap((a) => { const b = il("soy").find((x) => x.date === a.date); return b ? [Math.abs(a.ndvi - b.ndvi)] : []; }).sort((a, b) => a - b);
  const typical = same[Math.floor(same.length / 2)];

  return (
    <>
      <h1>What stands between this data and a signal</h1>
      <p className="lead">Every check below is recalculated from the repository each hour. A problem leaves this page once the data is fixed.</p>

      {steps.length > 0 && (
        <section className="panel">
          <h2>NDVI drops {lift.toFixed(2)} in 2022 because an offset was never removed</h2>
          <p>ESA began adding 1000 to every Sentinel-2 value on 25 January 2022. Past seasons from before and after that date cannot be compared until the later ones are processed again.</p>
          <StepChart rows={steps} />
          <p className="soft small">Mean NDVI over the calendar months that exist on both sides.</p>
          <p><b>To fix:</b> run QuantAgri Historical Seasons. It replaces these values, and this section disappears.</p>
        </section>
      )}

      {unsourced > 0 && (
        <section className="panel">
          <h2>{wrong.length ? `${wrong.length} of the ${pairs.length} yields checked do not match USDA` : `${unsourced} yields have no source`}</h2>
          <p>{unsourced} of {yields.length} yields on file name no source, so calibration and training ignore them.{wrong.length > 0 && " These were checked against published state figures, in bushels an acre."}</p>
          {pairs.length > 0 && <div className="scroll"><table>
            <thead><tr><th>Region</th><th>Year</th><th className="n">On file</th><th className="n">Published</th><th className="n">Error</th></tr></thead>
            <tbody>{pairs.map((x) => (
              <tr key={`${x.commodity}${x.region}${x.year}`}><td>{place(x.commodity, x.region)}</td><td>{x.year}</td><td className="n">{x.file}</td>
                <td className="n"><a href={x.url}>{x.value}</a></td><td className="n">{x.gap > 0 ? "+" : x.gap < 0 ? "−" : ""}{Math.abs(x.gap).toFixed(0)}</td></tr>
            ))}</tbody>
          </table></div>}
          <p style={{ marginTop: 16 }}><b>To fix:</b> add a free NASS key as the NASS_API_KEY secret and run the monthly analysis. Enter Brazil, Russia, Texas and China by hand with a source.</p>
        </section>
      )}

      {withheld.length > 0 && (
        <section className="panel">
          <h2>{withheld.length} of {regions.length} regions have no usable signal</h2>
          <div className="scroll"><table>
            <thead><tr><th>Region</th><th>Why it is withheld</th></tr></thead>
            <tbody>{withheld.map((r) => <tr key={r.id}><td>{r.crop}, {r.place}</td><td>{r.signal.reason}</td></tr>)}</tbody>
          </table></div>
        </section>
      )}

      {gaps > 0 && (
        <section className="panel">
          <h2>{gaps} of {regions.length * years.length} past seasons still need the current method</h2>
          <p>A model needs at least eight seasons with both imagery and a sourced yield.</p>
          <p><b>To fix:</b> run QuantAgri Historical Seasons once. It measures every region and can be re-run if any fail.</p>
          <div className="scroll"><table>
            <thead><tr><th>Region</th>{years.map((y) => <th key={y}>{y}</th>)}</tr></thead>
            <tbody>{regions.map((r) => (
              <tr key={r.id}><td style={{ whiteSpace: "nowrap" }}>{r.crop}, {r.place}</td>
                {years.map((y) => <td key={y}><span className={have(r, y) ? "dot" : "dot off"} role="img" aria-label={have(r, y) ? "present" : "missing"} /></td>)}</tr>
            ))}</tbody>
          </table></div>
        </section>
      )}

      {older.length > 0 && <section className="panel">
        <h2>{older.length} regions still show averages of rectangles, not fields</h2>
        <p>
          Their latest season was measured the old way: a box that includes towns, forest and other crops, using only the clearest image tile each day.
          {same.length > 0 && typical < 0.01 && <> Illinois corn and soy use the same box, so their NDVI typically differs by {typical < 0.001 ? "less than 0.001" : typical.toFixed(3)}.</>}
        </p>
        <p>Each region moves to the current method, with crop masks and a fixed set of tiles, the next time it is in season.</p>
      </section>}
    </>
  );
}
