import Link from "next/link";
import { SeasonCalendar } from "@/components/season-calendar";
import { getData } from "@/lib/data";
import { f2 } from "@/lib/format";
import { MONTHS, inSeason } from "@/lib/regions";

export const revalidate = 3600;

export default async function Home() {
  const { regions, asOf } = await getData();
  const watched = regions.filter((r) => r.active);
  const paused = regions.filter((r) => !r.active);
  const active = watched.filter((r) => inSeason(r, new Date(asOf)));
  const seen = watched.filter((r) => r.seasons.length);
  const unseen = watched.filter((r) => !r.seasons.length);
  const published = regions.filter((r) => r.signal.published);
  const offset = watched.some((r) => r.seasons.at(-1)?.composites.at(-1)?.group === "shifted");
  const names = active.map((r) => `${r.place} ${r.crop.toLowerCase()}`);

  return (
    <>
      <h1>{active.length ? `In season now: ${names.slice(0, 3).join(", ")}${names.length > 3 ? ` and ${names.length - 3} more` : ""}` : "No region is in season"}</h1>
      <div className="lead">
        {active.map((r) => r.comparison && (
          <p key={r.id}>
            {r.place}: {MONTHS[r.comparison.month - 1]} NDVI is {f2(r.comparison.value)}, {r.comparison.verdict} the{" "}
            {f2(r.comparison.low)} to {f2(r.comparison.high)} seen in {r.comparison.seasons} comparable {r.comparison.seasons === 1 ? "season" : "seasons"}.
          </p>
        ))}
      </div>

      {(!published.length || offset) && (
        <div className="note">
          {!published.length && <p><b>No trading signals are published.</b> No region has shown that it can predict yield better than the trend and USDA. <Link href="/evidence">See the evidence</Link></p>}
          {offset && <p>Regions not yet measured with the current method read about 0.2 low and cover more than cropland. <Link href="/data-health">See what needs fixing</Link></p>}
        </div>
      )}

      <section className="panel">
        <h2>The last 12 months, as the satellite saw them</h2>
        <p className="soft">Each block is a 16-day composite. Darker means denser green vegetation.</p>
        <div style={{ marginTop: 20 }}><SeasonCalendar regions={seen} end={asOf} /></div>
        {paused.length > 0 && (
          <p className="soft" style={{ marginTop: 20 }}>
            Paused until they have official yields to be tested against: {paused.map((r, i) => <span key={r.id}>{i > 0 && ", "}<Link href={`/region/${r.id}`}>{r.place} {r.crop.toLowerCase()}</Link></span>)}.
          </p>
        )}
        {unseen.length > 0 && (
          <p className="soft" style={{ marginTop: 20 }}>
            Not measured yet: {unseen.map((r, i) => <span key={r.id}>{i > 0 && ", "}<Link href={`/region/${r.id}`}>{r.place} {r.crop.toLowerCase()}</Link></span>)}.
          </p>
        )}
      </section>

      {published.length > 0 && (
        <section className="panel">
          <h2>Signals that passed their checks</h2>
          <p className="soft">SHORT means a bigger crop than the benchmark, so more supply and pressure on price. LONG means a smaller one.</p>
          <div className="scroll"><table>
            <thead><tr><th>Region</th><th>Signal</th><th className="n">Predicted yield</th><th>Benchmark</th><th className="n">Chance yield is above it</th></tr></thead>
            <tbody>{published.map((r) => (
              <tr key={r.id}>
                <td><Link href={`/region/${r.id}`}>{r.crop}, {r.place}</Link></td><td>{r.signal.label}</td>
                <td className="n">{r.signal.predicted}</td><td>{r.signal.benchmarkYield}, {r.signal.benchmark}</td><td className="n">{r.signal.probability === null ? "" : `${Math.round(r.signal.probability * 100)}%`}</td>
              </tr>))}
            </tbody>
          </table></div>
        </section>
      )}
    </>
  );
}
