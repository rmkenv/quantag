import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { SeasonChart, VelocityChart } from "@/components/season-chart";
import { getData } from "@/lib/data";
import { day, f2, perDay } from "@/lib/format";
import { PUBLISHED } from "@/lib/nass";
import { MONTHS, REGIONS, seasonMonths } from "@/lib/regions";

export const revalidate = 3600;
export const dynamicParams = false;
export const generateStaticParams = () => REGIONS.map(({ commodity, region }) => ({ commodity, region }));

type Props = { params: Promise<{ commodity: string; region: string }> };

export async function generateMetadata({ params }: Props): Promise<Metadata> {
  const p = await params;
  const r = REGIONS.find((x) => x.commodity === p.commodity && x.region === p.region);
  return { title: r ? `${r.crop}, ${r.place}` : "Region not found" };
}

export default async function RegionPage({ params }: Props) {
  const p = await params;
  const { regions, yields } = await getData();
  const r = regions.find((x) => x.commodity === p.commodity && x.region === p.region);
  if (!r) notFound();

  const season = r.seasons.at(-1);
  const months = seasonMonths(r);
  const c = r.comparison;
  const mine = yields.filter((y) => y.commodity === r.commodity && y.region === r.region).sort((a, b) => b.year - a.year);
  const check = (year: number) => PUBLISHED.find((n) => n.commodity === r.commodity && n.region === r.region && n.year === year);
  const hasCheck = mine.some((y) => check(y.year));

  return (
    <>
      <h1>{r.crop}, {r.place}</h1>
      <p className="lead">
        {c ? <>{MONTHS[c.month - 1]} NDVI {f2(c.value)}, {c.verdict} the {f2(c.low)} to {f2(c.high)} range of {c.seasons} comparable {c.seasons === 1 ? "season" : "seasons"}.</>
          : "There are no comparable past seasons for the newest month."}
        {r.asOf && <> Last run {day(r.asOf)}.</>}
      </p>
      {!r.signal.published
        ? <div className="note"><p><b>Signal withheld.</b> {r.signal.reason}. <Link href="/data-health">See data health</Link></p></div>
        : <p><b>{r.signal.label}</b>: predicted yield {r.signal.predicted} against {r.signal.benchmarkYield} ({r.signal.benchmark}).</p>}

      {season ? (
        <section className="panel">
          <h2>Vegetation through the season</h2>
          <SeasonChart composites={season.composites} past={r.past} months={months} seasonYear={+season.start.slice(0, 4)} />
          <h2 style={{ marginTop: 32 }}>Spectral velocity</h2>
          <p className="soft">NDVI change per day since the previous composite.</p>
          <VelocityChart composites={season.composites} months={months} />
          <details>
            <summary>Show the composites as a table</summary>
            <div className="scroll"><table>
              <thead><tr><th>16 days from</th><th className="n">NDVI</th><th className="n">Standard error</th><th className="n">LSWI, canopy water</th><th className="n">Change a day</th></tr></thead>
              <tbody>{[...season.composites].reverse().map((x) => (
                <tr key={x.date}><td>{day(x.date)}{x.provisional && ", provisional"}</td><td className="n">{x.ndvi.toFixed(3)}</td><td className="n">{x.se?.toFixed(3) ?? "none"}</td><td className="n">{x.lswi?.toFixed(3) ?? "none"}</td><td className="n">{perDay(x.velocity)}</td></tr>
              ))}</tbody>
            </table></div>
          </details>
          {r.past.length > 0 && <details>
            <summary>Show past seasons as a table</summary>
            <div className="scroll"><table>
              <thead><tr><th>Season from</th>{months.map((m) => <th className="n" key={m}>{MONTHS[m - 1]}</th>)}</tr></thead>
              <tbody>{[...new Set(r.past.map((x) => x.season))].sort().reverse().map((s) => (
                <tr key={s}><td>{s}</td>{months.map((m) => <td className="n" key={m}>{r.past.find((x) => x.season === s && x.month === m)?.ndvi.toFixed(2) ?? ""}</td>)}</tr>
              ))}</tbody>
            </table></div>
          </details>}
        </section>
      ) : <section className="panel"><h2>No composites yet</h2><p>The daily monitor adds this region when its season opens in {MONTHS[r.start - 1]}.</p></section>}

      <section className="panel">
        <h2>Yields on file</h2>
        <p className="soft">From official_yields.csv. A figure needs a named source before any model may use it.</p>
        <div className="scroll"><table>
          <thead><tr><th>Year</th><th className="n">On file</th>{hasCheck && <th className="n">USDA state figure</th>}<th>Source on file</th></tr></thead>
          <tbody>{mine.map((y) => {
            const n = check(y.year);
            return <tr key={y.year}><td>{y.year}</td><td className="n">{y.value}</td>
              {hasCheck && <td className="n">{n ? <a href={n.url}>{n.value}</a> : ""}</td>}<td>{y.source || "None"}</td></tr>;
          })}</tbody>
        </table></div>
      </section>
    </>
  );
}
