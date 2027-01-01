import type { Metadata } from "next";
import Link from "next/link";
import { getAlpha, getData, getEvidence, type Score } from "@/lib/data";

export const revalidate = 3600;
export const metadata: Metadata = { title: "Evidence" };

const pct = (v: number | null | undefined, digits = 0) => (v === null || v === undefined ? "" : `${(v * 100).toFixed(digits)}%`);
const CROP: Record<string, string> = { corn: "Corn", soy: "Soybeans", wheat: "Wheat" };
const TESTS: Record<string, string> = { A: "Weekly change in USDA crop ratings", B: "USDA's first yield forecast, in May", C: "Share of acres abandoned" };
const STRATEGY: Record<string, string> = { "perfect foresight": "Knowing the final yield", "NDVI and weather": "Model, NDVI and weather", "weather only": "Model, weather only" };

export default async function Evidence() {
  const [{ scores, backtests }, { regions }, alpha] = await Promise.all([getEvidence(), getData(), getAlpha()]);
  const find = (c: string, r: string, m: string): Score | undefined => scores.find((s) => s.commodity === c && s.region === r && s.model === m);
  const places = regions.filter((r) => scores.some((s) => s.commodity === r.commodity && s.region === r.region));
  const tested = places.filter((r) => find(r.commodity, r.region, "both")?.skill != null);
  const rivals = tested.filter((r) => find(r.commodity, r.region, "both")?.vsNext != null);
  const beat = rivals.filter((r) => (find(r.commodity, r.region, "both")?.vsNext ?? -1) > 0);

  return (
    <>
      <h1>Can it predict yield, and would that pay?</h1>
      <p className="lead">
        {tested.length ? `The model beats USDA's next forecast in ${beat.length} of the ${rivals.length} regions where there is one to compare.` : "Too few seasons have been measured to test the model yet."}
      </p>

      {places.length > 0 && (
        <section className="panel">
          <h2>Yield error removed, by what the model is given</h2>
          <p className="soft">Each year is predicted without using it. 0% is no better than the yield trend, and below 0% is worse. The model sees a few weeks more than USDA did that month, so the next report is the fair comparison.</p>
          <div className="scroll"><table>
            <thead><tr><th>Region</th><th className="n">Seasons</th><th className="n">NDVI</th><th className="n">Weather</th><th className="n">Both</th><th className="n">Chance of a fluke</th><th className="n">Both, against USDA that month</th><th className="n">Against USDA&apos;s next report</th><th className="n">Weather since 2000</th></tr></thead>
            <tbody>{places.map((r) => {
              const both = find(r.commodity, r.region, "both");
              return (
                <tr key={r.id}>
                  <td><Link href={`/region/${r.id}`}>{r.crop}, {r.place}</Link></td>
                  <td className="n">{both?.seasons ?? ""}</td>
                  <td className="n">{pct(find(r.commodity, r.region, "ndvi")?.skill)}</td>
                  <td className="n">{pct(find(r.commodity, r.region, "weather")?.skill)}</td>
                  <td className="n"><b>{pct(both?.skill)}</b></td>
                  <td className="n">{pct(both?.p, 1)}</td>
                  <td className="n">{pct(both?.vsUsda)}</td>
                  <td className="n"><b>{pct(both?.vsNext)}</b></td>
                  <td className="n">{pct(find(r.commodity, r.region, "weather since 2000")?.skill)}</td>
                </tr>);
            })}</tbody>
          </table></div>
        </section>
      )}

      {backtests.length > 0 && (
        <section className="panel">
          <h2>One futures trade a year, after costs</h2>
          <p className="soft">
            Trades the gap to USDA&apos;s September forecast from mid-September to mid-October, over the October report. Each year&apos;s model knows
            earlier years only. The first line for each crop uses the final yield, which nobody had: it is the most any forecast could earn this way.
          </p>
          <div className="scroll"><table>
            <thead><tr><th>Crop</th><th>Traded on</th><th className="n">Years</th><th className="n">Trades</th><th className="n">Won</th><th className="n">Average return</th><th className="n">Worst</th><th className="n">Chance of a fluke</th></tr></thead>
            <tbody>{backtests.map((b) => (
              <tr key={b.strategy + b.commodity}>
                <td>{CROP[b.commodity]}</td><td>{STRATEGY[b.strategy] ?? b.strategy}</td>
                <td className="n">{b.first} to {b.last}</td><td className="n">{b.trades}</td><td className="n">{pct(b.won)}</td>
                <td className="n">{pct(b.mean, 1)}</td><td className="n">{pct(b.worst, 1)}</td><td className="n">{pct(b.p)}</td>
              </tr>))}</tbody>
          </table></div>
          <p className="soft small">Fewer than about 20 trades cannot show much either way. Not investment advice.</p>
        </section>
      )}

      {alpha && (
        <section className="panel">
          <h2>{Object.values(alpha).some((t) => t.passed) ? "Wheat: satellite data adds information USDA has not published yet" : "Wheat: satellite data adds nothing USDA has not already said"}</h2>
          <p className="soft">
            Tests whether NDVI predicts what USDA will publish next about Plains winter wheat better than weather and its last crop rating do.
            The <a href="https://github.com/rmkenv/quantag/blob/main/alpha/PREREGISTRATION.md">rules</a> were fixed before the data was measured.
          </p>
          <div className="scroll"><table>
            <thead><tr><th>Predicting</th><th className="n">Years</th><th className="n">Error removed by NDVI</th><th className="n">Needed</th><th className="n">Chance of a fluke</th><th>Passed</th></tr></thead>
            <tbody>{Object.entries(alpha).map(([k, t]) => (
              <tr key={k}><td>{TESTS[k] ?? k}</td><td className="n">{t.years}</td><td className="n">{pct(t.ndvi_gain, 1)}</td><td className="n">{pct(t.needed)}</td><td className="n">{pct(t.p_holm)}</td><td>{t.passed ? "Yes" : "No"}</td></tr>))}
            </tbody>
          </table></div>
          <p><a href="https://github.com/rmkenv/quantag/blob/main/alpha/RESULTS.md">What the result means</a></p>
        </section>
      )}
    </>
  );
}
