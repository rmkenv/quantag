import type { Metadata } from "next";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { getMarkets, type Quote } from "@/lib/data";
import { day } from "@/lib/format";

export const revalidate = 3600;
export const metadata: Metadata = { title: "Markets and news" };

const price = (v: number) => v.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const change = (v?: number | null) => (v === null || v === undefined ? "" : `${v > 0 ? "+" : ""}${v.toFixed(2)}%`);

function Quotes({ title, rows }: { title: string; rows: Quote[] }) {
  return (
    <section className="panel">
      <h2>{title}</h2>
      {rows.length === 0 ? <p>Prices are not available right now.</p> : (
        <>
          <div className="scroll"><table>
            <thead><tr><th>Contract</th><th className="n">Price</th><th className="n">Day</th><th className="n">Week</th><th className="n">52-week range</th></tr></thead>
            <tbody>{rows.map((q) => (
              <tr key={q.ticker}>
                <td>{q.name}</td><td className="n">{price(q.price)}</td><td className="n">{change(q.dayChg)}</td>
                <td className="n">{change(q.weekChg)}</td><td className="n">{price(q.low52w)} to {price(q.high52w)}</td>
              </tr>))}
            </tbody>
          </table></div>
          <p className="soft small">Close on {day(rows.map((q) => q.lastDate).sort().at(-1)!)}, from Yahoo Finance.</p>
        </>
      )}
    </section>
  );
}

function Article({ text }: { text: string }) {
  return (
    <section className="panel prose">
      <Markdown remarkPlugins={[remarkGfm]} disallowedElements={["img"]} components={{ h1: "h2", h2: "h3", h3: "h4" }}>{text}</Markdown>
      <p className="soft small">Written by a language model. Check the linked sources before relying on it.</p>
    </section>
  );
}

export default async function Markets() {
  const { futures, etfs, newsletter, digest } = await getMarkets();
  return (
    <>
      <h1>Markets and news</h1>
      <Quotes title="Futures" rows={futures} />
      <Quotes title="Agricultural funds" rows={etfs} />
      {newsletter ? <Article text={newsletter} /> : (
        <section className="panel"><h2>Crop newsletter</h2><p>None published yet. It starts once a region has been measured with the current method.</p></section>
      )}
      {digest && <Article text={digest} />}
    </>
  );
}
