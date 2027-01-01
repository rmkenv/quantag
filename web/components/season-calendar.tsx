"use client";
import Link from "next/link";
import { useState } from "react";
import { day, f2, perDay, vegColor } from "@/lib/format";
import type { Composite, Region } from "@/lib/model";
import { MONTHS } from "@/lib/regions";

const DAY = 86_400_000;

/** One row per region, the last 12 months across, one cell per 16-day composite. */
export function SeasonCalendar({ regions, end }: { regions: Region[]; end: string }) {
  const [hover, setHover] = useState<{ id: string; c: Composite; x: number } | null>(null);
  const t1 = Date.parse(end) + DAY, t0 = t1 - 365 * DAY;
  const pct = (t: number) => ((t - t0) / (t1 - t0)) * 100;

  const ticks: { x: number; label: string }[] = [];
  const d = new Date(t0);
  for (let i = 1; i <= 12; i++) {
    const t = Date.UTC(d.getUTCFullYear(), d.getUTCMonth() + i, 1);
    if (t < t1 - 15 * DAY) ticks.push({ x: pct(t), label: MONTHS[new Date(t).getUTCMonth()] });
  }

  return (
    <>
      <div className="cal">
        <div className="months">{ticks.map((t) => <span key={t.x} style={{ left: `${t.x}%` }}>{t.label}</span>)}</div>
        <div className="colhead">Newest month vs past range</div>
        {regions.map((r) => {
          const cells = r.seasons.flatMap((s) => s.composites);
          return (
            <div className="row" key={r.id}>
              <div className="name"><Link href={`/region/${r.id}`}>{r.crop}, {r.place}</Link></div>
              <div className="track">
                {cells.map((c, i) => {
                  const t = Date.parse(c.date);
                  const next = cells[i + 1] ? Date.parse(cells[i + 1].date) : Infinity;
                  const from = Math.max(t, t0), to = Math.min(t + 16 * DAY, next, t1);
                  if (to <= from) return null;
                  const show = () => setHover({ id: r.id, c, x: pct(from) });
                  return (
                    <button
                      key={c.date} type="button" className="cell"
                      aria-label={`${r.crop}, ${r.place}, ${day(c.date)}: NDVI ${f2(c.ndvi)}`}
                      style={{ left: `${pct(from)}%`, width: `calc(${pct(to) - pct(from)}% - 2px)`, background: vegColor(c.ndvi) }}
                      onPointerEnter={show} onPointerLeave={() => setHover(null)} onFocus={show} onBlur={() => setHover(null)}
                    />
                  );
                })}
                {hover?.id === r.id && (
                  <div className="tip" style={{ bottom: "calc(100% + 6px)", ...(hover.x > 60 ? { right: `${100 - hover.x}%` } : { left: `${hover.x}%` }) }}>
                    <b>NDVI {f2(hover.c.ndvi)}</b>{hover.c.provisional && ", provisional"}<br />
                    16 days from {day(hover.c.date)}<br />
                    {perDay(hover.c.velocity)} a day
                  </div>
                )}
              </div>
              <div className="read"><Reading region={r} /></div>
            </div>
          );
        })}
      </div>
      <div className="key">
        <span>NDVI 0</span>
        <span className="ramp" style={{ background: `linear-gradient(90deg, ${vegColor(0)}, ${vegColor(0.8)})` }} />
        <span>0.8, dense canopy</span>
        <span>Gaps are out of season or had no run</span>
      </div>
    </>
  );
}

function Reading({ region }: { region: Region }) {
  const last = region.seasons.at(-1)?.composites.at(-1);
  if (!last) return <span className="soft">No data yet</span>;
  const c = region.comparison;
  if (!c) return <><b>{f2(last.ndvi)}</b> <span className="soft">nothing to compare</span></>;
  return <><b>{f2(c.value)}</b> {c.verdict} range, {c.seasons} {c.seasons === 1 ? "season" : "seasons"}</>;
}
