"use client";
import { useState } from "react";
import { day, f2, perDay } from "@/lib/format";
import { monthOf, type Composite, type PastMonth } from "@/lib/model";
import { MONTHS } from "@/lib/regions";
import { useWidth } from "./use-width";

const M = { l: 40, r: 16, t: 14, b: 28 };
/** Keeps the first mark clear of the axis labels. */
const PAD = 18;

/** Beside the point, but never past either edge of the chart. */
const tipLeft = (px: number, width: number, tip: number) =>
  Math.max(0, Math.min(width - tip, px > width / 2 ? px - tip - 12 : px + 12));

interface Props { composites: Composite[]; past: PastMonth[]; months: number[]; seasonYear: number }

/** Months since the season began, so seasons crossing New Year line up. */
function position({ date, group }: Composite, months: number[]) {
  // Current windows sit at their midpoint, like the monthly means of past seasons
  const d = new Date(Date.parse(date) + (group === "current" ? 8 * 86_400_000 : 0));
  const days = new Date(Date.UTC(d.getUTCFullYear(), d.getUTCMonth() + 1, 0)).getUTCDate();
  return months.indexOf(d.getUTCMonth() + 1) + (d.getUTCDate() - 1) / days;
}

export function SeasonChart({ composites, past, months, seasonYear }: Props) {
  const { ref, width } = useWidth();
  const [at, setAt] = useState<number | null>(null);
  const H = 340, iw = width - M.l - M.r, ih = H - M.t - M.b;
  const x = (p: number) => M.l + PAD + (p / months.length) * (iw - PAD);
  const y = (v: number) => M.t + (1 - v / 0.9) * ih;

  const now = composites.map((c) => ({ ...c, p: position(c, months) })).filter((c) => c.p >= 0);
  const groupNow = now.at(-1)?.group ?? "current";
  const seasons = [...new Set(past.map((p) => p.season))].filter((s) => s !== seasonYear).sort();
  const lines = seasons.flatMap((season) => [true, false].map((like) => ({
    season, like,
    pts: past.filter((p) => p.season === season && (p.group === groupNow) === like)
      .map((p) => ({ p: months.indexOf(p.month) + 0.5, v: p.ndvi })).sort((a, b) => a.p - b.p),
  }))).filter((l) => l.pts.length);

  const path = (pts: { p: number; v: number }[]) => pts.map((q, i) => `${i ? "L" : "M"}${x(q.p).toFixed(1)},${y(q.v).toFixed(1)}`).join("");
  const tip = at === null ? null : now[at];
  const tipMonth = tip ? monthOf(tip.date, tip.group).month : null;
  const likeNow = past.filter((p) => p.month === tipMonth && p.group === groupNow && p.season !== seasonYear);

  const move = (clientX: number, box: DOMRect) => {
    if (!now.length) return;
    const px = clientX - box.left;
    setAt(now.reduce((best, c, i) => (Math.abs(x(c.p) - px) < Math.abs(x(now[best].p) - px) ? i : best), 0));
  };

  return (
    <>
      <div className="legend">
        <span><i style={{ borderColor: "var(--veg)" }} />Season from {seasonYear}{now.some((c) => c.se !== null) && ", with 95% range"}</span>
        {now.some((c) => c.provisional) && <span>Hollow point: provisional</span>}
        {lines.some((l) => l.like) && <span><i style={{ borderColor: "var(--water)" }} />Comparable past seasons</span>}
        {lines.some((l) => !l.like) && <span><i style={{ borderColor: "var(--muted)" }} />Not comparable: {groupNow === "current" ? "older method" : "before the 2022 offset"}</span>}
      </div>
      <div className="chart" ref={ref}>
        <svg
          height={H} viewBox={`0 0 ${width} ${H}`} role="img" tabIndex={0}
          aria-label={`NDVI by month for the season from ${seasonYear}, with past seasons. Arrow keys step through composites. Values are in the table below.`}
          onPointerMove={(e) => move(e.clientX, e.currentTarget.getBoundingClientRect())}
          onPointerLeave={() => setAt(null)} onFocus={() => setAt(now.length - 1)} onBlur={() => setAt(null)}
          onKeyDown={(e) => {
            const step = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
            if (step) { e.preventDefault(); setAt((i) => Math.max(0, Math.min(now.length - 1, (i ?? 0) + step))); }
          }}
        >
          {[0, 0.2, 0.4, 0.6, 0.8].map((v) => (
            <g key={v}>
              <line x1={M.l} x2={width - M.r} y1={y(v)} y2={y(v)} stroke={v ? "var(--line)" : "var(--axis)"} />
              <text x={M.l - 8} y={y(v) + 4} textAnchor="end">{v.toFixed(1)}</text>
            </g>
          ))}
          {months.map((m, i) => <text key={m} x={x(i + 0.5)} y={H - 8} textAnchor="middle">{MONTHS[m - 1]}</text>)}
          {lines.sort((a, b) => +a.like - +b.like).map((l) => (
            <g key={`${l.season}${l.like}`} stroke={l.like ? "var(--water)" : "var(--muted)"} fill={l.like ? "var(--water)" : "var(--muted)"}>
              <path d={path(l.pts)} fill="none" strokeWidth={1.5} strokeOpacity={l.like ? 1 : 0.75} />
              {l.pts.length === 1 && <circle cx={x(l.pts[0].p)} cy={y(l.pts[0].v)} r={3} stroke="none" />}
            </g>
          ))}
          {tip && <line x1={x(tip.p)} x2={x(tip.p)} y1={M.t} y2={H - M.b} stroke="var(--axis)" />}
          {now.filter((c) => c.se !== null).map((c) => (
            <line key={c.date} x1={x(c.p)} x2={x(c.p)} y1={y(c.ndvi - 2 * c.se!)} y2={y(c.ndvi + 2 * c.se!)} stroke="var(--veg)" strokeOpacity={0.45} strokeWidth={2} />
          ))}
          <path d={path(now.map((c) => ({ p: c.p, v: c.ndvi })))} fill="none" stroke="var(--veg)" strokeWidth={3} strokeLinejoin="round" />
          {now.map((c, i) => <circle key={c.date} cx={x(c.p)} cy={y(c.ndvi)} r={i === at ? 6.5 : 4.5} fill={c.provisional ? "var(--surface)" : "var(--veg)"} stroke={c.provisional ? "var(--veg)" : "var(--surface)"} strokeWidth={2} />)}
        </svg>
        {tip && (
          <div className="tip" style={{ top: M.t, width: 236, left: tipLeft(x(tip.p), width, 236) }}>
            <b>NDVI {f2(tip.ndvi)}</b>{tip.se !== null && ` ± ${f2(tip.se)}`}<br />
            16 days from {day(tip.date)}{tip.provisional && ", provisional"}<br />
            {perDay(tip.velocity)} a day
            {likeNow.length > 0 && <div>
              {MONTHS[tipMonth! - 1]} in {likeNow.length} past {likeNow.length === 1 ? "season" : "seasons"}:{" "}
              {f2(Math.min(...likeNow.map((p) => p.ndvi)))} to {f2(Math.max(...likeNow.map((p) => p.ndvi)))}
            </div>}
          </div>
        )}
      </div>
    </>
  );
}

/** Change per day. Separate axis, separate chart. */
export function VelocityChart({ composites, months }: Pick<Props, "composites" | "months">) {
  const { ref, width } = useWidth();
  const [at, setAt] = useState<number | null>(null);
  const H = 170, iw = width - 52 - M.r, ih = H - 20 - M.b;
  const pts = composites.filter((c) => c.velocity !== null).map((c) => ({ ...c, v: c.velocity!, p: position(c, months) })).filter((c) => c.p >= 0);
  const top = Math.max(0.006, ...pts.map((p) => Math.abs(p.v)));
  const x = (p: number) => 52 + PAD + (p / months.length) * (iw - PAD);
  const y = (v: number) => 20 + (0.5 - v / top / 2) * ih;
  const bw = Math.min(22, (iw / months.length) * 0.4);
  const tip = at === null ? null : pts[at];
  return (
    <div className="chart" ref={ref}>
      <svg height={H} viewBox={`0 0 ${width} ${H}`} role="img" aria-label="NDVI change per day for each composite. Values are in the table below.">
        {[top, 0, -top].map((v) => (
          <g key={v}>
            <line x1={52} x2={width - M.r} y1={y(v)} y2={y(v)} stroke={v ? "var(--line)" : "var(--axis)"} />
            <text x={44} y={y(v) + 4} textAnchor="end">{v ? `${v > 0 ? "+" : "−"}${Math.abs(v).toFixed(3)}` : "0"}</text>
          </g>
        ))}
        {months.map((m, i) => <text key={m} x={x(i + 0.5)} y={H - 6} textAnchor="middle">{MONTHS[m - 1]}</text>)}
        {pts.map((c, i) => {
          const h = Math.abs(y(c.v) - y(0)), r = Math.min(4, h), s = c.v >= 0 ? -1 : 1, x0 = x(c.p) - bw / 2, x1 = x0 + bw, e = y(0) + s * h;
          return (
            <g key={c.date} onPointerEnter={() => setAt(i)} onPointerLeave={() => setAt(null)}>
              <rect x={x0 - 4} width={bw + 8} y={20} height={ih} fill="transparent" />
              <path fill={c.v >= 0 ? "var(--veg)" : "var(--water)"} opacity={at === null || at === i ? 1 : 0.5}
                d={`M${x0},${y(0)}V${e - s * r}Q${x0},${e} ${x0 + r},${e}H${x1 - r}Q${x1},${e} ${x1},${e - s * r}V${y(0)}Z`} />
            </g>
          );
        })}
      </svg>
      {tip && (
        <div className="tip" style={{ top: 0, width: 176, left: tipLeft(x(tip.p), width, 176) }}>
          <b>{perDay(tip.v)} a day</b><br />16 days from {day(tip.date)}
        </div>
      )}
    </div>
  );
}
