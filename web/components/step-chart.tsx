"use client";
import { useState } from "react";
import { f2 } from "@/lib/format";
import { useWidth } from "./use-width";

export function StepChart({ rows }: { rows: { name: string; before: number; after: number }[] }) {
  const { ref, width } = useWidth();
  const [at, setAt] = useState<number | null>(null);
  const L = 140, R = 24, rh = 34, H = rows.length * rh + 30;
  const x = (v: number) => L + (v / 0.8) * (width - L - R);
  return (
    <>
      <div className="legend">
        <span><span className="dot" style={{ background: "var(--water)", marginRight: 7 }} />Before February 2022</span>
        <span><span className="dot" style={{ marginRight: 7 }} />After</span>
      </div>
      <div className="chart" ref={ref}>
        <svg height={H} viewBox={`0 0 ${width} ${H}`} role="img" aria-label={`Mean NDVI before and after: ${rows.map((r) => `${r.name} ${f2(r.before)} to ${f2(r.after)}`).join("; ")}`}>
          {[0, 0.2, 0.4, 0.6, 0.8].map((v) => (
            <g key={v}><line x1={x(v)} x2={x(v)} y1={0} y2={H - 26} stroke={v ? "var(--line)" : "var(--axis)"} /><text x={x(v)} y={H - 8} textAnchor="middle">{v.toFixed(1)}</text></g>
          ))}
          {rows.map((r, i) => {
            const y = i * rh + rh / 2;
            return (
              <g key={r.name} onPointerEnter={() => setAt(i)} onPointerLeave={() => setAt(null)}>
                <rect x={0} y={i * rh} width={width} height={rh} fill="transparent" />
                <text x={0} y={y + 4} className="strong">{r.name}</text>
                <line x1={x(r.after)} x2={x(r.before)} y1={y} y2={y} stroke="var(--axis)" strokeWidth={2} />
                <circle cx={x(r.before)} cy={y} r={at === i ? 7 : 6} fill="var(--water)" stroke="var(--surface)" strokeWidth={2} />
                <circle cx={x(r.after)} cy={y} r={at === i ? 7 : 6} fill="var(--veg)" stroke="var(--surface)" strokeWidth={2} />
                <text x={x(r.before) + 12} y={y + 4}>{f2(r.before)}</text>
                <text x={x(r.after) - 12} y={y + 4} textAnchor="end">{f2(r.after)}</text>
              </g>
            );
          })}
        </svg>
      </div>
    </>
  );
}
