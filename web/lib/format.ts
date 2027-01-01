import { MONTHS } from "./regions.ts";

export const day = (iso: string) => `${+iso.slice(8, 10)} ${MONTHS[+iso.slice(5, 7) - 1]} ${iso.slice(0, 4)}`;
export const f2 = (n: number) => n.toFixed(2);
export const perDay = (n: number | null) => (n === null ? "none" : `${n > 0 ? "+" : n < 0 ? "−" : ""}${Math.abs(n).toFixed(4)}`);

/** False-colour infrared: bare ground is pale, dense canopy is deep magenta. */
const LOW = [246, 222, 232], HIGH = [122, 6, 62];
export function vegColor(ndvi: number) {
  const t = Math.max(0, Math.min(1, ndvi / 0.8));
  return `rgb(${LOW.map((l, i) => Math.round(l + (HIGH[i] - l) * t)).join(" ")})`;
}
