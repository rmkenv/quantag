import { getData } from "@/lib/data";

export const revalidate = 3600;

/** Newest reading, comparison and signal status for each region. */
export async function GET() {
  const { regions, asOf } = await getData();
  return Response.json({
    asOf,
    regions: regions.map((r) => ({
      commodity: r.commodity, region: r.region, asOf: r.asOf,
      seasonStart: r.seasons.at(-1)?.start ?? null,
      latest: r.seasons.at(-1)?.composites.at(-1) ?? null,
      comparison: r.comparison, signal: r.signal,
    })),
  });
}
