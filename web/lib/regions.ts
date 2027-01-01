/** Season windows. Keep in step with quantagri/quantagri_commodity_config.py. */
export interface RegionConfig {
  commodity: string;
  region: string;
  crop: string;
  place: string;
  /** First and last month of the season, 1 to 12. */
  start: number;
  end: number;
}

export const REGIONS: RegionConfig[] = [
  { commodity: "soy", region: "mato_grosso_br", crop: "Soy", place: "Mato Grosso", start: 10, end: 3 },
  { commodity: "wheat", region: "kansas_us", crop: "Wheat", place: "Kansas", start: 3, end: 6 },
  { commodity: "wheat", region: "rostov_ru", crop: "Wheat", place: "Rostov", start: 3, end: 7 },
  { commodity: "corn", region: "iowa_us", crop: "Corn", place: "Iowa", start: 5, end: 9 },
  { commodity: "corn", region: "illinois_us", crop: "Corn", place: "Illinois", start: 5, end: 9 },
  { commodity: "soy", region: "illinois_us", crop: "Soy", place: "Illinois", start: 5, end: 10 },
  { commodity: "cotton", region: "south_texas_us", crop: "Cotton", place: "South Texas", start: 4, end: 9 },
  { commodity: "cotton", region: "north_texas_us", crop: "Cotton", place: "North Texas", start: 5, end: 10 },
  { commodity: "cotton", region: "xinjiang_tarim_cn", crop: "Cotton", place: "Tarim Basin", start: 4, end: 9 },
  { commodity: "cotton", region: "xinjiang_north_cn", crop: "Cotton", place: "North Xinjiang", start: 5, end: 9 },
];

export const seasonMonths = (r: RegionConfig) =>
  Array.from({ length: ((r.end - r.start + 12) % 12) + 1 }, (_, i) => ((r.start - 1 + i) % 12) + 1);

export const inSeason = (r: RegionConfig, day: Date) => seasonMonths(r).includes(day.getUTCMonth() + 1);

export const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
