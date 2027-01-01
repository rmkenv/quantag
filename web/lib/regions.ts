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
  { commodity: "corn", region: "iowa_us", crop: "Corn", place: "Iowa", start: 5, end: 9 },
  { commodity: "corn", region: "illinois_us", crop: "Corn", place: "Illinois", start: 5, end: 9 },
  { commodity: "corn", region: "indiana_us", crop: "Corn", place: "Indiana", start: 5, end: 9 },
  { commodity: "corn", region: "minnesota_us", crop: "Corn", place: "Minnesota", start: 5, end: 9 },
  { commodity: "corn", region: "nebraska_us", crop: "Corn", place: "Nebraska", start: 5, end: 9 },
  { commodity: "corn", region: "ohio_us", crop: "Corn", place: "Ohio", start: 5, end: 9 },
  { commodity: "soy", region: "iowa_us", crop: "Soy", place: "Iowa", start: 5, end: 10 },
  { commodity: "soy", region: "illinois_us", crop: "Soy", place: "Illinois", start: 5, end: 10 },
  { commodity: "soy", region: "indiana_us", crop: "Soy", place: "Indiana", start: 5, end: 10 },
  { commodity: "soy", region: "minnesota_us", crop: "Soy", place: "Minnesota", start: 5, end: 10 },
  { commodity: "soy", region: "nebraska_us", crop: "Soy", place: "Nebraska", start: 5, end: 10 },
  { commodity: "corn", region: "heilongjiang_cn", crop: "Corn", place: "Heilongjiang", start: 5, end: 9 },
  { commodity: "soy", region: "mato_grosso_br", crop: "Soy", place: "Mato Grosso", start: 10, end: 3 },
  { commodity: "corn", region: "mato_grosso_br", crop: "Second-crop corn", place: "Mato Grosso", start: 2, end: 7 },
  { commodity: "soy", region: "buenos_aires_ar", crop: "Soy", place: "Buenos Aires", start: 11, end: 4 },
  { commodity: "wheat", region: "kansas_us", crop: "Winter wheat", place: "Kansas", start: 3, end: 6 },
  { commodity: "wheat", region: "oklahoma_us", crop: "Winter wheat", place: "Oklahoma", start: 2, end: 6 },
  { commodity: "wheat", region: "colorado_us", crop: "Winter wheat", place: "Colorado", start: 3, end: 7 },
  { commodity: "wheat", region: "rostov_ru", crop: "Winter wheat", place: "Rostov", start: 3, end: 7 },
  { commodity: "wheat", region: "saskatchewan_ca", crop: "Spring wheat", place: "Saskatchewan", start: 5, end: 9 },
  { commodity: "wheat", region: "grand_est_fr", crop: "Winter wheat", place: "Grand Est", start: 3, end: 7 },
  { commodity: "sugar", region: "sao_paulo_br", crop: "Sugarcane", place: "São Paulo", start: 10, end: 4 },
  { commodity: "sugar", region: "uttar_pradesh_in", crop: "Sugarcane", place: "Uttar Pradesh", start: 2, end: 11 },
  { commodity: "cotton", region: "south_texas_us", crop: "Cotton", place: "South Texas", start: 4, end: 9 },
  { commodity: "cotton", region: "north_texas_us", crop: "Cotton", place: "North Texas", start: 5, end: 10 },
  { commodity: "cotton", region: "xinjiang_tarim_cn", crop: "Cotton", place: "Tarim Basin", start: 4, end: 9 },
  { commodity: "cotton", region: "xinjiang_north_cn", crop: "Cotton", place: "North Xinjiang", start: 5, end: 9 },
];

export const seasonMonths = (r: RegionConfig) =>
  Array.from({ length: ((r.end - r.start + 12) % 12) + 1 }, (_, i) => ((r.start - 1 + i) % 12) + 1);

export const inSeason = (r: RegionConfig, day: Date) => seasonMonths(r).includes(day.getUTCMonth() + 1);

export const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
