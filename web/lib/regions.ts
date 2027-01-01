/** Season windows. Keep in step with quantagri/quantagri_commodity_config.py. */
export interface RegionConfig {
  commodity: string;
  region: string;
  crop: string;
  place: string;
  /** First and last month of the season, 1 to 12. */
  start: number;
  end: number;
  /** Measured daily. The rest are paused until they have sourced yields. */
  active: boolean;
}

export const REGIONS: RegionConfig[] = [
  { commodity: "corn", region: "iowa_us", crop: "Corn", place: "Iowa", start: 5, end: 9, active: true },
  { commodity: "corn", region: "illinois_us", crop: "Corn", place: "Illinois", start: 5, end: 9, active: true },
  { commodity: "corn", region: "indiana_us", crop: "Corn", place: "Indiana", start: 5, end: 9, active: true },
  { commodity: "corn", region: "minnesota_us", crop: "Corn", place: "Minnesota", start: 5, end: 9, active: true },
  { commodity: "corn", region: "nebraska_us", crop: "Corn", place: "Nebraska", start: 5, end: 9, active: true },
  { commodity: "corn", region: "ohio_us", crop: "Corn", place: "Ohio", start: 5, end: 9, active: true },
  { commodity: "soy", region: "iowa_us", crop: "Soy", place: "Iowa", start: 5, end: 10, active: true },
  { commodity: "soy", region: "illinois_us", crop: "Soy", place: "Illinois", start: 5, end: 10, active: true },
  { commodity: "soy", region: "indiana_us", crop: "Soy", place: "Indiana", start: 5, end: 10, active: true },
  { commodity: "soy", region: "minnesota_us", crop: "Soy", place: "Minnesota", start: 5, end: 10, active: true },
  { commodity: "soy", region: "nebraska_us", crop: "Soy", place: "Nebraska", start: 5, end: 10, active: true },
  { commodity: "corn", region: "heilongjiang_cn", crop: "Corn", place: "Heilongjiang", start: 5, end: 9, active: false },
  { commodity: "soy", region: "mato_grosso_br", crop: "Soy", place: "Mato Grosso", start: 10, end: 3, active: true },
  { commodity: "corn", region: "mato_grosso_br", crop: "Second-crop corn", place: "Mato Grosso", start: 2, end: 7, active: true },
  { commodity: "soy", region: "buenos_aires_ar", crop: "Soy", place: "Buenos Aires", start: 11, end: 4, active: true },
  { commodity: "wheat", region: "kansas_us", crop: "Winter wheat", place: "Kansas", start: 3, end: 6, active: true },
  { commodity: "wheat", region: "oklahoma_us", crop: "Winter wheat", place: "Oklahoma", start: 2, end: 6, active: true },
  { commodity: "wheat", region: "colorado_us", crop: "Winter wheat", place: "Colorado", start: 3, end: 7, active: true },
  { commodity: "wheat", region: "rostov_ru", crop: "Winter wheat", place: "Rostov", start: 3, end: 7, active: false },
  { commodity: "wheat", region: "saskatchewan_ca", crop: "Spring wheat", place: "Saskatchewan", start: 5, end: 9, active: false },
  { commodity: "wheat", region: "grand_est_fr", crop: "Winter wheat", place: "Grand Est", start: 3, end: 7, active: false },
  { commodity: "sugar", region: "sao_paulo_br", crop: "Sugarcane", place: "São Paulo", start: 10, end: 4, active: false },
  { commodity: "sugar", region: "uttar_pradesh_in", crop: "Sugarcane", place: "Uttar Pradesh", start: 2, end: 11, active: false },
  { commodity: "cotton", region: "south_texas_us", crop: "Cotton", place: "South Texas", start: 4, end: 9, active: false },
  { commodity: "cotton", region: "north_texas_us", crop: "Cotton", place: "North Texas", start: 5, end: 10, active: false },
  { commodity: "cotton", region: "xinjiang_tarim_cn", crop: "Cotton", place: "Tarim Basin", start: 4, end: 9, active: false },
  { commodity: "cotton", region: "xinjiang_north_cn", crop: "Cotton", place: "North Xinjiang", start: 5, end: 9, active: false },
];

export const seasonMonths = (r: RegionConfig) =>
  Array.from({ length: ((r.end - r.start + 12) % 12) + 1 }, (_, i) => ((r.start - 1 + i) % 12) + 1);

export const inSeason = (r: RegionConfig, day: Date) => seasonMonths(r).includes(day.getUTCMonth() + 1);

export const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
