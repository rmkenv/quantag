/** Published state yields, bu/ac, used only to check official_yields.csv. */
const N = "https://nass.usda.gov/Statistics_by_State";
export const PUBLISHED = [
  { commodity: "corn", region: "iowa_us", year: 2021, value: 204, url: `${N}/Iowa/Publications/Rankings/IA-Rankings-2024.pdf` },
  { commodity: "corn", region: "iowa_us", year: 2022, value: 200, url: `${N}/Iowa/Publications/County_Estimates/2023/IA-CtyEst-Corn-02-23.pdf` },
  { commodity: "corn", region: "iowa_us", year: 2023, value: 201, url: `${N}/Iowa/Publications/County_Estimates/2024/IA-CtyEst-Corn-02-24.pdf` },
  { commodity: "corn", region: "iowa_us", year: 2024, value: 211, url: "https://iowaagriculture.gov/news/strong-prod-strong-market-demand" },
  { commodity: "corn", region: "illinois_us", year: 2022, value: 214, url: "https://farmdoc.illinois.edu/?p=36589" },
  { commodity: "corn", region: "illinois_us", year: 2023, value: 206, url: "https://data.nass.usda.gov/Statistics_by_State/Illinois/Publications/County_Estimates/2024/20240223-2023-IL-Corn-County-Yield-Map.pdf" },
  { commodity: "corn", region: "illinois_us", year: 2024, value: 217, url: "https://data.nass.usda.gov/Statistics_by_State/Illinois/Publications/County_Estimates/2025/20250506-IL-Corn-County-Yield-Map-2024.pdf" },
  { commodity: "wheat", region: "kansas_us", year: 2022, value: 37, url: "https://data.nass.usda.gov/Statistics_by_State/Kansas/Publications/Crops_Releases/Small_Grain_Acreage_Production/KS-smgrn2309.pdf" },
  { commodity: "wheat", region: "kansas_us", year: 2023, value: 35, url: "https://data.nass.usda.gov/Statistics_by_State/Kansas/Publications/Crops_Releases/Small_Grain_Acreage_Production/KS-smgrn2309.pdf" },
  { commodity: "wheat", region: "kansas_us", year: 2024, value: 43, url: `${N}/Kansas/Publications/Cooperative_Projects/KS-wheat-history-24.pdf` },
  { commodity: "wheat", region: "kansas_us", year: 2025, value: 51, url: `${N}/Kansas/Publications/Cooperative_Projects/KS-wheat-history-25.pdf` },
];
