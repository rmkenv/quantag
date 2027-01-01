import type { NextConfig } from "next";

const config: NextConfig = {
  // The fallback CSVs are read at run time, so they must ship with the functions
  outputFileTracingIncludes: { "/**": ["./data/*.csv"] },
  turbopack: { root: import.meta.dirname },
};
export default config;
