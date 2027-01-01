import type { Metadata } from "next";
import "@fontsource-variable/archivo/standard.css";
import "./globals.css";
import { Nav } from "@/components/nav";
import { getData } from "@/lib/data";

export const metadata: Metadata = {
  title: { default: "QuantAg crop monitor", template: "%s, QuantAg" },
  description: "Sentinel-2 vegetation for crop regions in the US, Brazil and Argentina, with the checks that decide whether it can be traded on.",
};

export default async function Layout({ children }: { children: React.ReactNode }) {
  const { asOf, bundled } = await getData();
  return (
    <html lang="en">
      <body>
        <Nav />
        <main className="wrap">{children}</main>
        <footer className="wrap small soft">
          <p>
            Latest pipeline run {asOf}. {bundled && "GitHub could not be reached, so some figures come from a stored copy. "}
            Imagery: Copernicus Sentinel-2, through Microsoft Planetary Computer. Not investment advice.
          </p>
        </footer>
      </body>
    </html>
  );
}
