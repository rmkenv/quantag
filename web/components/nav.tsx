"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";

export function Nav() {
  const path = usePathname();
  const link = (href: string, text: string) => (
    <Link href={href} aria-current={path === href ? "page" : undefined}>{text}</Link>
  );
  return (
    <nav className="bar">
      <div className="wrap">
        <Link href="/" className="brand">QuantAg</Link>
        {link("/", "Regions")}
        {link("/evidence", "Evidence")}
        {link("/markets", "Markets and news")}
        {link("/data-health", "Data health")}
      </div>
    </nav>
  );
}
