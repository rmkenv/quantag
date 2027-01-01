import Link from "next/link";

export default function NotFound() {
  return <><h1>That page does not exist</h1><p><Link href="/">See all regions</Link></p></>;
}
