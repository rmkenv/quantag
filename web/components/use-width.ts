"use client";
import { useEffect, useRef, useState } from "react";

/** Draw at the real width so chart text never scales with the page. */
export function useWidth(initial = 1024) {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(initial);
  useEffect(() => {
    if (!ref.current) return;
    const o = new ResizeObserver(([e]) => setWidth(Math.max(280, e.contentRect.width)));
    o.observe(ref.current);
    return () => o.disconnect();
  }, []);
  return { ref, width };
}
