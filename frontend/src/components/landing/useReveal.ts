import { useEffect, useRef, useState } from "react";

/** True once the element has scrolled into view, for a one-time entrance animation (#151). Starts visible where
 * IntersectionObserver is missing (tests, old browsers), so nothing is ever left hidden. */
export function useReveal<T extends Element>() {
  const ref = useRef<T | null>(null);
  const [shown, setShown] = useState(() => typeof IntersectionObserver === "undefined");

  useEffect(() => {
    const element = ref.current;
    if (!element || shown) return;
    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((entry) => entry.isIntersecting)) {
          setShown(true);
          observer.disconnect();
        }
      },
      { rootMargin: "0px 0px -10% 0px" }
    );
    observer.observe(element);
    return () => observer.disconnect();
  }, [shown]);

  return { ref, shown };
}
