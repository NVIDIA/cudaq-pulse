import { useState, useEffect } from "react";

/**
 * Returns whether the page is currently visible (not hidden/minimized).
 * Updates on document visibilitychange. Use to pause timers/animations when tab is hidden.
 */
export function usePageVisible(): boolean {
  const [visible, setVisible] = useState(
    typeof document !== "undefined" ? !document.hidden : true
  );
  useEffect(() => {
    const handler = () => setVisible(!document.hidden);
    document.addEventListener("visibilitychange", handler);
    return () => document.removeEventListener("visibilitychange", handler);
  }, []);
  return visible;
}
