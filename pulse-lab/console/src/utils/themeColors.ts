/**
 * Read a CSS custom property value from the document root.
 * Falls back to the provided default when running outside a browser
 * or when the variable is unset.
 */
export function getCssVar(name: string, fallback = ""): string {
  if (typeof document === "undefined") return fallback;
  const val = getComputedStyle(document.documentElement)
    .getPropertyValue(name)
    .trim();
  return val || fallback;
}
