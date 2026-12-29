import { useState, useEffect, type RefObject } from "react";

/**
 * Ctrl+Wheel zoom for canvas elements.
 * Returns a zoom multiplier (default 1.0, range 0.4–4.0).
 */
export function useCanvasZoom(
  canvasRef: RefObject<HTMLCanvasElement | null>,
  initial = 1,
) {
  const [zoom, setZoom] = useState(initial);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const handler = (e: WheelEvent) => {
      if (e.ctrlKey || e.metaKey) {
        e.preventDefault();
        setZoom((z) => Math.max(0.4, Math.min(4, z - e.deltaY * 0.003)));
      }
    };

    canvas.addEventListener("wheel", handler, { passive: false });
    return () => canvas.removeEventListener("wheel", handler);
  }, [canvasRef]);

  return { zoom, setZoom };
}

const MONO = "'JetBrains Mono', monospace";

export function makeScaler(canvasWidth: number, canvasHeight: number, zoom: number) {
  const baseScale = Math.min(canvasWidth / 800, canvasHeight / 500);
  const scale = Math.max(0.5, baseScale * zoom);

  const s = (v: number) => v * scale;
  const si = (v: number) => Math.round(v * scale);
  const font = (size: number, weight: "bold " | "" = "") =>
    `${weight}${Math.max(8, si(size))}px ${MONO}`;

  return { scale, s, si, font };
}
