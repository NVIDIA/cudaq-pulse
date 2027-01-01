import { useRef, useState, useEffect, useCallback } from "react";

interface CanvasDimensions {
  width: number;
  height: number;
}

/**
 * ResizeObserver-based hook for canvas components. Tracks container size
 * and only reallocates the canvas buffer when dimensions actually change.
 */
export function useCanvasResize() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [dimensions, setDimensions] = useState<CanvasDimensions>({ width: 0, height: 0 });

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const observer = new ResizeObserver((entries) => {
      const rect = entries[0]?.contentRect;
      if (!rect) return;
      const w = Math.round(rect.width);
      const h = Math.round(rect.height);
      setDimensions((prev) => {
        if (prev.width === w && prev.height === h) return prev;
        return { width: w, height: h };
      });
    });

    observer.observe(canvas);
    return () => observer.disconnect();
  }, []);

  /**
   * Prepare a canvas for drawing: set buffer size for current DPR,
   * apply DPR scaling, and return the 2D context.
   * Returns null if the canvas isn't mounted or has zero dimensions.
   */
  const prepareCanvas = useCallback((): CanvasRenderingContext2D | null => {
    const canvas = canvasRef.current;
    if (!canvas || dimensions.width === 0 || dimensions.height === 0) return null;

    const ctx = canvas.getContext("2d");
    if (!ctx) return null;

    const dpr = window.devicePixelRatio || 1;
    const bufferW = Math.round(dimensions.width * dpr);
    const bufferH = Math.round(dimensions.height * dpr);

    if (canvas.width !== bufferW || canvas.height !== bufferH) {
      canvas.width = bufferW;
      canvas.height = bufferH;
    }

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return ctx;
  }, [dimensions]);

  return { canvasRef, dimensions, prepareCanvas };
}
