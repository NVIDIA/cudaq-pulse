import { useEffect, useRef } from "react";
import { usePageVisible } from "./usePageVisible";

/**
 * Runs a callback in a requestAnimationFrame loop, throttled to the given fps.
 * Automatically pauses when the page is hidden (visibilitychange).
 */
export function useAnimationLoop(callback: () => void, fps: number = 20): void {
  const visible = usePageVisible();
  const callbackRef = useRef(callback);
  callbackRef.current = callback;

  useEffect(() => {
    if (!visible) return;

    let rafId: number;
    let last = 0;
    const intervalMs = 1000 / fps;

    const loop = (now: number) => {
      rafId = requestAnimationFrame(loop);
      if (now - last < intervalMs) return;
      last = now;
      callbackRef.current();
    };
    rafId = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(rafId);
  }, [visible, fps]);
}
