import { useState, useEffect, useRef, useCallback, memo } from "react";
import Panel from "../common/Panel";
import { usePageVisible } from "../../hooks/usePageVisible";
import LearnButton from "../common/LearnButton";
import { EXP_FLUORESCENCE } from "../../data/experimentData";
import type { FluorescenceSite } from "../../data/experimentData";
import { getCssVar } from "../../utils/themeColors";

interface LiveSite extends FluorescenceSite {
  prevBrightness: number;
}

const FluorescenceImaging = () => {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const animationRef = useRef<number>();
  const lastFrameTimeRef = useRef(Date.now());
  const frameCountRef = useRef(0);
  const fpsRef = useRef(0);
  const sitesRef = useRef<LiveSite[]>([]);
  const canvasSizeRef = useRef({ width: 0, height: 0 });
  const histogramRef = useRef(EXP_FLUORESCENCE.histogram.map((h) => ({ ...h })));

  const [isStreaming, setIsStreaming] = useState(true);
  const [threshold, setThreshold] = useState(0.4);
  const [showGrid, setShowGrid] = useState(true);
  const [displayFps, setDisplayFps] = useState(0);
  const [displayFrameCount, setDisplayFrameCount] = useState(0);
  const [occupiedCount, setOccupiedCount] = useState(0);
  const [brightCount, setBrightCount] = useState(0);
  const [totalSites, setTotalSites] = useState(0);
  const [histogramBars, setHistogramBars] = useState(
    EXP_FLUORESCENCE.histogram.map((h) => h.count),
  );
  const visible = usePageVisible();

  const gridSize = Math.ceil(Math.sqrt(EXP_FLUORESCENCE.sites.length));

  const initializeSites = useCallback(() => {
    sitesRef.current = EXP_FLUORESCENCE.sites.map((s) => ({
      ...s,
      prevBrightness: s.brightness,
    }));
  }, []);

  useEffect(() => {
    initializeSites();
  }, [initializeSites]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const resize = () => {
      const dpr = window.devicePixelRatio || 1;
      const rect = canvas.getBoundingClientRect();
      if (
        canvasSizeRef.current.width !== rect.width ||
        canvasSizeRef.current.height !== rect.height
      ) {
        canvas.width = rect.width * dpr;
        canvas.height = rect.height * dpr;
        canvasSizeRef.current = { width: rect.width, height: rect.height };
      }
    };

    resize();
    window.addEventListener("resize", resize);
    return () => window.removeEventListener("resize", resize);
  }, []);

  // Measurement shot simulation at ~500ms intervals
  useEffect(() => {
    if (!isStreaming || !visible) return;

    const interval = setInterval(() => {
      const sites = sitesRef.current;
      for (let i = 0; i < sites.length; i++) {
        const site = sites[i];
        if (site.occupied) {
          if (Math.random() < 0.02) {
            site.occupied = false;
            site.state = 0;
            site.prevBrightness = site.brightness;
            site.brightness = 0.01 + Math.random() * 0.01;
            continue;
          }
          site.state = Math.random() > 0.5 ? 1 : 0;
          site.prevBrightness = site.brightness;
          site.brightness =
            site.state === 1
              ? 0.7 + Math.random() * 0.2
              : 0.02 + Math.random() * 0.03;
        } else {
          if (Math.random() < 0.01) {
            site.occupied = true;
            site.state = 1;
            site.prevBrightness = site.brightness;
            site.brightness = 0.7 + Math.random() * 0.2;
            continue;
          }
          site.prevBrightness = site.brightness;
          site.brightness = 0.01 + Math.random() * 0.01;
        }
      }

      // Jitter the histogram
      const hist = histogramRef.current;
      for (let i = 0; i < hist.length; i++) {
        hist[i].count = Math.max(
          0,
          hist[i].count + (Math.random() - 0.5) * 4,
        );
      }
    }, 500);

    return () => clearInterval(interval);
  }, [isStreaming, visible]);

  // Canvas draw loop via requestAnimationFrame
  useEffect(() => {
    if (!isStreaming) {
      if (animationRef.current) cancelAnimationFrame(animationRef.current);
      return;
    }

    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const render = () => {
      const dpr = window.devicePixelRatio || 1;
      const { width, height } = canvasSizeRef.current;

      if (width === 0 || height === 0) {
        animationRef.current = requestAnimationFrame(render);
        return;
      }

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      ctx.fillStyle = getCssVar("--bg", "#050508");
      ctx.fillRect(0, 0, width, height);

      const cellW = width / (gridSize + 1);
      const cellH = height / (gridSize + 1);
      const sites = sitesRef.current;
      const threshVal = threshold;

      for (let i = 0; i < sites.length; i++) {
        const site = sites[i];
        const cx = (site.x + 0.75) * cellW;
        const cy = (site.y + 0.75) * cellH;

        if (site.brightness > threshVal) {
          const radius = cellW * 0.3;
          const gradient = ctx.createRadialGradient(
            cx,
            cy,
            0,
            cx,
            cy,
            radius,
          );
          const g = Math.min(255, Math.round(site.brightness * 255));
          gradient.addColorStop(
            0,
            `rgba(${g}, ${Math.round(g * 0.9)}, ${Math.round(g * 0.3)}, 1)`,
          );
          gradient.addColorStop(
            0.5,
            `rgba(${g}, ${Math.round(g * 0.7)}, 0, 0.4)`,
          );
          gradient.addColorStop(1, "rgba(0, 0, 0, 0)");
          ctx.fillStyle = gradient;
          ctx.fillRect(cx - radius, cy - radius, radius * 2, radius * 2);

          if (site.brightness > 0.6) {
            ctx.shadowColor = `rgba(${g}, ${Math.round(g * 0.8)}, 0, 0.4)`;
            ctx.shadowBlur = 10;
            ctx.fillStyle = `rgba(${g}, ${Math.round(g * 0.9)}, ${Math.round(g * 0.3)}, 0.25)`;
            ctx.beginPath();
            ctx.arc(cx, cy, radius * 0.4, 0, Math.PI * 2);
            ctx.fill();
            ctx.shadowBlur = 0;
          }
        } else if (site.occupied) {
          const radius = cellW * 0.15;
          ctx.fillStyle = `rgba(40, 40, 60, 0.3)`;
          ctx.beginPath();
          ctx.arc(cx, cy, radius, 0, Math.PI * 2);
          ctx.fill();
        }

        if (showGrid) {
          ctx.strokeStyle = site.occupied
            ? "rgba(100, 200, 100, 0.3)"
            : "rgba(200, 50, 50, 0.3)";
          ctx.lineWidth = 1;
          ctx.strokeRect(
            cx - cellW * 0.35,
            cy - cellH * 0.35,
            cellW * 0.7,
            cellH * 0.7,
          );
        }
      }

      // Site index labels
      ctx.fillStyle = "rgba(255,255,255,0.4)";
      ctx.font = "9px monospace";
      ctx.textAlign = "center";
      for (let i = 0; i < sites.length; i++) {
        const site = sites[i];
        const cx = (site.x + 0.75) * cellW;
        const cy = (site.y + 0.75) * cellH + cellH * 0.45;
        ctx.fillText(`${i}`, cx, cy);
      }

      // Frame info overlay
      ctx.textAlign = "left";
      ctx.fillStyle = "#76b900";
      ctx.font = "bold 11px monospace";
      ctx.fillText(`Frame: ${frameCountRef.current}`, 10, 18);
      ctx.fillText(`FPS: ${fpsRef.current.toFixed(1)}`, 10, 34);

      // Scale bar
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(width - 65, height - 18, 50, 2);
      ctx.font = "10px monospace";
      ctx.fillStyle = "rgba(255, 255, 255, 0.8)";
      ctx.fillText("5 µm", width - 62, height - 6);

      // Frame bookkeeping
      frameCountRef.current += 1;
      const now = Date.now();
      const deltaMs = now - lastFrameTimeRef.current;
      if (deltaMs > 0) {
        fpsRef.current = fpsRef.current * 0.95 + (1000 / deltaMs) * 0.05;
      }
      lastFrameTimeRef.current = now;

      // Periodic React-state sync (every 10 frames to avoid churn)
      if (frameCountRef.current % 10 === 0) {
        const occ = sites.filter((s) => s.occupied).length;
        const brt = sites.filter((s) => s.brightness > threshVal).length;
        setOccupiedCount(occ);
        setBrightCount(brt);
        setTotalSites(sites.length);
        setDisplayFps(fpsRef.current);
        setDisplayFrameCount(frameCountRef.current);
        setHistogramBars(histogramRef.current.map((h) => h.count));
      }

      animationRef.current = requestAnimationFrame(render);
    };

    animationRef.current = requestAnimationFrame(render);
    return () => {
      if (animationRef.current) cancelAnimationFrame(animationRef.current);
    };
  }, [isStreaming, threshold, showGrid, gridSize]);

  const loadingPct =
    totalSites > 0 ? ((occupiedCount / totalSites) * 100).toFixed(1) : "0.0";

  return (
    <Panel title="Fluorescence Imaging" synthetic actions={<LearnButton topic="neutral_atom" />}>
      <div className="flex flex-col lg:flex-row gap-4">
        <div className="flex-1">
          <canvas
            ref={canvasRef}
            aria-label="Neutral atom fluorescence image"
            className="w-full rounded border border-[var(--border)]"
            style={{ height: "300px", background: "var(--bg)" }}
          />
          <div className="mt-3 flex gap-4 text-xs">
            <div className="flex items-center gap-2">
              <span className="w-3 h-3 rounded-full bg-amber-400" />
              <span className="text-[var(--muted)]">Bright (|1⟩):</span>
              <span className="font-mono text-[var(--text)]">{brightCount}</span>
            </div>
            <div className="flex items-center gap-2">
              <span className="w-3 h-3 rounded-full bg-green-400" />
              <span className="text-[var(--muted)]">Occupied:</span>
              <span className="font-mono text-[var(--text)]">
                {occupiedCount}/{totalSites}
              </span>
            </div>
            <div className="flex items-center gap-2">
              <span className="text-[var(--muted)]">Loading:</span>
              <span className="font-mono text-[var(--accent)]">
                {loadingPct}%
              </span>
            </div>
          </div>
        </div>

        <div className="w-full lg:w-48 space-y-3 text-xs">
          {/* Stream control */}
          <button
            onClick={() => setIsStreaming(!isStreaming)}
            className={`w-full px-3 py-2 rounded font-semibold ${
              isStreaming
                ? "bg-red-500/20 text-red-400 border border-red-500/50"
                : "bg-[var(--accent)] text-black"
            }`}
          >
            {isStreaming ? "⏹ Stop" : "▶ Start"} Acquisition
          </button>

          {/* Live stats */}
          <div className="rounded-md border border-[var(--border)] p-2 space-y-1">
            <div className="text-[10px] text-[var(--muted)] uppercase">
              Statistics
            </div>
            <div className="flex justify-between">
              <span className="text-[var(--muted)]">Frame</span>
              <span className="font-mono">{displayFrameCount}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-[var(--muted)]">FPS</span>
              <span className="font-mono">{displayFps.toFixed(1)}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-[var(--muted)]">Sites</span>
              <span className="font-mono">{totalSites}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-[var(--muted)]">Occupied</span>
              <span className="font-mono text-green-400">
                {occupiedCount}/{totalSites}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-[var(--muted)]">Bright (|1⟩)</span>
              <span className="font-mono text-amber-400">{brightCount}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-[var(--muted)]">Loading</span>
              <span className="font-mono">{loadingPct}%</span>
            </div>
          </div>

          {/* Threshold slider */}
          <div>
            <label className="text-[10px] text-[var(--muted)] block mb-1">
              Detection Threshold: {threshold.toFixed(2)}
            </label>
            <input
              type="range"
              min={0.1}
              max={0.8}
              step={0.05}
              value={threshold}
              onChange={(e) => setThreshold(Number(e.target.value))}
              className="w-full h-1 accent-[var(--accent)]"
            />
          </div>

          {/* Show grid toggle */}
          <label className="flex items-center gap-2 text-xs cursor-pointer">
            <input
              type="checkbox"
              checked={showGrid}
              onChange={(e) => setShowGrid(e.target.checked)}
              className="accent-[var(--accent)]"
            />
            <span className="text-[var(--muted)]">Show tweezer grid</span>
          </label>

          {/* Histogram */}
          <div className="rounded-md border border-[var(--border)] p-2">
            <div className="text-[10px] text-[var(--muted)] uppercase mb-1">
              Loading Histogram
            </div>
            <div className="flex items-end gap-px h-16">
              {histogramBars.map((count, i) => (
                <div
                  key={i}
                  className="flex-1 bg-[var(--accent)] opacity-70 rounded-t transition-all duration-300"
                  style={{ height: `${Math.min(100, Math.max(0, count * 2))}%` }}
                  title={`${EXP_FLUORESCENCE.histogram[i]?.bin ?? i}: ${Math.round(count)}`}
                />
              ))}
            </div>
          </div>
        </div>
      </div>
    </Panel>
  );
};

export default memo(FluorescenceImaging);
