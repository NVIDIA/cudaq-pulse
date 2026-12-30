import { useState, useEffect, useRef, useCallback, memo } from "react";
import Panel from "../common/Panel";
import { usePageVisible } from "../../hooks/usePageVisible";
import LearnButton from "../common/LearnButton";
import { getCssVar } from "../../utils/themeColors";

interface IonDetection {
  x: number;
  y: number;
  brightness: number;
  state: 0 | 1;
  confidence: number;
}

interface IonPosition {
  baseX: number;
  baseY: number;
  state: 0 | 1;
}

/**
 * Simulated ion fluorescence imaging view.
 *
 * @returns Ion imagery visualization panel.
 */
const IonImageryView = () => {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const animationRef = useRef<number>();
  const lastFrameTimeRef = useRef(Date.now());
  const frameCountRef = useRef(0);
  const fpsRef = useRef(0);
  const ionPositionsRef = useRef<IonPosition[]>([]);
  const canvasSizeRef = useRef({ width: 0, height: 0 });

  const [isStreaming, setIsStreaming] = useState(true);
  const [exposure, setExposure] = useState(100); // µs
  const [gain, setGain] = useState(50);
  const [threshold, setThreshold] = useState(0.5);
  const [showGrid, setShowGrid] = useState(true);
  const [showDetections, setShowDetections] = useState(true);
  const [detections, setDetections] = useState<IonDetection[]>([]);
  const [displayFps, setDisplayFps] = useState(0);
  const [displayFrameCount, setDisplayFrameCount] = useState(0);
  const visible = usePageVisible();

  // Initialize stable ion positions
  const initializeIons = useCallback((width: number, height: number) => {
    const numIons = 6;
    const positions: IonPosition[] = [];
    for (let i = 0; i < numIons; i++) {
      positions.push({
        baseX: width * 0.15 + (width * 0.7) * (i / (numIons - 1)),
        baseY: height / 2,
        state: Math.random() > threshold ? 1 : 0,
      });
    }
    ionPositionsRef.current = positions;
  }, [threshold]);

  // Setup canvas size once
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const resizeCanvas = () => {
      const dpr = window.devicePixelRatio || 1;
      const rect = canvas.getBoundingClientRect();

      // Only resize if dimensions actually changed
      if (canvasSizeRef.current.width !== rect.width || canvasSizeRef.current.height !== rect.height) {
        canvas.width = rect.width * dpr;
        canvas.height = rect.height * dpr;
        canvasSizeRef.current = { width: rect.width, height: rect.height };
        initializeIons(rect.width, rect.height);
      }
    };

    resizeCanvas();
    window.addEventListener("resize", resizeCanvas);
    return () => window.removeEventListener("resize", resizeCanvas);
  }, [initializeIons]);

  // Occasionally update ion states (simulates quantum measurement)
  useEffect(() => {
    if (!isStreaming || !visible) return;

    const interval = setInterval(() => {
      ionPositionsRef.current = ionPositionsRef.current.map((ion) => ({
        ...ion,
        state: Math.random() > threshold ? 1 : 0,
      }));
    }, 500); // Update states every 500ms

    return () => clearInterval(interval);
  }, [isStreaming, threshold, visible]);

  // Main render loop using refs to avoid re-creating the callback
  useEffect(() => {
    if (!isStreaming) {
      if (animationRef.current) {
        cancelAnimationFrame(animationRef.current);
      }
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

      // Set transform for DPR scaling
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      // Dark background
      ctx.fillStyle = getCssVar("--bg", "#0a0a0f");
      ctx.fillRect(0, 0, width, height);

      // Add subtle noise (pre-computed pattern for performance)
      const noiseLevel = (100 - gain) * 0.15;
      if (noiseLevel > 0) {
        for (let i = 0; i < 200; i++) {
          const nx = Math.random() * width;
          const ny = Math.random() * height;
          const intensity = Math.random() * noiseLevel;
          ctx.fillStyle = `rgba(${intensity}, ${intensity * 0.9}, ${intensity * 1.1}, 0.5)`;
          ctx.fillRect(nx, ny, 2, 2);
        }
      }

      // Draw ion spots with stable positions
      const newDetections: IonDetection[] = [];
      const ions = ionPositionsRef.current;

      for (let i = 0; i < ions.length; i++) {
        const ion = ions[i];
        const x = ion.baseX;
        // Small thermal motion - use time-based smooth oscillation
        const time = Date.now() * 0.001;
        const y = ion.baseY + Math.sin(time * 2 + i * 1.5) * 3;

        const isBright = ion.state === 1;
        const baseBrightness = isBright ? 180 : 25;
        const brightness = baseBrightness * (exposure / 100) * (gain / 50);

        // Draw PSF (point spread function) - Gaussian-like spot
        const spotSize = isBright ? 12 : 8;
        const gradient = ctx.createRadialGradient(x, y, 0, x, y, spotSize);
        const intensity = Math.min(255, brightness);

        if (isBright) {
          gradient.addColorStop(0, `rgba(150, 220, 255, ${intensity / 255})`);
          gradient.addColorStop(0.2, `rgba(100, 180, 255, ${intensity / 255 * 0.8})`);
          gradient.addColorStop(0.5, `rgba(60, 120, 255, ${intensity / 255 * 0.4})`);
          gradient.addColorStop(1, "transparent");
        } else {
          gradient.addColorStop(0, `rgba(60, 80, 120, ${intensity / 255 * 0.6})`);
          gradient.addColorStop(0.5, `rgba(40, 60, 100, ${intensity / 255 * 0.3})`);
          gradient.addColorStop(1, "transparent");
        }

        ctx.fillStyle = gradient;
        ctx.beginPath();
        ctx.arc(x, y, spotSize, 0, Math.PI * 2);
        ctx.fill();

        // Add glow for bright ions
        if (isBright && brightness > 100) {
          ctx.shadowColor = "rgba(100, 180, 255, 0.5)";
          ctx.shadowBlur = 15;
          ctx.fillStyle = `rgba(150, 220, 255, ${intensity / 255 * 0.3})`;
          ctx.beginPath();
          ctx.arc(x, y, spotSize * 0.5, 0, Math.PI * 2);
          ctx.fill();
          ctx.shadowBlur = 0;
        }

        // Detection
        newDetections.push({
          x,
          y,
          brightness,
          state: ion.state,
          confidence: isBright ? 0.95 + Math.random() * 0.04 : 0.85 + Math.random() * 0.1,
        });
      }

      // Draw detection overlays
      if (showDetections) {
        newDetections.forEach((det, i) => {
          ctx.strokeStyle = det.state === 1 ? "rgba(0, 255, 136, 0.8)" : "rgba(255, 107, 107, 0.8)";
          ctx.lineWidth = 1.5;
          ctx.setLineDash([3, 3]);
          ctx.beginPath();
          ctx.rect(det.x - 18, det.y - 18, 36, 36);
          ctx.stroke();
          ctx.setLineDash([]);

          // Label
          ctx.fillStyle = det.state === 1 ? "#00ff88" : "#ff6b6b";
          ctx.font = "bold 11px monospace";
          ctx.fillText(`|${det.state}⟩`, det.x - 8, det.y - 24);

          ctx.fillStyle = "rgba(150, 150, 150, 0.8)";
          ctx.font = "9px monospace";
          ctx.fillText(`${(det.confidence * 100).toFixed(0)}%`, det.x - 12, det.y + 32);
        });
      }

      // Grid overlay
      if (showGrid) {
        ctx.strokeStyle = "rgba(80, 80, 100, 0.25)";
        ctx.lineWidth = 1;
        const gridSize = 50;
        for (let gx = gridSize; gx < width; gx += gridSize) {
          ctx.beginPath();
          ctx.moveTo(gx, 0);
          ctx.lineTo(gx, height);
          ctx.stroke();
        }
        for (let gy = gridSize; gy < height; gy += gridSize) {
          ctx.beginPath();
          ctx.moveTo(0, gy);
          ctx.lineTo(width, gy);
          ctx.stroke();
        }
      }

      // Frame info overlay
      ctx.fillStyle = "#76b900";
      ctx.font = "bold 11px monospace";
      ctx.fillText(`Frame: ${frameCountRef.current}`, 10, 18);
      ctx.fillText(`FPS: ${fpsRef.current.toFixed(1)}`, 10, 34);

      // Scale bar
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(width - 65, height - 18, 50, 2);
      ctx.font = "10px monospace";
      ctx.fillStyle = "rgba(255, 255, 255, 0.8)";
      ctx.fillText("10 µm", width - 65, height - 6);

      // Update frame count and FPS
      frameCountRef.current += 1;

      const now = Date.now();
      const deltaMs = now - lastFrameTimeRef.current;
      if (deltaMs > 0) {
        fpsRef.current = fpsRef.current * 0.95 + (1000 / deltaMs) * 0.05;
      }
      lastFrameTimeRef.current = now;

      // Update React state less frequently to avoid re-renders
      if (frameCountRef.current % 10 === 0) {
        setDetections(newDetections);
        setDisplayFps(fpsRef.current);
        setDisplayFrameCount(frameCountRef.current);
      }

      animationRef.current = requestAnimationFrame(render);
    };

    animationRef.current = requestAnimationFrame(render);

    return () => {
      if (animationRef.current) {
        cancelAnimationFrame(animationRef.current);
      }
    };
  }, [isStreaming, exposure, gain, showGrid, showDetections]);

  const brightCount = detections.filter(d => d.state === 1).length;
  const darkCount = detections.filter(d => d.state === 0).length;

  return (
    <Panel title="Ion Fluorescence Imaging" synthetic actions={<LearnButton topic="trapped_ion" />}>
      <div className="flex flex-col lg:flex-row gap-4">
        {/* Camera feed */}
        <div className="flex-1">
          <canvas
            ref={canvasRef}
            className="w-full rounded-lg border border-[var(--border)] bg-[var(--bg)] h-[240px] sm:h-[280px] lg:h-[300px]"
          />

          {/* Detection summary */}
          <div className="mt-3 flex gap-4 text-xs">
            <div className="flex items-center gap-2">
              <span className="w-3 h-3 rounded-full bg-green-400" />
              <span className="text-[var(--muted)]">Bright (|1⟩):</span>
              <span className="font-mono text-[var(--text)]">{brightCount}</span>
            </div>
            <div className="flex items-center gap-2">
              <span className="w-3 h-3 rounded-full bg-red-400" />
              <span className="text-[var(--muted)]">Dark (|0⟩):</span>
              <span className="font-mono text-[var(--text)]">{darkCount}</span>
            </div>
            <div className="flex items-center gap-2">
              <span className="text-[var(--muted)]">Total Ions:</span>
              <span className="font-mono text-[var(--accent)]">{detections.length}</span>
            </div>
          </div>
        </div>

        {/* Controls */}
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

          {/* Camera settings */}
          <div className="rounded-md border border-[var(--border)] p-2 space-y-3">
            <div className="text-[10px] text-[var(--muted)] uppercase">Camera Settings</div>

            <div>
              <div className="flex justify-between mb-1">
                <span className="text-[var(--muted)]">Exposure</span>
                <span className="font-mono">{exposure} µs</span>
              </div>
              <input
                type="range"
                min={10}
                max={500}
                value={exposure}
                onChange={(e) => setExposure(Number(e.target.value))}
                className="w-full accent-[var(--accent)]"
              />
            </div>

            <div>
              <div className="flex justify-between mb-1">
                <span className="text-[var(--muted)]">Gain</span>
                <span className="font-mono">{gain}%</span>
              </div>
              <input
                type="range"
                min={0}
                max={100}
                value={gain}
                onChange={(e) => setGain(Number(e.target.value))}
                className="w-full accent-[var(--accent)]"
              />
            </div>

            <div>
              <div className="flex justify-between mb-1">
                <span className="text-[var(--muted)]">Threshold</span>
                <span className="font-mono">{(threshold * 100).toFixed(0)}%</span>
              </div>
              <input
                type="range"
                min={0}
                max={100}
                value={threshold * 100}
                onChange={(e) => setThreshold(Number(e.target.value) / 100)}
                className="w-full accent-[var(--accent)]"
              />
            </div>
          </div>

          {/* Display options */}
          <div className="rounded-md border border-[var(--border)] p-2 space-y-2">
            <div className="text-[10px] text-[var(--muted)] uppercase">Display</div>

            <label className="flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={showGrid}
                onChange={(e) => setShowGrid(e.target.checked)}
                className="accent-[var(--accent)]"
              />
              <span className="text-[var(--muted)]">Show Grid</span>
            </label>

            <label className="flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={showDetections}
                onChange={(e) => setShowDetections(e.target.checked)}
                className="accent-[var(--accent)]"
              />
              <span className="text-[var(--muted)]">Show Detections</span>
            </label>
          </div>

          {/* Detection stats */}
          <div className="rounded-md border border-[var(--border)] p-2 space-y-1">
            <div className="text-[10px] text-[var(--muted)] uppercase">Statistics</div>
            {detections.map((det, i) => (
              <div key={i} className="flex justify-between">
                <span className="text-[var(--muted)]">Ion {i + 1}</span>
                <span className={`font-mono ${det.state === 1 ? "text-green-400" : "text-red-400"}`}>
                  |{det.state}⟩ ({(det.confidence * 100).toFixed(0)}%)
                </span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </Panel>
  );
};

export default memo(IonImageryView);
