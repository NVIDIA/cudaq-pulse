import { useState, useRef, useEffect, useMemo } from "react";
import Panel from "../common/Panel";
import LearnButton from "../common/LearnButton";
import { getCssVar } from "../../utils/themeColors";
import { EXP_MULTI_TONE } from "../../data/experimentData";

type Operation =
  | "none"
  | "fft"
  | "derivative"
  | "smooth"
  | "normalize"
  | "subtract_mean"
  | "histogram"
  | "unwrap_phase"
  | "integrate";

interface OperationDef {
  name: string;
  description: string;
  params?: { name: string; default: number; min?: number; max?: number }[];
}

const OPERATIONS: Record<Operation, OperationDef> = {
  none: { name: "None", description: "Raw data" },
  fft: { name: "FFT", description: "Fourier transform (magnitude)" },
  derivative: { name: "d/dx", description: "Numerical derivative" },
  smooth: {
    name: "Smooth",
    description: "Running average",
    params: [{ name: "Window", default: 5, min: 3, max: 21 }]
  },
  normalize: { name: "Normalize", description: "(y - mean) / std" },
  subtract_mean: { name: "y - ⟨y⟩", description: "Subtract average" },
  histogram: {
    name: "Histogram",
    description: "Bin data distribution",
    params: [{ name: "Bins", default: 20, min: 5, max: 100 }]
  },
  unwrap_phase: { name: "Unwrap Phase", description: "Remove 2π jumps" },
  integrate: { name: "∫ dx", description: "Cumulative integral" },
};

const generateMockSignal = (numPoints: number = 200): { x: number[]; y: number[] } => {
  if (EXP_MULTI_TONE && EXP_MULTI_TONE.x.length > 0) {
    return { x: EXP_MULTI_TONE.x, y: EXP_MULTI_TONE.y };
  }

  const x: number[] = [];
  const y: number[] = [];

  for (let i = 0; i < numPoints; i++) {
    const t = i * 0.5;
    x.push(t);
    const signal = Math.exp(-t / 40) * Math.cos(2 * Math.PI * t * 0.05) +
                   0.3 * Math.sin(2 * Math.PI * t * 0.15) +
                   (Math.random() - 0.5) * 0.1;
    y.push(signal);
  }

  return { x, y };
};

// Apply operations
const applyOperation = (
  x: number[],
  y: number[],
  op: Operation,
  params: Record<string, number>
): { xOut: number[]; yOut: number[]; xLabel: string; yLabel: string } => {
  let xOut = [...x];
  let yOut = [...y];
  let xLabel = "Time (ns)";
  let yLabel = "Signal";

  switch (op) {
    case "fft": {
      // Simple DFT magnitude (mock)
      const n = y.length;
      const freqs: number[] = [];
      const mags: number[] = [];
      for (let k = 0; k < n / 2; k++) {
        let re = 0, im = 0;
        for (let t = 0; t < n; t++) {
          const angle = 2 * Math.PI * k * t / n;
          re += y[t] * Math.cos(angle);
          im -= y[t] * Math.sin(angle);
        }
        freqs.push(k / (n * 0.5)); // Frequency in GHz
        mags.push(Math.sqrt(re * re + im * im) / n);
      }
      xOut = freqs;
      yOut = mags;
      xLabel = "Frequency (GHz)";
      yLabel = "Magnitude";
      break;
    }
    case "derivative": {
      const dy: number[] = [];
      for (let i = 1; i < y.length - 1; i++) {
        const dx = x[i + 1] - x[i - 1];
        dy.push((y[i + 1] - y[i - 1]) / dx);
      }
      xOut = x.slice(1, -1);
      yOut = dy;
      yLabel = "d(Signal)/dt";
      break;
    }
    case "smooth": {
      const window = params.Window || 5;
      const smoothed: number[] = [];
      for (let i = 0; i < y.length; i++) {
        const start = Math.max(0, i - Math.floor(window / 2));
        const end = Math.min(y.length, i + Math.ceil(window / 2));
        const sum = y.slice(start, end).reduce((a, b) => a + b, 0);
        smoothed.push(sum / (end - start));
      }
      yOut = smoothed;
      yLabel = `Signal (smoothed, w=${window})`;
      break;
    }
    case "normalize": {
      const mean = y.reduce((a, b) => a + b, 0) / y.length;
      const std = Math.sqrt(y.reduce((a, b) => a + Math.pow(b - mean, 2), 0) / y.length);
      yOut = y.map(v => (v - mean) / std);
      yLabel = "Normalized";
      break;
    }
    case "subtract_mean": {
      const mean = y.reduce((a, b) => a + b, 0) / y.length;
      yOut = y.map(v => v - mean);
      yLabel = "Signal - mean";
      break;
    }
    case "histogram": {
      const bins = params.Bins || 20;
      const min = Math.min(...y);
      const max = Math.max(...y);
      const binWidth = (max - min) / bins;
      const counts = new Array(bins).fill(0);
      const centers: number[] = [];

      for (let i = 0; i < bins; i++) {
        centers.push(min + (i + 0.5) * binWidth);
      }

      y.forEach(v => {
        const idx = Math.min(bins - 1, Math.floor((v - min) / binWidth));
        counts[idx]++;
      });

      xOut = centers;
      yOut = counts;
      xLabel = "Value";
      yLabel = "Count";
      break;
    }
    case "unwrap_phase": {
      // Assume y is phase in radians
      const unwrapped: number[] = [y[0]];
      for (let i = 1; i < y.length; i++) {
        let diff = y[i] - y[i - 1];
        while (diff > Math.PI) diff -= 2 * Math.PI;
        while (diff < -Math.PI) diff += 2 * Math.PI;
        unwrapped.push(unwrapped[i - 1] + diff);
      }
      yOut = unwrapped;
      yLabel = "Phase (unwrapped)";
      break;
    }
    case "integrate": {
      const integrated: number[] = [0];
      for (let i = 1; i < y.length; i++) {
        const dx = x[i] - x[i - 1];
        integrated.push(integrated[i - 1] + (y[i] + y[i - 1]) * dx / 2);
      }
      yOut = integrated;
      yLabel = "∫ Signal dt";
      break;
    }
  }

  return { xOut, yOut, xLabel, yLabel };
};

/**
 * Panel for performing operations on calibration datasets.
 *
 * @returns Data operations panel.
 */
const DataOperations = () => {
  const [operation, setOperation] = useState<Operation>("none");
  const [params, setParams] = useState<Record<string, number>>({});
  const [showOriginal, setShowOriginal] = useState(true);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [resizeKey, setResizeKey] = useState(0);

  const { x: rawX, y: rawY } = useMemo(() => generateMockSignal(), []);

  const { xOut, yOut, xLabel, yLabel } = useMemo(
    () => applyOperation(rawX, rawY, operation, params),
    [rawX, rawY, operation, params]
  );

  const opDef = OPERATIONS[operation];

  // Initialize params when operation changes
  useEffect(() => {
    if (opDef.params) {
      const defaults: Record<string, number> = {};
      opDef.params.forEach(p => {
        defaults[p.name] = p.default;
      });
      setParams(defaults);
    } else {
      setParams({});
    }
  }, [operation]);

  useEffect(() => {
    const el = canvasRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setResizeKey((k) => k + 1));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Draw plot
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
    ctx.scale(dpr, dpr);

    const width = rect.width;
    const height = rect.height;
    const padding = { top: 15, bottom: 30, left: 45, right: 15 };
    const plotW = width - padding.left - padding.right;
    const plotH = height - padding.top - padding.bottom;

    // Background
    const bgColor = getCssVar("--bg", "#0a0a0a");
    const panelColor = getCssVar("--panel", "#0f1115");
    const gridColor = getCssVar("--grid", "rgba(48, 54, 61, 0.8)");
    const mutedColor = getCssVar("--muted", "#8b949e");

    ctx.fillStyle = panelColor;
    ctx.fillRect(0, 0, width, height);

    // Grid
    ctx.strokeStyle = gridColor;
    ctx.lineWidth = 1;
    for (let i = 0; i <= 5; i++) {
      const yPos = padding.top + (i / 5) * plotH;
      ctx.beginPath();
      ctx.moveTo(padding.left, yPos);
      ctx.lineTo(width - padding.right, yPos);
      ctx.stroke();

      const xPos = padding.left + (i / 5) * plotW;
      ctx.beginPath();
      ctx.moveTo(xPos, padding.top);
      ctx.lineTo(xPos, height - padding.bottom);
      ctx.stroke();
    }

    // Determine scales
    const xMin = Math.min(...xOut);
    const xMax = Math.max(...xOut);
    const yMin = Math.min(...yOut);
    const yMax = Math.max(...yOut);
    const yRange = yMax - yMin || 1;
    const xRange = xMax - xMin || 1;

    // Draw original data (if enabled and not histogram)
    if (showOriginal && operation !== "none" && operation !== "histogram") {
      ctx.strokeStyle = "rgba(100, 100, 100, 0.5)";
      ctx.lineWidth = 1;
      ctx.beginPath();

      const rawYMin = Math.min(...rawY);
      const rawYMax = Math.max(...rawY);
      const rawYRange = rawYMax - rawYMin || 1;
      const rawXMin = Math.min(...rawX);
      const rawXMax = Math.max(...rawX);
      const rawXRange = rawXMax - rawXMin || 1;

      rawX.forEach((xi, i) => {
        const px = padding.left + ((xi - rawXMin) / rawXRange) * plotW;
        const py = padding.top + (1 - (rawY[i] - rawYMin) / rawYRange) * plotH;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
    }

    // Draw processed data
    if (operation === "histogram") {
      // Bar chart
      const barWidth = plotW / xOut.length * 0.8;
      ctx.fillStyle = "#60a5fa";
      xOut.forEach((xi, i) => {
        const px = padding.left + ((xi - xMin) / xRange) * plotW - barWidth / 2;
        const barHeight = (yOut[i] / yMax) * plotH;
        ctx.fillRect(px, padding.top + plotH - barHeight, barWidth, barHeight);
      });
    } else {
      // Line plot
      ctx.strokeStyle = "#22c55e";
      ctx.lineWidth = 2;
      ctx.beginPath();
      xOut.forEach((xi, i) => {
        const px = padding.left + ((xi - xMin) / xRange) * plotW;
        const py = padding.top + (1 - (yOut[i] - yMin) / yRange) * plotH;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
    }

    // Axes labels
    ctx.fillStyle = mutedColor;
    ctx.font = "11px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(xLabel, padding.left + plotW / 2, height - 5);

    ctx.save();
    ctx.translate(12, padding.top + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(yLabel, 0, 0);
    ctx.restore();

    // Tick labels
    ctx.font = "9px monospace";
    ctx.textAlign = "right";
    for (let i = 0; i <= 4; i++) {
      const val = yMin + (1 - i / 4) * yRange;
      const yPos = padding.top + (i / 4) * plotH;
      ctx.fillText(val.toFixed(2), padding.left - 5, yPos + 3);
    }

    ctx.textAlign = "center";
    for (let i = 0; i <= 4; i++) {
      const val = xMin + (i / 4) * xRange;
      const xPos = padding.left + (i / 4) * plotW;
      ctx.fillText(val.toFixed(1), xPos, height - padding.bottom + 12);
    }

  }, [xOut, yOut, xLabel, yLabel, rawX, rawY, showOriginal, operation, resizeKey]);

  return (
    <Panel title="Data Operations" synthetic actions={<LearnButton topic="spectroscopy" />}>
      <div className="space-y-3 text-xs">
        {/* Operation selection */}
        <div className="grid grid-cols-3 gap-1">
          {Object.entries(OPERATIONS).map(([key, def]) => (
            <button
              key={key}
              onClick={() => setOperation(key as Operation)}
              className={`px-2 py-1.5 rounded text-[10px] font-medium transition ${
                operation === key
                  ? "bg-[var(--accent)] text-black"
                  : "bg-[var(--panel)] border border-[var(--border)] text-[var(--muted)] hover:text-[var(--text)]"
              }`}
            >
              {def.name}
            </button>
          ))}
        </div>

        {/* Operation description */}
        <div className="text-[10px] text-[var(--muted)]">
          {opDef.description}
        </div>

        {/* Operation parameters */}
        {opDef.params && opDef.params.length > 0 && (
          <div className="rounded-md border border-[var(--border)] p-2 space-y-2">
            {opDef.params.map(p => (
              <div key={p.name} className="flex items-center gap-2">
                <span className="text-[var(--muted)] w-16">{p.name}</span>
                <input
                  type="range"
                  min={p.min}
                  max={p.max}
                  value={params[p.name] ?? p.default}
                  onChange={(e) => setParams(prev => ({ ...prev, [p.name]: Number(e.target.value) }))}
                  className="flex-1 h-1 accent-[var(--accent)]"
                />
                <span className="font-mono text-[var(--text)] w-8 text-right">
                  {params[p.name] ?? p.default}
                </span>
              </div>
            ))}
          </div>
        )}

        {/* Show original toggle */}
        {operation !== "none" && operation !== "histogram" && (
          <label className="flex items-center gap-2 text-[var(--muted)] cursor-pointer">
            <input
              type="checkbox"
              checked={showOriginal}
              onChange={(e) => setShowOriginal(e.target.checked)}
              className="accent-[var(--accent)]"
            />
            Show original data
          </label>
        )}

        {/* Plot */}
        <div className="rounded-md border border-[var(--border)] overflow-hidden">
          <canvas
            ref={canvasRef}
            className="w-full"
            style={{ height: "180px" }}
          />
        </div>

        {/* Statistics */}
        <div className="grid grid-cols-4 gap-2 text-[10px]">
          <div className="bg-[var(--bg)] rounded p-2">
            <div className="text-[var(--muted)]">Min</div>
            <div className="font-mono text-[var(--text)]">{Math.min(...yOut).toFixed(3)}</div>
          </div>
          <div className="bg-[var(--bg)] rounded p-2">
            <div className="text-[var(--muted)]">Max</div>
            <div className="font-mono text-[var(--text)]">{Math.max(...yOut).toFixed(3)}</div>
          </div>
          <div className="bg-[var(--bg)] rounded p-2">
            <div className="text-[var(--muted)]">Mean</div>
            <div className="font-mono text-[var(--text)]">
              {(yOut.reduce((a, b) => a + b, 0) / yOut.length).toFixed(3)}
            </div>
          </div>
          <div className="bg-[var(--bg)] rounded p-2">
            <div className="text-[var(--muted)]">Std</div>
            <div className="font-mono text-[var(--text)]">
              {Math.sqrt(
                yOut.reduce((a, b) => a + Math.pow(b - yOut.reduce((c, d) => c + d, 0) / yOut.length, 2), 0) / yOut.length
              ).toFixed(3)}
            </div>
          </div>
        </div>

        {/* Export */}
        <div className="flex gap-2">
          <button className="flex-1 rounded-md border border-[var(--border)] px-3 py-1.5 text-[var(--muted)] hover:text-[var(--text)]">
            Copy Data
          </button>
          <button className="flex-1 rounded-md border border-[var(--border)] px-3 py-1.5 text-[var(--muted)] hover:text-[var(--text)]">
            Export CSV
          </button>
        </div>
      </div>
    </Panel>
  );
};

export default DataOperations;
