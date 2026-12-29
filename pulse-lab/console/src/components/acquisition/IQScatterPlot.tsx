import { useState, useEffect, useRef, useMemo, useCallback, memo } from "react";
import Panel from "../common/Panel";
import { usePageVisible } from "../../hooks/usePageVisible";
import LearnButton from "../common/LearnButton";
import { useExperimentStore } from "../../stores/experimentStore";
import { isDemoMode } from "../../data/mockData";
import type { IQPoint } from "../../types/pulse";
import { SYNTHETIC_IQ_CLUSTERS } from "../../data/realDataSnapshots";
import { getCssVar } from "../../utils/themeColors";

function generateMockIQData(numPoints: number): (IQPoint & { result: number; time: number })[] {
  if (SYNTHETIC_IQ_CLUSTERS && SYNTHETIC_IQ_CLUSTERS.length > 0) {
    return SYNTHETIC_IQ_CLUSTERS.slice(0, numPoints).map((p, i) => ({
      i: p.i,
      q: p.q,
      result: p.result,
      time: i,
    }));
  }

  const points: (IQPoint & { result: number; time: number })[] = [];

  for (let i = 0; i < numPoints; i++) {
    const result = Math.random() > 0.5 ? 1 : 0;
    const centerI = result === 0 ? -0.2 : 0.2;
    const centerQ = result === 0 ? -0.1 : 0.1;

    points.push({
      i: centerI + (Math.random() - 0.5) * 0.15,
      q: centerQ + (Math.random() - 0.5) * 0.15,
      result,
      time: i,
    });
  }

  return points;
}

/**
 * Live IQ scatter plot with cluster visualization.
 *
 * @returns IQ scatter plot panel.
 */
const IQScatterPlot = () => {
  const storeIqPoints = useExperimentStore((state) => state.iqPoints);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [canvasSize, setCanvasSize] = useState({ width: 0, height: 0 });

  const [isPlaying, setIsPlaying] = useState(true);
  const [speed, setSpeed] = useState(1);
  const [visibleCount, setVisibleCount] = useState(0);
  const [showClusters, setShowClusters] = useState(true);
  const [trailLength, setTrailLength] = useState(50);
  const visible = usePageVisible();

  // Use synthetic points until the workspace provides readout.
  const allPoints = useMemo(() => {
    if (storeIqPoints.length > 10) {
      return storeIqPoints.map((p, i) => ({ ...p, result: p.i > 0 ? 1 : 0, time: i }));
    }
    return generateMockIQData(500);
  }, [storeIqPoints]);

  const fidelity = useMemo(() => {
    if (visibleCount < 10) return 0;
    const visible = allPoints.slice(0, visibleCount);
    const correct = visible.filter(p =>
      (p.result === 0 && p.i < 0) || (p.result === 1 && p.i > 0)
    ).length;
    return (correct / visible.length) * 100;
  }, [allPoints, visibleCount]);

  // Animation loop for splatting effect
  useEffect(() => {
    if (!isPlaying || !visible) return;

    const interval = setInterval(() => {
      setVisibleCount((prev) => {
        const next = prev + Math.ceil(speed);
        return next >= allPoints.length ? 0 : next;
      });
    }, 50);

    return () => clearInterval(interval);
  }, [isPlaying, speed, allPoints.length, visible]);

  // Track canvas resize for responsive rendering
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const observer = new ResizeObserver((entries) => {
      const rect = entries[0]?.contentRect;
      if (!rect) return;
      setCanvasSize({ width: rect.width, height: rect.height });
    });

    observer.observe(canvas);
    return () => observer.disconnect();
  }, []);

  // Draw on canvas
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || canvasSize.width === 0 || canvasSize.height === 0) return;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    canvas.width = canvasSize.width * dpr;
    canvas.height = canvasSize.height * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const width = canvasSize.width;
    const height = canvasSize.height;
    const padding = 40;
    const plotWidth = width - padding * 2;
    const plotHeight = height - padding * 2;

    // Clear
    ctx.fillStyle = getCssVar("--bg", "#0a0a0a");
    ctx.fillRect(0, 0, width, height);

    // Draw grid
    ctx.strokeStyle = "rgba(100, 100, 100, 0.3)";
    ctx.lineWidth = 1;

    // Vertical grid lines
    for (let i = 0; i <= 10; i++) {
      const x = padding + (i / 10) * plotWidth;
      ctx.beginPath();
      ctx.moveTo(x, padding);
      ctx.lineTo(x, height - padding);
      ctx.stroke();
    }

    // Horizontal grid lines
    for (let i = 0; i <= 10; i++) {
      const y = padding + (i / 10) * plotHeight;
      ctx.beginPath();
      ctx.moveTo(padding, y);
      ctx.lineTo(width - padding, y);
      ctx.stroke();
    }

    // Draw axes
    ctx.strokeStyle = "rgba(150, 150, 150, 0.8)";
    ctx.lineWidth = 2;

    // X axis (center)
    ctx.beginPath();
    ctx.moveTo(padding, height / 2);
    ctx.lineTo(width - padding, height / 2);
    ctx.stroke();

    // Y axis (center)
    ctx.beginPath();
    ctx.moveTo(width / 2, padding);
    ctx.lineTo(width / 2, height - padding);
    ctx.stroke();

    // Scale function
    const scaleX = (i: number) => padding + ((i + 0.5) / 1) * plotWidth;
    const scaleY = (q: number) => height - padding - ((q + 0.5) / 1) * plotHeight;

    // Draw cluster centers if enabled
    if (showClusters) {
      // |0⟩ cluster center
      ctx.fillStyle = "rgba(59, 130, 246, 0.3)";
      ctx.beginPath();
      ctx.arc(scaleX(-0.2), scaleY(-0.1), 30, 0, Math.PI * 2);
      ctx.fill();

      // |1⟩ cluster center
      ctx.fillStyle = "rgba(239, 68, 68, 0.3)";
      ctx.beginPath();
      ctx.arc(scaleX(0.2), scaleY(0.1), 30, 0, Math.PI * 2);
      ctx.fill();
    }

    // Draw points with trail effect
    const startIdx = Math.max(0, visibleCount - trailLength);
    const visiblePoints = allPoints.slice(startIdx, visibleCount);

    visiblePoints.forEach((point, idx) => {
      const age = idx / visiblePoints.length; // 0 = old, 1 = new
      const alpha = 0.2 + age * 0.8;
      const size = 2 + age * 4;

      const x = scaleX(point.i);
      const y = scaleY(point.q);

      // Color based on result
      if (point.result === 0) {
        ctx.fillStyle = `rgba(59, 130, 246, ${alpha})`; // Blue for |0⟩
      } else {
        ctx.fillStyle = `rgba(239, 68, 68, ${alpha})`; // Red for |1⟩
      }

      ctx.beginPath();
      ctx.arc(x, y, size, 0, Math.PI * 2);
      ctx.fill();

      // Glow effect for newest points
      if (age > 0.9) {
        ctx.shadowColor = point.result === 0 ? "#3b82f6" : "#ef4444";
        ctx.shadowBlur = 10;
        ctx.beginPath();
        ctx.arc(x, y, size, 0, Math.PI * 2);
        ctx.fill();
        ctx.shadowBlur = 0;
      }
    });

    // Draw axis labels
    ctx.fillStyle = "rgba(150, 150, 150, 0.8)";
    ctx.font = "12px monospace";
    ctx.textAlign = "center";
    ctx.fillText("I", width - padding + 15, height / 2 + 4);
    ctx.fillText("Q", width / 2, padding - 10);

    // Draw scale labels
    ctx.font = "10px monospace";
    ctx.fillStyle = "rgba(100, 100, 100, 0.8)";
    ctx.fillText("-0.5", padding, height - padding + 15);
    ctx.fillText("0.5", width - padding, height - padding + 15);
    ctx.textAlign = "right";
    ctx.fillText("-0.5", padding - 5, height - padding);
    ctx.fillText("0.5", padding - 5, padding + 5);

  }, [visibleCount, allPoints, showClusters, trailLength, canvasSize]);

  const handleSliderChange = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    setVisibleCount(Number(e.target.value));
    setIsPlaying(false);
  }, []);

  return (
    <Panel title="IQ Scatter Plot" synthetic={isDemoMode()} actions={<LearnButton topic="iq_plane" />}>
      {/* Controls */}
      <div className="flex items-center gap-2 mb-2 flex-wrap">
        <button
          onClick={() => setIsPlaying(!isPlaying)}
          className="text-xs px-3 py-1 rounded bg-[var(--accent)] text-black font-bold"
        >
          {isPlaying ? "⏸" : "▶"}
        </button>

        <button
          onClick={() => { setVisibleCount(0); setIsPlaying(true); }}
          className="text-xs px-2 py-1 rounded border border-[var(--border)] text-[var(--muted)]"
        >
          ⏮
        </button>

        <select
          value={speed}
          onChange={(e) => setSpeed(Number(e.target.value))}
          className="text-xs bg-[var(--panel)] border border-[var(--border)] rounded px-1 py-0.5"
        >
          <option value={0.5}>0.5x</option>
          <option value={1}>1x</option>
          <option value={2}>2x</option>
          <option value={5}>5x</option>
          <option value={10}>10x</option>
        </select>

        <label className="flex items-center gap-1 text-xs">
          <input
            type="checkbox"
            checked={showClusters}
            onChange={(e) => setShowClusters(e.target.checked)}
            className="accent-[var(--accent)]"
          />
          Clusters
        </label>

        <span className="text-xs text-[var(--muted)]">Trail:</span>
        <input
          type="range"
          min={10}
          max={200}
          value={trailLength}
          onChange={(e) => setTrailLength(Number(e.target.value))}
          className="w-16 h-1 accent-[var(--accent)]"
        />
      </div>

      {/* Scrub slider */}
      <div className="flex items-center gap-2 mb-2">
        <input
          type="range"
          min={0}
          max={allPoints.length}
          value={visibleCount}
          onChange={handleSliderChange}
          className="flex-1 h-1 accent-[var(--accent)]"
        />
        <span className="text-xs font-mono text-[var(--muted)] w-20">
          {visibleCount} / {allPoints.length}
        </span>
      </div>

      {/* Canvas */}
      <div className="relative">
        <canvas
          ref={canvasRef}
          aria-label="IQ scatter plot"
          className="w-full rounded-lg border border-[var(--border)] h-[220px] sm:h-[260px] md:h-[300px]"
          style={{ background: "var(--bg)" }}
        />

        {/* Legend */}
        <div className="absolute bottom-2 right-2 flex gap-3 text-[10px] bg-black/70 rounded px-2 py-1">
          <span className="flex items-center gap-1">
            <span className="w-2 h-2 rounded-full bg-blue-500" /> |0⟩
          </span>
          <span className="flex items-center gap-1">
            <span className="w-2 h-2 rounded-full bg-red-500" /> |1⟩
          </span>
        </div>
      </div>

      {/* Stats */}
      <div className="grid grid-cols-4 gap-2 mt-3 text-xs">
        <div className="bg-[var(--bg)] rounded p-2 text-center">
          <div className="text-[var(--muted)] text-[10px]">Total Shots</div>
          <div className="font-mono text-[var(--text)]">{visibleCount}</div>
        </div>
        <div className="bg-[var(--bg)] rounded p-2 text-center">
          <div className="text-[var(--muted)] text-[10px]">P(|0⟩)</div>
          <div className="font-mono text-blue-400">
            {((allPoints.slice(0, visibleCount).filter(p => p.result === 0).length / Math.max(1, visibleCount)) * 100).toFixed(1)}%
          </div>
        </div>
        <div className="bg-[var(--bg)] rounded p-2 text-center">
          <div className="text-[var(--muted)] text-[10px]">P(|1⟩)</div>
          <div className="font-mono text-red-400">
            {((allPoints.slice(0, visibleCount).filter(p => p.result === 1).length / Math.max(1, visibleCount)) * 100).toFixed(1)}%
          </div>
        </div>
        <div className="bg-[var(--bg)] rounded p-2 text-center">
          <div className="text-[var(--muted)] text-[10px]">Fidelity</div>
          <div className="font-mono text-[var(--accent)]">
            {fidelity.toFixed(1)}%
          </div>
        </div>
      </div>
    </Panel>
  );
};

export default memo(IQScatterPlot);
