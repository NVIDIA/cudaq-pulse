import { useRef, useState, useEffect, useCallback } from "react";
import type { PulseSchedule } from "../../types/pulse";
import { getCssVar } from "../../utils/themeColors";

export type ViewType = "qubit" | "line";

export interface DriveLineData {
  id: string;
  qubit: number;
  name: string;
  lineType: "drive" | "readout";
  envelope_i: number[];
  envelope_q: number[];
  duration_samples: number;
}

export const DRIVE_COLORS = ["#22c55e", "#f97316", "#a855f7", "#06b6d4", "#ec4899", "#84cc16"];
export const READOUT_COLORS = ["#3b82f6", "#ef4444", "#eab308", "#14b8a6", "#f472b6", "#6366f1"];
export const Q_COLOR = "#00d4ff";

interface WaveformCanvasProps {
  filteredLines: DriveLineData[];
  readoutLines: DriveLineData[];
  visibleLines: Set<string>;
  maxSamples: number;
  sampleRateGHz: number;
  displaySample: number;
  windowSamples: number;
  viewMode: "static" | "scroll";
  viewType: ViewType;
  showReadoutOverlay: boolean;
  schedule: PulseSchedule | null;
}

const WaveformCanvas = ({
  filteredLines,
  readoutLines,
  visibleLines,
  maxSamples,
  sampleRateGHz,
  displaySample,
  windowSamples,
  viewMode,
  viewType,
  showReadoutOverlay,
}: WaveformCanvasProps) => {
  const canvasRefs = useRef<Map<string, HTMLCanvasElement>>(new Map());
  const containerRef = useRef<HTMLDivElement>(null);
  const [resizeKey, setResizeKey] = useState(0);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setResizeKey((k) => k + 1));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const drawWaveform = useCallback((
    canvas: HTMLCanvasElement,
    line: DriveLineData,
    iColor: string,
    overlayLine?: DriveLineData,
    overlayColor?: string
  ) => {
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
    ctx.scale(dpr, dpr);

    const width = rect.width;
    const height = rect.height;
    const padding = { top: 20, bottom: 24, left: 12, right: 12 };
    const plotWidth = width - padding.left - padding.right;
    const plotHeight = height - padding.top - padding.bottom;

    const panelColor = getCssVar("--panel", "#0f1115");
    const gridColor = getCssVar("--grid", "rgba(48, 54, 61, 0.8)");
    const mutedColor = getCssVar("--muted", "#8b949e");

    ctx.fillStyle = panelColor;
    ctx.fillRect(0, 0, width, height);

    // Determine visible range
    let startSample: number, endSample: number;
    if (viewMode === "scroll") {
      const center = displaySample;
      startSample = center - windowSamples / 2;
      endSample = startSample + windowSamples;
    } else {
      startSample = 0;
      endSample = maxSamples;
    }

    const visibleSamples = endSample - startSample;
    if (visibleSamples <= 0) return;

    const samplesPerPixel = visibleSamples / plotWidth;

    // Auto-scale amplitude based on actual data in visible range
    let maxVal = 0;
    for (let px = 0; px < plotWidth; px += 2) {
      const sampleIdx = Math.floor(startSample + px * samplesPerPixel);
      if (sampleIdx >= 0 && sampleIdx < line.envelope_i.length) {
        maxVal = Math.max(maxVal, Math.abs(line.envelope_i[sampleIdx] || 0));
        maxVal = Math.max(maxVal, Math.abs(line.envelope_q[sampleIdx] || 0));
      }
    }
    // Use auto-scaled amplitude with some headroom, minimum 0.1 to avoid division issues
    const maxAmplitude = Math.max(0.1, maxVal * 1.2);

    // Draw grid with theme contrast
    ctx.strokeStyle = gridColor;
    ctx.lineWidth = 1;
    for (let i = 0; i <= 10; i++) {
      const x = padding.left + (i / 10) * plotWidth;
      ctx.beginPath();
      ctx.moveTo(x, padding.top);
      ctx.lineTo(x, height - padding.bottom);
      ctx.stroke();
    }

    // Draw zero line
    ctx.strokeStyle = mutedColor;
    ctx.lineWidth = 1;
    ctx.beginPath();
    const zeroY = padding.top + plotHeight / 2;
    ctx.moveTo(padding.left, zeroY);
    ctx.lineTo(width - padding.right, zeroY);
    ctx.stroke();

    // Draw I envelope (filled area with bright stroke)
    ctx.fillStyle = iColor + "40";
    ctx.strokeStyle = iColor;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(padding.left, zeroY);

    let lastY = zeroY;
    for (let px = 0; px < plotWidth; px++) {
      const sampleIdx = Math.floor(startSample + px * samplesPerPixel);
      const val =
        sampleIdx >= 0 && sampleIdx < line.envelope_i.length
          ? line.envelope_i[sampleIdx] || 0
          : 0;
      const y = padding.top + plotHeight / 2 - (val / maxAmplitude) * (plotHeight / 2);

      // Step function for clean envelope display
      if (px > 0) {
        ctx.lineTo(padding.left + px, lastY);
      }
      ctx.lineTo(padding.left + px, y);
      lastY = y;
    }
    ctx.lineTo(padding.left + plotWidth, lastY);
    ctx.lineTo(padding.left + plotWidth, zeroY);
    ctx.closePath();
    ctx.fill();

    // Stroke I envelope
    ctx.beginPath();
    ctx.moveTo(padding.left, zeroY);
    lastY = zeroY;
    for (let px = 0; px < plotWidth; px++) {
      const sampleIdx = Math.floor(startSample + px * samplesPerPixel);
      const val =
        sampleIdx >= 0 && sampleIdx < line.envelope_i.length
          ? line.envelope_i[sampleIdx] || 0
          : 0;
      const y = padding.top + plotHeight / 2 - (val / maxAmplitude) * (plotHeight / 2);
      if (px > 0) ctx.lineTo(padding.left + px, lastY);
      ctx.lineTo(padding.left + px, y);
      lastY = y;
    }
    ctx.stroke();

    // Draw Q envelope (dashed line with distinct cyan color)
    ctx.strokeStyle = Q_COLOR;
    ctx.lineWidth = 1.5;
    ctx.setLineDash([6, 3]);
    ctx.beginPath();
    let hasQData = false;
    for (let px = 0; px < plotWidth; px++) {
      const sampleIdx = Math.floor(startSample + px * samplesPerPixel);
      const val =
        sampleIdx >= 0 && sampleIdx < line.envelope_q.length
          ? line.envelope_q[sampleIdx] || 0
          : 0;
      if (val !== 0) hasQData = true;
      const y = padding.top + plotHeight / 2 - (val / maxAmplitude) * (plotHeight / 2);

      if (px === 0) {
        ctx.moveTo(padding.left + px, y);
      } else {
        ctx.lineTo(padding.left + px, y);
      }
    }
    if (hasQData) ctx.stroke();
    ctx.setLineDash([]);

    // Optional overlay (readout on top of drive lines)
    if (overlayLine && overlayColor) {
      ctx.strokeStyle = overlayColor;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 2]);
      ctx.beginPath();
      let overlayLastY = zeroY;
      for (let px = 0; px < plotWidth; px++) {
        const sampleIdx = Math.floor(startSample + px * samplesPerPixel);
        const val =
          sampleIdx >= 0 && sampleIdx < overlayLine.envelope_i.length
            ? overlayLine.envelope_i[sampleIdx] || 0
            : 0;
        const y = padding.top + plotHeight / 2 - (val / maxAmplitude) * (plotHeight / 2);
        if (px > 0) ctx.lineTo(padding.left + px, overlayLastY);
        ctx.lineTo(padding.left + px, y);
        overlayLastY = y;
      }
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Draw playhead (only in scroll mode, centered)
    if (viewMode === "scroll") {
      const playheadX = padding.left + plotWidth / 2;
      ctx.strokeStyle = "#ff6b6b";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(playheadX, padding.top);
      ctx.lineTo(playheadX, height - padding.bottom);
      ctx.stroke();

      // Playhead time indicator (inside the plot area)
      ctx.fillStyle = "#ff6b6b";
      ctx.font = "bold 10px monospace";
      ctx.textAlign = "center";
      const clampedTime = Math.max(0, Math.min(displaySample, maxSamples));
      const currentTime = clampedTime / sampleRateGHz;
      ctx.fillText(`${currentTime.toFixed(1)}ns`, playheadX, padding.top + 12);
    }

    // Draw axis labels with high contrast
    ctx.fillStyle = mutedColor;
    ctx.font = "11px monospace";
    ctx.textAlign = "left";
    const labelStart = Math.max(0, startSample);
    const labelEnd = Math.min(maxSamples, endSample);
    ctx.fillText(`${(labelStart / sampleRateGHz).toFixed(0)} ns`, padding.left, height - 6);
    ctx.textAlign = "right";
    ctx.fillText(`${(labelEnd / sampleRateGHz).toFixed(0)} ns`, width - padding.right, height - 6);

    // Amplitude scale
    ctx.textAlign = "right";
    ctx.fillStyle = mutedColor;
    ctx.font = "9px monospace";
    ctx.fillText(`+${maxAmplitude}`, padding.left - 2, padding.top + 8);
    ctx.fillText(`-${maxAmplitude}`, padding.left - 2, height - padding.bottom - 2);

  }, [viewMode, windowSamples, maxSamples, sampleRateGHz, displaySample]);

  useEffect(() => {
    filteredLines.forEach((line) => {
      const canvas = canvasRefs.current.get(line.id);
      if (canvas && visibleLines.has(line.id)) {
        const colors = line.lineType === "readout" ? READOUT_COLORS : DRIVE_COLORS;
        const colorIdx = line.qubit % colors.length;
        const overlayLine =
          viewType === "qubit" && showReadoutOverlay
            ? readoutLines.find((ro) => ro.qubit === line.qubit)
            : undefined;
        const overlayColor = overlayLine
          ? READOUT_COLORS[line.qubit % READOUT_COLORS.length]
          : undefined;
        drawWaveform(canvas, line, colors[colorIdx], overlayLine, overlayColor);
      }
    });
  }, [
    filteredLines,
    visibleLines,
    displaySample,
    viewMode,
    windowSamples,
    viewType,
    showReadoutOverlay,
    readoutLines,
    drawWaveform,
    resizeKey,
  ]);

  return (
    <>
      <div ref={containerRef} className="space-y-3">
        {filteredLines.filter(l => visibleLines.has(l.id)).map((line) => {
          const colors = line.lineType === "readout" ? READOUT_COLORS : DRIVE_COLORS;
          const color = colors[line.qubit % colors.length];
          return (
            <div key={line.id}>
              <div className="flex items-center gap-2 mb-1">
                <span className="text-xs font-bold" style={{ color }}>
                  {line.name}
                </span>
                {line.lineType === "readout" && (
                  <span className="text-[9px] px-1.5 py-0.5 rounded bg-blue-500/20 text-blue-400 font-medium">
                    READOUT
                  </span>
                )}
              </div>
              <canvas
                ref={(el) => {
                  if (el) canvasRefs.current.set(line.id, el);
                }}
                aria-label="Waveform envelope visualization"
                className="w-full rounded border border-[var(--border)]"
                style={{ height: "90px" }}
              />
            </div>
          );
        })}
      </div>

      {visibleLines.size === 0 && (
        <div className="text-center text-[var(--muted)] text-sm py-8 border border-dashed border-[var(--border)] rounded">
          Select drive lines above to view waveforms
        </div>
      )}
    </>
  );
};

export default WaveformCanvas;
