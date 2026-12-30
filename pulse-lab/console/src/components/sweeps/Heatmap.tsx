import { memo, useCallback, useState, useRef, useEffect, useMemo, type ReactNode } from "react";
import Panel from "../common/Panel";
import LearnButton from "../common/LearnButton";
import { formatValue, type AxisValue, type HeatmapData } from "./sweepData";
import { COLORMAP_NAMES, colorScale, colorScaleRgba32, splitAxisLabel, themeColor, useThemeVersion, type Colormap } from "./colormaps";
import "./sweeps.css";

/**
 * Canvas-based heatmap renderer for 2D sweep data.
 *
 * @returns Heatmap visualization panel.
 */
interface HeatmapProps {
  heatmapData: HeatmapData;
  selectedIndex: number | null;
  onSelect: (index: number) => void;
  transposed: boolean;
  onTranspose: () => void;
  sliceKey: string;
  controls: ReactNode;
  valueLabel?: string;
}

type Cell = { row: number; column: number };
type Region = { start: Cell; end: Cell };
type PlotPointer = { x: number; y: number; cell: Cell };

function bounds({ start, end }: Region) {
  return {
    firstRow: Math.min(start.row, end.row), lastRow: Math.max(start.row, end.row),
    firstColumn: Math.min(start.column, end.column), lastColumn: Math.max(start.column, end.column),
  };
}

function axisTickLabels(values: AxisValue[]) {
  const labels = values.map(value => value === "" ? '""' : formatValue(value, 8));
  const distinct = new Set<string>();
  const repeated = new Set<string>();
  for (const label of labels) {
    if (distinct.has(label)) repeated.add(label);
    distinct.add(label);
  }
  return labels.map((label, index) => repeated.has(label) ? String(values[index]) : label);
}

function axisTicks(labels: string[], span: number, spacing: number) {
  if (span <= 0) return [];
  const count = Math.min(labels.length, Math.max(1, Math.floor(span / spacing)));
  return Array.from({ length: count }, (_, tick) => {
    const index = count === 1 ? Math.floor(labels.length / 2) : Math.round(tick * (labels.length - 1) / (count - 1));
    return { index, label: labels[index], position: (index + 0.5) / labels.length };
  });
}

function labelWidth(labels: string[], limit: number) {
  return Math.min(limit, labels.reduce((width, label) => Math.max(width, 6 * label.length + 4), 20));
}

function prepareCanvas(canvas: HTMLCanvasElement) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const width = Math.ceil(rect.width * dpr);
  const height = Math.ceil(rect.height * dpr);
  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width / dpr, height / dpr);
  return { ctx, width: rect.width, height: rect.height };
}

const toggle = "pl-button pl-button--sm sweep-toggle";

const Heatmap = ({ heatmapData, selectedIndex, onSelect, transposed, onTranspose, sliceKey, controls, valueLabel }: HeatmapProps) => {
  const values = useMemo(() => heatmapData.data.flat().filter(Number.isFinite).sort((a, b) => a - b), [heatmapData]);
  const dataMin = values[0] ?? 0;
  const dataMax = values[values.length - 1] ?? 1;
  const fullMin = dataMin === dataMax ? dataMin - 0.5 : dataMin;
  const fullMax = dataMin === dataMax ? dataMax + 0.5 : dataMax;
  const contrastStep = (fullMax - fullMin) / 200;
  const signed = Boolean(valueLabel?.startsWith("Δ")) || (dataMin < 0 && dataMax > 0);
  const [chosenColormap, setColormap] = useState<Colormap>();
  const colormap = chosenColormap ?? (signed ? "Diverging" : "Viridis");
  const [contrastMin, setContrastMin] = useState(fullMin);
  const [contrastMax, setContrastMax] = useState(fullMax);
  const [showCrosshair, setShowCrosshair] = useState(true);
  const [crosshairX, setCrosshairX] = useState(0.5);
  const [crosshairY, setCrosshairY] = useState(0.5);
  const [interpolate, setInterpolate] = useState(false);
  const [regionMode, setRegionMode] = useState(false);
  const [region, setRegion] = useState<Region>();
  const [regionAnchor, setRegionAnchor] = useState<Cell>();
  const [pointer, setPointer] = useState<PlotPointer>();
  const hover = pointer?.cell;
  const gesture = useRef<{ pointer: number; start: Cell; moved: boolean }>();
  const suppressClick = useRef(false);
  const [plotSize, setPlotSize] = useState({ width: 0, height: 0 });
  const theme = useThemeVersion();

  const mainCanvasRef = useRef<HTMLCanvasElement>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement>(null);
  const xSliceCanvasRef = useRef<HTMLCanvasElement>(null);
  const ySliceCanvasRef = useRef<HTMLCanvasElement>(null);
  const colorbarCanvasRef = useRef<HTMLCanvasElement>(null);
  const tempCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const imageDataRef = useRef<ImageData | null>(null);
  const pendingPointerRef = useRef<PlotPointer>();
  const pointerRafRef = useRef<number | null>(null);

  const themeColors = useMemo(() => ({
    accent: themeColor("--pl-accent", "#76b900"),
    fg: themeColor("--pl-fg", "#e8ecef"),
    surface2: themeColor("--pl-surface-2", "#1a1e22"),
    probe: themeColor("--pl-sig-probe", "#5ec9f3"),
    drive: themeColor("--pl-sig-drive", "#a6e35f"),
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }), [theme]);

  const cancelPendingPointer = useCallback(() => {
    pendingPointerRef.current = undefined;
    if (pointerRafRef.current !== null) {
      cancelAnimationFrame(pointerRafRef.current);
      pointerRafRef.current = null;
    }
  }, []);
  useEffect(() => cancelPendingPointer, [cancelPendingPointer]);

  useEffect(() => {
    const canvas = mainCanvasRef.current;
    if (!canvas) return;
    const observer = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect;
      setPlotSize(current => current.width === width && current.height === height ? current : { width, height });
    });
    observer.observe(canvas);
    return () => observer.disconnect();
  }, []);

  // The parent supplies projected columns and rows. Draw the Y axis upward.
  const { data, pointIndices, xName, yName, xLabel, yLabel, xValues, yValues } = useMemo(() => {
    const rowOrder = heatmapData.yValues.map((_, index) => index).reverse();
    if (heatmapData.yValues.every(value => typeof value === "number")) {
      rowOrder.sort((left, right) => Number(heatmapData.yValues[right]) - Number(heatmapData.yValues[left]));
    }
    return {
      ...heatmapData,
      data: rowOrder.map(index => heatmapData.data[index]),
      pointIndices: rowOrder.map(index => heatmapData.pointIndices[index]),
      yValues: rowOrder.map(index => heatmapData.yValues[index]),
    };
  }, [heatmapData]);

  const xAxis = useMemo(() => splitAxisLabel(xLabel), [xLabel]);
  const yAxis = useMemo(() => splitAxisLabel(yLabel), [yLabel]);
  const xLabels = useMemo(() => axisTickLabels(xValues), [xValues]);
  const yLabels = useMemo(() => axisTickLabels(yValues), [yValues]);
  const xTickWidth = useMemo(() => Math.min(plotSize.width, labelWidth(xLabels, 88)), [plotSize.width, xLabels]);
  const yTickWidth = useMemo(() => labelWidth(yLabels, 64), [yLabels]);
  const xTicks = useMemo(() => axisTicks(xLabels, plotSize.width, xTickWidth + 12), [xLabels, plotSize.width, xTickWidth]);
  const yTicks = useMemo(() => axisTicks(yLabels, plotSize.height, 21), [yLabels, plotSize.height]);
  const rows = data.length;
  const cols = data[0].length;
  const crosshairRow = Math.min(rows - 1, Math.floor(crosshairY * rows));
  const crosshairColumn = Math.min(cols - 1, Math.floor(crosshairX * cols));
  const cursor = hover ?? { row: crosshairRow, column: crosshairColumn };
  const summary = useMemo(() => {
    if (!region) return;
    const area = bounds(region);
    let count = 0, total = 0, minimum = Infinity, maximum = -Infinity;
    let peak: number | null = null;
    for (let row = area.firstRow; row <= area.lastRow; row++) {
      for (let column = area.firstColumn; column <= area.lastColumn; column++) {
        const value = data[row]?.[column], point = pointIndices[row]?.[column];
        if (!Number.isFinite(value) || point == null) continue;
        count++;
        total += value;
        minimum = Math.min(minimum, value);
        if (value > maximum) { maximum = value; peak = point; }
      }
    }
    return { count, mean: total / count, minimum, maximum, peak };
  }, [data, pointIndices, region]);

  useEffect(() => {
    setRegion(undefined);
    setRegionAnchor(undefined);
    gesture.current = undefined;
    cancelPendingPointer();
    setPointer(undefined);
  }, [rows, cols, xName, yName, sliceKey, cancelPendingPointer]);

  const contrastWidth = Math.max(Number.EPSILON, contrastMax - contrastMin);
  const scale = useMemo(() => colorScale(colormap, contrastMin, contrastMax), [colormap, contrastMin, contrastMax]);
  const scaleRgba32 = useMemo(() => colorScaleRgba32(colormap, contrastMin, contrastMax), [colormap, contrastMin, contrastMax]);

  useEffect(() => {
    setContrastMin(current => Math.min(fullMax - contrastStep, Math.max(fullMin, current)));
    setContrastMax(current => Math.max(fullMin + contrastStep, Math.min(fullMax, current)));
  }, [fullMin, fullMax, contrastStep]);

  useEffect(() => {
    if (selectedIndex === null) return;
    const row = pointIndices.findIndex(row => row.includes(selectedIndex));
    if (row < 0) return;
    const col = pointIndices[row].indexOf(selectedIndex);
    setCrosshairX((col + 0.5) / cols);
    setCrosshairY((row + 0.5) / rows);
  }, [selectedIndex, pointIndices, rows, cols]);

  // Cache the cell raster independently of canvas size, interpolation, and selection.
  useEffect(() => {
    const canvas = mainCanvasRef.current;
    if (!canvas?.getContext("2d")) return;
    let tempCanvas = tempCanvasRef.current;
    if (!tempCanvas) {
      tempCanvas = document.createElement("canvas");
      tempCanvasRef.current = tempCanvas;
    }
    if (tempCanvas.width !== cols || tempCanvas.height !== rows) {
      tempCanvas.width = cols;
      tempCanvas.height = rows;
      imageDataRef.current = null;
    }
    const tempCtx = tempCanvas.getContext("2d");
    if (!tempCtx) return;
    let imageData = imageDataRef.current;
    if (!imageData || imageData.width !== cols || imageData.height !== rows) {
      imageData = tempCtx.createImageData(cols, rows);
      imageDataRef.current = imageData;
    }
    const pixels = new Uint32Array(imageData.data.buffer);
    for (let r = 0; r < rows; r++) {
      const rowData = data[r];
      const rowOffset = r * cols;
      for (let c = 0; c < cols; c++) {
        const value = rowData[c];
        pixels[rowOffset + c] = Number.isFinite(value) ? scaleRgba32(value) : 0;
      }
    }
    tempCtx.putImageData(imageData, 0, 0);
  }, [data, rows, cols, scaleRgba32]);

  useEffect(() => {
    const canvas = mainCanvasRef.current;
    const raster = tempCanvasRef.current;
    if (!canvas || !raster) return;
    const prepared = prepareCanvas(canvas);
    if (!prepared) return;
    const { ctx, width, height } = prepared;
    ctx.imageSmoothingEnabled = interpolate;
    if (interpolate) ctx.imageSmoothingQuality = "high";
    ctx.drawImage(raster, 0, 0, width, height);
  }, [data, rows, cols, scaleRgba32, interpolate, plotSize]);

  useEffect(() => {
    const canvas = overlayCanvasRef.current;
    if (!canvas) return;
    const prepared = prepareCanvas(canvas);
    if (!prepared) return;
    const { ctx, width, height } = prepared;
    if (region) {
      const cellW = width / cols;
      const cellH = height / rows;
      const area = bounds(region);
      const x = area.firstColumn * cellW, y = area.firstRow * cellH;
      const w = (area.lastColumn + 1 - area.firstColumn) * cellW;
      const h = (area.lastRow + 1 - area.firstRow) * cellH;
      ctx.globalAlpha = 0.16;
      ctx.fillStyle = themeColors.accent;
      ctx.fillRect(x, y, w, h);
      ctx.globalAlpha = 1;
      ctx.strokeStyle = themeColors.accent;
      ctx.lineWidth = 2;
      ctx.strokeRect(x + 1, y + 1, Math.max(0, w - 2), Math.max(0, h - 2));
    }

    if (showCrosshair) {
      ctx.strokeStyle = themeColors.fg;
      ctx.globalAlpha = 0.75;
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 4]);
      const crossX = crosshairX * width;
      const crossY = crosshairY * height;
      ctx.beginPath();
      ctx.moveTo(crossX, 0);
      ctx.lineTo(crossX, height);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(0, crossY);
      ctx.lineTo(width, crossY);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.globalAlpha = 1;
    }
  }, [rows, cols, showCrosshair, crosshairX, crosshairY, plotSize, region, themeColors]);

  // Draw X slice (horizontal cut)
  useEffect(() => {
    if (!showCrosshair) return;
    const canvas = xSliceCanvasRef.current;
    if (!canvas) return;
    const prepared = prepareCanvas(canvas);
    if (!prepared) return;
    const { ctx, width, height } = prepared;
    const padding = { top: 5, bottom: 5, left: 5, right: 5 };
    const plotW = width - padding.left - padding.right;
    const plotH = height - padding.top - padding.bottom;
    ctx.fillStyle = themeColors.surface2;
    ctx.fillRect(0, 0, width, height);

    const rowData = data[crosshairRow];
    ctx.strokeStyle = themeColors.probe;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    let nextSegment = true;
    for (let i = 0; i < rowData.length; i++) {
      const val = rowData[i];
      if (!Number.isFinite(val)) {
        nextSegment = true;
        continue;
      }
      const x = padding.left + ((i + 0.5) / cols) * plotW;
      const y = padding.top + (1 - (val - contrastMin) / contrastWidth) * plotH;
      if (nextSegment) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
      nextSegment = false;
    }
    ctx.stroke();
  }, [data, crosshairRow, cols, contrastMin, contrastMax, showCrosshair, plotSize, contrastWidth, themeColors]);

  // Draw Y slice (vertical cut)
  useEffect(() => {
    if (!showCrosshair) return;
    const canvas = ySliceCanvasRef.current;
    if (!canvas) return;
    const prepared = prepareCanvas(canvas);
    if (!prepared) return;
    const { ctx, width, height } = prepared;
    const padding = { top: 5, bottom: 5, left: 5, right: 5 };
    const plotW = width - padding.left - padding.right;
    const plotH = height - padding.top - padding.bottom;
    ctx.fillStyle = themeColors.surface2;
    ctx.fillRect(0, 0, width, height);

    ctx.strokeStyle = themeColors.drive;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    let nextSegment = true;
    for (let i = 0; i < rows; i++) {
      const val = data[i][crosshairColumn];
      if (!Number.isFinite(val)) {
        nextSegment = true;
        continue;
      }
      const x = padding.left + ((val - contrastMin) / contrastWidth) * plotW;
      const y = padding.top + ((i + 0.5) / rows) * plotH;
      if (nextSegment) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
      nextSegment = false;
    }
    ctx.stroke();
  }, [data, crosshairColumn, rows, contrastMin, contrastMax, showCrosshair, plotSize, contrastWidth, themeColors]);

  // Draw the colorbar with one fill and keep the comparison palette neutral at zero.
  useEffect(() => {
    const canvas = colorbarCanvasRef.current;
    if (!canvas) return;
    const prepared = prepareCanvas(canvas);
    if (!prepared) return;
    const { ctx, width, height } = prepared;
    const stops = 16;
    const gradient = ctx.createLinearGradient(0, 0, 0, height);
    const span = contrastMax - contrastMin;
    const addStop = (t: number, value: number) => {
      const [r, g, b] = scale(value);
      gradient.addColorStop(t, `rgb(${r},${g},${b})`);
    };
    for (let step = 0; step <= stops; step++) {
      const t = step / stops;
      addStop(t, contrastMax - t * span);
    }
    if (colormap === "Diverging" && contrastMin < 0 && contrastMax > 0) addStop(contrastMax / span, 0);
    ctx.fillStyle = gradient;
    ctx.fillRect(0, 0, width, height);
  }, [colormap, scale, contrastMin, contrastMax, plotSize]);

  const colorbarTicks = useMemo(() => [0, 0.25, 0.5, 0.75, 1].map(fraction => ({
    fraction, value: contrastMax - fraction * (contrastMax - contrastMin),
  })), [contrastMax, contrastMin]);

  const cellAt = (event: React.MouseEvent<HTMLCanvasElement>): Cell => {
    const rect = event.currentTarget.getBoundingClientRect();
    const x = (event.clientX - rect.left) / Math.max(1, rect.width);
    const y = (event.clientY - rect.top) / Math.max(1, rect.height);
    return { row: Math.min(rows - 1, Math.max(0, Math.floor(y * rows))),
      column: Math.min(cols - 1, Math.max(0, Math.floor(x * cols))) };
  };

  const crosshair = ({ row, column }: Cell) => {
    setCrosshairX((column + 0.5) / cols);
    setCrosshairY((row + 0.5) / rows);
  };

  const choose = (cell: Cell) => {
    crosshair(cell);
    const index = pointIndices[cell.row]?.[cell.column];
    if (index != null && index !== selectedIndex) onSelect(index);
  };

  const clearRegion = () => {
    setRegion(undefined);
    setRegionAnchor(undefined);
  };

  const selectCorner = (cell: Cell) => {
    setRegion({ start: regionAnchor ?? cell, end: cell });
    setRegionAnchor(regionAnchor ? undefined : cell);
    crosshair(cell);
  };

  const keyboard = (event: React.KeyboardEvent<HTMLCanvasElement>) => {
    if (event.key === "Escape") {
      clearRegion(); setRegionMode(false);
      return;
    }
    const delta = { ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowUp: [-1, 0], ArrowDown: [1, 0] }[event.key];
    if (!delta) return;
    event.preventDefault();
    const previous = { row: crosshairRow, column: crosshairColumn };
    const next = { row: Math.max(0, Math.min(rows - 1, previous.row + delta[0])),
      column: Math.max(0, Math.min(cols - 1, previous.column + delta[1])) };
    cancelPendingPointer();
    setPointer(undefined);
    if (event.shiftKey || regionMode) {
      setRegionAnchor(undefined);
      setRegion({ start: region?.start ?? previous, end: next });
      crosshair(next);
    } else choose(next);
  };

  const autoContrast = () => {
    const p5 = values[Math.floor(values.length * 0.05)];
    const p95 = values[Math.floor(values.length * 0.95)];
    if (p5 !== undefined && p95 !== undefined && p5 < p95) {
      setContrastMin(p5);
      setContrastMax(p95);
    } else {
      setContrastMin(fullMin);
      setContrastMax(fullMax);
    }
  };

  const withUnit = (value: AxisValue | number | undefined, unit: string) => `${formatValue(value, 4)}${unit ? " " + unit : ""}`;
  const hoverValue = hover && data[hover.row]?.[hover.column];

  return (
    <Panel title="2D Heatmap" actions={<LearnButton topic="parameter_sweep" />}>
      <div className="space-y-3 text-xs">
        {controls}
        <div className="flex flex-wrap items-center gap-2">
          <select
            aria-label="Colormap"
            value={colormap}
            onChange={(e) => setColormap(e.target.value as Colormap)}
            className="min-w-0 max-w-full rounded border border-[var(--border)] bg-[var(--panel)] px-2 py-1"
          >
            {COLORMAP_NAMES.map(cm => (
              <option key={cm} value={cm}>{cm}</option>
            ))}
          </select>
          <button type="button" aria-pressed={transposed} onClick={onTranspose} className={toggle}>
            Transpose
          </button>
          <button type="button" aria-pressed={showCrosshair} onClick={() => setShowCrosshair(!showCrosshair)} className={toggle}>
            Cross-sections
          </button>
          <button type="button" aria-pressed={interpolate} onClick={() => setInterpolate(!interpolate)} className={toggle}>
            Smooth
          </button>
          <button type="button" aria-pressed={regionMode} onClick={() => { setRegionMode(!regionMode); setRegionAnchor(undefined); }} className={toggle}>
            Inspect region
          </button>
        </div>
        {regionMode ? <p className="text-[var(--muted)]">
          {regionAnchor ? "Select the opposite corner." : "Select two opposite corners or drag across the points."}
        </p> : <p className="heatmap-touch-hint text-[var(--muted)]">Tap a cell to inspect its recorded point.</p>}

        <div className="space-y-1">
          <p className="break-words text-[0.6875rem] text-[var(--muted)]">Y: {yLabel} <span aria-hidden="true">↑</span></p>
          <div className="flex items-start">
            {showCrosshair && (
              <div className="mr-2 hidden w-8 shrink-0 sm:block md:w-12">
                <canvas
                  ref={ySliceCanvasRef}
                  aria-label="Vertical cross-section"
                  className="w-full rounded border border-[var(--border)] h-[220px] md:h-[260px]"
                />
              </div>
            )}
            <div className="h-[220px] shrink-0 py-px md:h-[260px]" style={{ width: yTickWidth + 7 }}>
              <div className="relative h-full font-mono text-[0.625rem] text-[var(--muted)]" role="group" aria-label={`${yLabel} ticks`}>
                {yTicks.map(tick => (
                  <span key={tick.index} title={String(yValues[tick.index])} style={{ top: `${tick.position * 100}%` }}
                    className="absolute inset-x-0 flex -translate-y-1/2 items-center justify-end gap-1">
                    <span className="truncate">{tick.label}</span>
                    <span className="w-[3px] shrink-0 border-t border-current" aria-hidden="true" />
                  </span>
                ))}
              </div>
            </div>

            <div className="flex-1 min-w-0">
              <div className="relative">
                <canvas
                  ref={mainCanvasRef}
                  aria-label="2D sweep heatmap"
                  role="img"
                  tabIndex={0}
                  aria-description="Arrow keys move the crosshair. Shift plus arrow keys select a region."
                  className="block w-full rounded border border-[var(--border)] cursor-crosshair h-[220px] md:h-[260px]"
                  style={{ touchAction: regionMode ? "none" : "pan-y" }}
                  onKeyDown={keyboard}
                  onClick={event => {
                    if (suppressClick.current) { suppressClick.current = false; return; }
                    const cell = cellAt(event);
                    if (regionMode) selectCorner(cell);
                    else choose(cell);
                  }}
                  onPointerDown={event => {
                    if (event.button !== 0) return;
                    suppressClick.current = false;
                    const start = cellAt(event);
                    gesture.current = { pointer: event.pointerId, start, moved: false };
                    event.currentTarget.setPointerCapture(event.pointerId);
                  }}
                  onPointerMove={event => {
                    const rect = event.currentTarget.getBoundingClientRect();
                    const relX = event.clientX - rect.left;
                    const relY = event.clientY - rect.top;
                    const cell: Cell = {
                      row: Math.min(rows - 1, Math.max(0, Math.floor((relY / Math.max(1, rect.height)) * rows))),
                      column: Math.min(cols - 1, Math.max(0, Math.floor((relX / Math.max(1, rect.width)) * cols))),
                    };
                    if (event.pointerType !== "touch") {
                      pendingPointerRef.current = { x: relX, y: relY, cell };
                      if (pointerRafRef.current === null) {
                        pointerRafRef.current = requestAnimationFrame(() => {
                          pointerRafRef.current = null;
                          setPointer(pendingPointerRef.current);
                        });
                      }
                    }
                    const active = gesture.current;
                    if (!active || active.pointer !== event.pointerId) return;
                    active.moved ||= cell.row !== active.start.row || cell.column !== active.start.column;
                    if (!active.moved) return;
                    if (regionMode) setRegion({ start: active.start, end: cell });
                    else crosshair(cell);
                  }}
                  onPointerUp={event => {
                    const active = gesture.current;
                    if (!active || active.pointer !== event.pointerId) return;
                    gesture.current = undefined;
                    if (!active.moved) return;
                    const cell = cellAt(event);
                    suppressClick.current = true;
                    if (regionMode) {
                      setRegionAnchor(undefined);
                      setRegion({ start: active.start, end: cell });
                    }
                    else choose(cell);
                  }}
                  onPointerCancel={event => {
                    if (gesture.current?.pointer === event.pointerId) gesture.current = undefined;
                    cancelPendingPointer();
                    setPointer(undefined);
                  }}
                  onPointerLeave={() => {
                    cancelPendingPointer();
                    setPointer(undefined);
                  }}
                />
                <canvas ref={overlayCanvasRef} aria-hidden="true"
                  className="pointer-events-none absolute inset-0 block size-full rounded border border-transparent" />
                {hover && pointer && (
                  <div aria-hidden="true" className="heatmap-tooltip" style={{
                    left: Math.min(pointer.x + 14, Math.max(0, plotSize.width - 180)),
                    top: pointer.y > 72 ? pointer.y - 66 : pointer.y + 16,
                  }}>
                    <div><span>{xAxis.name || "X"}</span>{withUnit(xValues[hover.column], xAxis.unit)}</div>
                    <div><span>{yAxis.name || "Y"}</span>{withUnit(yValues[hover.row], yAxis.unit)}</div>
                    <div><span>{valueLabel || "Value"}</span><strong>{formatValue(hoverValue)}</strong></div>
                  </div>
                )}
              </div>
              <div className="relative mx-px h-5 font-mono text-[0.625rem] text-[var(--muted)]" role="group" aria-label={`${xLabel} ticks`}>
                {xTicks.map(tick => {
                  const center = tick.position * plotSize.width;
                  const left = Math.max(0, Math.min(plotSize.width - xTickWidth, center - xTickWidth / 2));
                  return <div key={tick.index} title={String(xValues[tick.index])}>
                    <span className="absolute top-0 h-1 border-l border-current" style={{ left: `${tick.position * 100}%` }} aria-hidden="true" />
                    <span className="absolute top-1 truncate text-center" style={{ left, width: xTickWidth }}>{tick.label}</span>
                  </div>;
                })}
              </div>
              {showCrosshair && (
                <canvas
                  ref={xSliceCanvasRef}
                  aria-label="Horizontal cross-section"
                  className="block w-full rounded border border-[var(--border)] h-[40px] sm:h-[50px]"
                />
              )}
              <p className="mt-1 break-words text-center text-[0.6875rem] text-[var(--muted)]">X: {xLabel} <span aria-hidden="true">→</span></p>
            </div>

            <div className="heatmap-colorbar ml-2 shrink-0">
              <canvas
                ref={colorbarCanvasRef}
                aria-label="Color scale"
                className="w-3.5 rounded-sm border border-[var(--border)] h-[220px] md:h-[260px]"
              />
              <div className="relative h-[220px] md:h-[260px]" aria-hidden="true">
                {colorbarTicks.map(tick => (
                  <span key={tick.fraction} className="heatmap-colorbar__tick" style={{ top: `${tick.fraction * 100}%` }}>
                    {formatValue(tick.value, 3)}
                  </span>
                ))}
              </div>
              <p className="heatmap-colorbar__title" title={valueLabel || "Value"}>{valueLabel || "Value"}</p>
            </div>
          </div>
        </div>

        <div className="rounded-md border border-[var(--border)] p-2 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-1">
            <span className="text-[var(--muted)]">Contrast</span>
            <div className="flex gap-1">
              <button type="button" onClick={autoContrast} className="pl-button pl-button--sm">
                Auto
              </button>
              <button type="button" onClick={() => { setContrastMin(fullMin); setContrastMax(fullMax); }} className="pl-button pl-button--sm">
                Full
              </button>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <span className="text-[var(--muted)] w-8">Min</span>
            <input
              type="range"
              aria-label="Minimum contrast"
              min={fullMin}
              max={fullMax}
              step={contrastStep}
              value={contrastMin}
              onChange={(e) => setContrastMin(Math.min(contrastMax - contrastStep, Number(e.target.value)))}
              className="h-[24px] min-w-0 flex-1 accent-[var(--accent)]"
            />
            <span className="min-w-[6ch] text-right font-mono">{formatValue(contrastMin, 4)}</span>
          </div>
          <div className="flex items-center gap-2">
            <span className="text-[var(--muted)] w-8">Max</span>
            <input
              type="range"
              aria-label="Maximum contrast"
              min={fullMin}
              max={fullMax}
              step={contrastStep}
              value={contrastMax}
              onChange={(e) => setContrastMax(Math.max(contrastMin + contrastStep, Number(e.target.value)))}
              className="h-[24px] min-w-0 flex-1 accent-[var(--accent)]"
            />
            <span className="min-w-[6ch] text-right font-mono">{formatValue(contrastMax, 4)}</span>
          </div>
        </div>

        <div role="status" aria-atomic="true" className="sr-only">
          {showCrosshair && <>
            {xAxis.name || "X"} {withUnit(xValues[crosshairColumn], xAxis.unit)}, {yAxis.name || "Y"} {withUnit(yValues[crosshairRow], yAxis.unit)}.
            {" "}{valueLabel || "Value"} {formatValue(data[crosshairRow]?.[crosshairColumn])}.
          </>}
          {summary && <>
            {" "}Selected region: {summary.count} {summary.count === 1 ? "point" : "points"}.
            {summary.count > 0 && ` Mean ${formatValue(summary.mean)}, minimum ${formatValue(summary.minimum)}, maximum ${formatValue(summary.maximum)}.`}
          </>}
        </div>
        {(showCrosshair || hover) && (
          <div className="flex flex-wrap gap-x-3 gap-y-1 text-[0.625rem] text-[var(--muted)]">
            <span className="min-w-0 break-words">X = <span className="font-mono text-[var(--text)]">{formatValue(xValues[cursor.column], 4)}</span></span>
            <span className="min-w-0 break-words">Y = <span className="font-mono text-[var(--text)]">{formatValue(yValues[cursor.row], 4)}</span></span>
            <span className="min-w-0 break-words">{hover ? "Value under pointer" : "Value at crosshair"} <span className="font-mono text-[var(--text)]">{formatValue(data[cursor.row]?.[cursor.column])}</span></span>
          </div>
        )}
        {summary && <div className="flex flex-wrap items-center gap-2 rounded-md border border-[var(--border)] p-2" role="region" aria-label="Selected heatmap region">
          <span>{summary.count} {summary.count === 1 ? "point" : "points"}</span>
          {summary.count > 0 && <span className="text-[var(--muted)]">
            Mean {formatValue(summary.mean)} · Min {formatValue(summary.minimum)} · Max {formatValue(summary.maximum)}
          </span>}
          {summary.peak !== null && <button type="button" className="pl-button pl-button--sm"
            onClick={() => { if (summary.peak !== null) onSelect(summary.peak); }}>Open peak point</button>}
          <button type="button" className="pl-button pl-button--sm" onClick={clearRegion}>Clear region</button>
        </div>}
      </div>
    </Panel>
  );
};

export default memo(Heatmap);
