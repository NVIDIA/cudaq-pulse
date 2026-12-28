// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useRef, useState } from "react";
import { useCanvasResize } from "../../hooks/useCanvasResize";
import { useCanvasZoom } from "../../hooks/useCanvasZoom";
import { useExperimentStore } from "../../stores/experimentStore";
import { getCssVar } from "../../utils/themeColors";
import { broadcastQudits, formatValue, operationTone, type RecordedTimeline, type ScheduleEvent } from "./recordedTypes";

const MONO = "'JetBrains Mono', monospace";
const AXIS_HEIGHT = 26;
const TIER_HEIGHT = 23;
const DAC_SUBTICKS = 4;
const buttonStyle = "rounded border border-[var(--pl-line)] bg-[var(--pl-surface-0)] px-2 py-1 text-[11px] text-[var(--pl-fg)] hover:border-[var(--pl-accent)] disabled:opacity-40";

interface TimelineProps {
  timeline: RecordedTimeline;
  selection?: ScheduleEvent;
  onSelect: (index: number) => void;
}

interface HitArea {
  event: ScheduleEvent;
  x: number;
  y: number;
  end: number;
}

function bounded(value: number, min: number, max: number) {
  return Math.max(min, Math.min(value, max));
}

function timeTicks(start: number, span: number, count: number) {
  const interval = span / count;
  const magnitude = 10 ** Math.floor(Math.log10(interval));
  const step = ([1, 2, 2.5, 5, 10].find(candidate => candidate * magnitude >= interval) ?? 10) * magnitude;
  if (!step) return [start];
  const first = Math.ceil(start / step - 1e-9);
  const end = start + span;
  return Array.from({ length: count + 2 }, (_, index) => (first + index) * step)
    .filter(tick => tick <= end + step * 1e-9);
}

function displayLabel(event: ScheduleEvent) {
  const broadcast = broadcastQudits(event);
  return broadcast ? `${event.label} · broadcast ${broadcast}` : event.label;
}

const TimelineCanvas = ({ timeline, selection, onSelect }: TimelineProps) => {
  const { canvasRef, dimensions, prepareCanvas } = useCanvasResize();
  const { zoom, setZoom } = useCanvasZoom(canvasRef);
  const theme = useExperimentStore(state => state.theme);
  const hitAreas = useRef<HitArea[]>([]);
  const drag = useRef<{ pointer: number; x: number; start: number; moved: boolean } | null>(null);
  const plotWidth = useRef(1);
  const [pan, setPan] = useState(0);
  const [hovered, setHovered] = useState<ScheduleEvent>();
  const [dragging, setDragging] = useState(false);
  const [showDacGrid, setShowDacGrid] = useState(true);
  const total = timeline.max - timeline.min;
  const factor = Math.max(1, zoom);
  const maxPan = 1 - 1 / factor;
  const visibleStart = timeline.min + bounded(pan, 0, maxPan) * total;
  const visibleSpan = total / factor;
  const height = Math.max(132, AXIS_HEIGHT + timeline.lanes.reduce((sum, lane) => sum + lane.tiers * TIER_HEIGHT + 8, 0) + 3);

  useEffect(() => {
    const ctx = prepareCanvas();
    if (!ctx) return;
    const { width, height } = dimensions;
    const gutter = Math.round(bounded(width * 0.15, 66, 150));
    const right = width - 15;
    plotWidth.current = Math.max(1, right - gutter);
    const mapTime = (time: number) => gutter + (time - visibleStart) * plotWidth.current / visibleSpan;
    const bg = getCssVar("--pl-surface-0", "#0c0e10");
    const panel = getCssVar("--pl-surface-1", "#131619");
    const border = getCssVar("--pl-line", "#2a3137");
    const muted = getCssVar("--pl-fg-muted", "#a3adb4");
    const foreground = getCssVar("--pl-fg", "#e8ecef");
    hitAreas.current = [];

    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, width, height);
    ctx.fillStyle = panel;
    ctx.fillRect(0, 0, gutter, height);
    ctx.fillRect(gutter, 0, width, AXIS_HEIGHT);
    ctx.strokeStyle = border;
    ctx.strokeRect(0.5, AXIS_HEIGHT + 0.5, width, height);
    ctx.strokeRect(gutter + 0.5, 0.5, width - gutter, height);
    ctx.font = `10px ${MONO}`;
    ctx.fillStyle = muted;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(`Time (${timeline.unit})`, 8, AXIS_HEIGHT / 2, gutter - 15);

    const ticks = timeTicks(visibleStart, visibleSpan, bounded(Math.floor(plotWidth.current / 82), 2, 12));
    const subStep = ticks.length >= 2 ? (ticks[1] - ticks[0]) / DAC_SUBTICKS : 0;
    if (showDacGrid && subStep > 0) {
      ctx.save();
      ctx.setLineDash([2, 3]);
      ctx.globalAlpha = 0.6;
      ctx.strokeStyle = border;
      // Bound by the visible tick count even when absolute times have large offsets.
      const firstStep = Math.ceil(visibleStart / subStep - 1e-9);
      const stepCount = Math.ceil(visibleSpan / subStep) + 1;
      for (let offset = 0; offset < stepCount; offset++) {
        const step = firstStep + offset;
        if (step * subStep > visibleStart + visibleSpan) break;
        if (step % DAC_SUBTICKS === 0) continue;
        const x = Math.round(mapTime(step * subStep)) + 0.5;
        if (x <= gutter || x >= right) continue;
        ctx.beginPath();
        ctx.moveTo(x, AXIS_HEIGHT);
        ctx.lineTo(x, height);
        ctx.stroke();
      }
      ctx.restore();
    }
    for (const time of ticks) {
      const x = mapTime(time);
      ctx.strokeStyle = border;
      ctx.beginPath();
      ctx.moveTo(x, AXIS_HEIGHT);
      ctx.lineTo(x, height);
      ctx.stroke();
      ctx.textAlign = x - gutter < 20 ? "left" : right - x < 20 ? "right" : "center";
      ctx.fillStyle = muted;
      ctx.fillText(formatValue(time), Math.max(x, gutter + 3), AXIS_HEIGHT / 2);
    }

    let y = AXIS_HEIGHT;
    for (const lane of timeline.lanes) {
      const laneHeight = lane.tiers * TIER_HEIGHT + 8;
      ctx.textAlign = "left";
      ctx.font = `bold 10px ${MONO}`;
      ctx.fillStyle = foreground;
      ctx.fillText(lane.label, 8, y + laneHeight / 2, gutter - 16);
      ctx.strokeStyle = border;
      ctx.beginPath();
      ctx.moveTo(0, y + laneHeight);
      ctx.lineTo(width, y + laneHeight);
      ctx.stroke();

      ctx.save();
      ctx.beginPath();
      ctx.rect(gutter, y, plotWidth.current, laneHeight);
      ctx.clip();
      for (const { event, tier } of lane.events) {
        const x = mapTime(event.start!);
        const span = Math.max(event.duration === 0 ? 4 : 6, mapTime(event.start! + (event.duration ?? 0)) - x);
        if (x + span < gutter || x > right) continue;
        const rowY = y + tier * TIER_HEIGHT + 5;
        const tone = operationTone(event.kind);
        const selected = selection?.index === event.index;
        ctx.fillStyle = tone + (selected ? "60" : "33");
        ctx.fillRect(x, rowY, span, 17);
        ctx.strokeStyle = selected ? foreground : tone;
        ctx.lineWidth = selected ? 2 : 1;
        ctx.setLineDash(event.conditions.length ? [4, 2] : []);
        ctx.strokeRect(x + 0.5, rowY + 0.5, span, 17);
        ctx.setLineDash([]);
        ctx.lineWidth = 1;
        const labelWidth = Math.min(x + span, right) - Math.max(x, gutter);
        if (labelWidth > 32) {
          ctx.fillStyle = foreground;
          ctx.font = `10px ${MONO}`;
          ctx.textAlign = "left";
          ctx.fillText(displayLabel(event), Math.max(x, gutter) + 5, rowY + 9, labelWidth - 8);
        }
        hitAreas.current.push({ event, x: Math.max(gutter, x), y: rowY, end: Math.min(right, x + span) });
      }
      ctx.restore();
      y += laneHeight;
    }

    if (selection?.start !== undefined && selection.unit === timeline.unit) {
      const x = mapTime(selection.start);
      if (x >= gutter && x <= right) {
        ctx.strokeStyle = getCssVar("--pl-danger-fill", "#e5484d");
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(x + 0.5, AXIS_HEIGHT);
        ctx.lineTo(x + 0.5, height);
        ctx.stroke();
      }
    }
  }, [dimensions, prepareCanvas, selection, showDacGrid, theme, timeline, visibleSpan, visibleStart]);

  function changeZoom(next: number) {
    const anchor = bounded(pan, 0, maxPan) + 1 / (2 * factor);
    const value = bounded(next, 1, 4);
    setZoom(value);
    setPan(bounded(anchor - 1 / (2 * value), 0, 1 - 1 / value));
    setHovered(undefined);
  }

  function hit(event: React.PointerEvent<HTMLCanvasElement>) {
    const bounds = event.currentTarget.getBoundingClientRect();
    const x = event.clientX - bounds.left;
    const y = event.clientY - bounds.top;
    return hitAreas.current.find(area => x >= area.x && x <= area.end && y >= area.y && y <= area.y + 17)?.event;
  }

  return (
    <div className="border-t border-[var(--border)]">
      <div className="flex flex-wrap items-center gap-2 border-b border-[var(--border)] px-3 py-2 text-[10px]">
        <button type="button" className={buttonStyle} onClick={() => changeZoom(1)}>Fit</button>
        <button type="button" className={buttonStyle} aria-label="Zoom out pulse timeline" disabled={factor <= 1} onClick={() => changeZoom(factor / 1.5)}>−</button>
        <span className="font-mono text-[var(--muted)]" aria-live="polite">{formatValue(factor)}×</span>
        <button type="button" className={buttonStyle} aria-label="Zoom in pulse timeline" disabled={factor >= 4} onClick={() => changeZoom(factor * 1.5)}>+</button>
        <button type="button" aria-pressed={showDacGrid} onClick={() => setShowDacGrid(shown => !shown)}
          title={`Dashed DAC sub-grid, ${DAC_SUBTICKS} divisions per major tick`}
          className={`${buttonStyle} ${showDacGrid ? "border-[var(--pl-accent-line)] bg-[var(--pl-accent-soft)] text-[var(--pl-accent-fg)]" : ""}`}>DAC grid</button>
        {factor > 1 && <label className="flex items-center gap-1.5 text-[var(--muted)]">
          Pan <input type="range" aria-label="Pan pulse timeline" min="0" max={maxPan} step={maxPan / 100} value={bounded(pan, 0, maxPan)}
            onChange={event => setPan(event.currentTarget.valueAsNumber)} className="max-w-24 accent-[var(--accent)]" />
        </label>}
        <span className="hidden text-[var(--muted)] sm:inline">Ctrl/⌘+scroll to zoom · drag to pan</span>
        {timeline.events.some(event => event.conditions.length > 0) && <span className="ml-auto flex items-center gap-1 text-[var(--muted)]">
          <span aria-hidden="true" className="h-2 w-3 rounded-sm border border-dashed border-current" /> Conditional
        </span>}
      </div>
      <div className="max-h-[420px] overflow-y-auto">
        <canvas
          ref={canvasRef}
          className="block w-full"
          style={{ height, cursor: dragging ? "grabbing" : hovered ? "pointer" : factor > 1 ? "grab" : "default", touchAction: "pan-y" }}
          role="img"
          aria-label={`Recorded schedule, ${timeline.lanes.length} channels, ${formatValue(total)} ${timeline.unit}`}
          onPointerDown={event => {
            if (event.button !== 0) return;
            drag.current = { pointer: event.pointerId, x: event.clientX, start: bounded(pan, 0, maxPan), moved: false };
            event.currentTarget.setPointerCapture(event.pointerId);
          }}
          onPointerMove={event => {
            const gesture = drag.current;
            if (gesture && gesture.pointer === event.pointerId && factor > 1) {
              const dx = event.clientX - gesture.x;
              if (Math.abs(dx) > 4) gesture.moved = true;
              if (gesture.moved) {
                setDragging(true);
                setHovered(undefined);
                setPan(bounded(gesture.start - dx / plotWidth.current / factor, 0, maxPan));
                return;
              }
            }
            setHovered(hit(event));
          }}
          onPointerUp={event => {
            const gesture = drag.current;
            drag.current = null;
            setDragging(false);
            if (gesture?.pointer === event.pointerId && !gesture.moved) {
              const clicked = hit(event);
              if (clicked) onSelect(clicked.index);
            }
          }}
          onPointerCancel={() => { drag.current = null; setDragging(false); }}
          onPointerLeave={() => setHovered(undefined)}
        />
      </div>
      <div className="border-t border-[var(--pl-line)] px-3 py-1.5 font-mono text-[11px] tabular-nums text-[var(--pl-fg-muted)]" aria-live="polite">
        {hovered ? `${displayLabel(hovered)} · ${hovered.lane} · start ${formatValue(hovered.start)} ${hovered.unit}${
          hovered.duration !== undefined ? ` · duration ${formatValue(hovered.duration)} ${hovered.unit}` : ""}${hovered.conditions.length ? " · conditional" : ""}` :
          selection ? `Selected #${selection.index} · ${displayLabel(selection)} · ${selection.lane}` : "Select an instruction on the timeline or in the instruction list."}
      </div>
    </div>
  );
};

export default function RecordedPulseTimeline({ timeline, selection, onSelect }: TimelineProps) {
  const [expanded, setExpanded] = useState(true);
  const untimed = timeline.hiddenTiming;
  return (
    <div className="overflow-hidden rounded-lg border border-[var(--border)] bg-[var(--panel)]">
      <button type="button" aria-expanded={expanded} onClick={() => setExpanded(!expanded)}
        className="flex w-full flex-wrap items-center justify-between gap-2 px-4 py-2.5 text-left transition-colors hover:bg-[var(--bg)]/50">
        <span className="flex flex-wrap items-center gap-3">
          <span aria-hidden="true" className="text-[10px] text-[var(--muted)]" style={{ transform: expanded ? "rotate(90deg)" : "" }}>▶</span>
          <span className="text-xs font-bold text-[var(--text)]">Pulse Timeline</span>
          <span className="font-mono text-[10px] text-[var(--muted)]">
            {timeline.events.length} {timeline.events.length === 1 ? "instruction" : "instructions"} · {timeline.lanes.length} timed {timeline.lanes.length === 1 ? "channel" : "channels"}
          </span>
        </span>
        <span className="text-[9px] text-[var(--muted)]">{expanded ? "Collapse" : "Expand"}</span>
      </button>
      {expanded && (timeline.lanes.length > 0 ? <TimelineCanvas timeline={timeline} selection={selection} onSelect={onSelect} /> :
        <p className="border-t border-[var(--border)] p-4 text-xs text-[var(--muted)]">No timed instructions recorded for this selection.</p>)}
      {expanded && untimed > 0 && <p className="border-t border-[var(--border)] p-3 text-xs text-[var(--muted)]">
        {untimed} {untimed === 1 ? "instruction has" : "instructions have"} no comparable timeline position. Inspect them in the instruction list.
      </p>}
    </div>
  );
}
