// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useRef, useState, type KeyboardEvent, type PointerEvent as ReactPointerEvent } from "react";
import { formatValue } from "./sweepData";

type Field = "start" | "stop";
type View = { low: number; high: number };

interface AxisRulerProps {
  name: string;
  unit: string;
  start: number;
  stop: number;
  count: number | null;
  log: boolean;
  integer: boolean;
  step: number;
  disabled: boolean;
  onChange: (field: Field, value: number) => void;
}

const MAX_TICKS = 400;

function sampleValues(start: number, stop: number, count: number, log: boolean) {
  if (count === 1) return [start];
  return Array.from({ length: count }, (_, index) => {
    const fraction = index / (count - 1);
    return log ? start * Math.pow(stop / start, fraction) : start + (stop - start) * fraction;
  });
}

/** Track from the padded axis range with one tick per sample and draggable start/stop handles. */
export default function AxisRuler({ name, unit, start, stop, count, log, integer, step, disabled, onChange }: AxisRulerProps) {
  const track = useRef<HTMLDivElement>(null);
  const [drag, setDrag] = useState<{ field: Field; pointer: number; view: View }>();
  const forward = (value: number) => log ? Math.log10(value) : value;
  const inverse = (value: number) => log ? Math.pow(10, value) : value;

  const low = Math.min(forward(start), forward(stop));
  const high = Math.max(forward(start), forward(stop));
  const span = high - low;
  const pad = span > 0 ? span * 0.2 : log ? 0.5 : Math.abs(low) * 0.2 || 1;
  const view = drag?.view ?? { low: low - pad, high: high + pad };
  const position = (value: number) => (forward(value) - view.low) / (view.high - view.low);
  const valueAt = (fraction: number) => inverse(view.low + Math.min(1, Math.max(0, fraction)) * (view.high - view.low));
  const percent = (value: number) => `${Math.min(100, Math.max(0, position(value) * 100))}%`;
  const ticks = count && count <= MAX_TICKS ? sampleValues(start, stop, count, log) : [];
  const viewMin = inverse(view.low), viewMax = inverse(view.high);
  const describe = (value: number) => `${formatValue(value, 6)}${unit ? " " + unit : ""}`;

  function round(value: number) {
    if (integer) return Math.round(value);
    const quantum = Math.max(step, Number.EPSILON);
    return Math.round(value / quantum) * quantum;
  }

  function nudge(field: Field, event: KeyboardEvent<HTMLDivElement>) {
    const direction = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1 }[event.key];
    if (!direction || disabled) return;
    event.preventDefault();
    const current = field === "start" ? start : stop;
    const scale = event.shiftKey ? 10 : 1;
    const next = log ? current * Math.pow(10, direction * 0.01 * scale) : current + direction * step * scale;
    onChange(field, log ? next : round(next));
  }

  function pointerValue(event: ReactPointerEvent<HTMLDivElement>) {
    const rect = track.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0) return undefined;
    return round(valueAt((event.clientX - rect.left) / rect.width));
  }

  const handle = (field: Field, value: number) => (
    <div role="slider" tabIndex={disabled ? -1 : 0} aria-label={`${name} ${field} handle`}
      aria-valuenow={value} aria-valuemin={viewMin} aria-valuemax={viewMax} aria-valuetext={describe(value)}
      aria-orientation="horizontal" aria-disabled={disabled || undefined}
      className={`axis-ruler__handle ${drag?.field === field ? "is-dragging" : ""}`} style={{ left: percent(value) }}
      onKeyDown={event => nudge(field, event)}
      onPointerDown={event => {
        if (disabled || event.button !== 0) return;
        event.preventDefault();
        event.currentTarget.focus();
        event.currentTarget.setPointerCapture(event.pointerId);
        setDrag({ field, pointer: event.pointerId, view });
      }}
      onPointerMove={event => {
        if (drag?.field !== field || drag.pointer !== event.pointerId) return;
        const next = pointerValue(event);
        if (next !== undefined && next !== value) onChange(field, next);
      }}
      onPointerUp={event => { if (drag?.pointer === event.pointerId) setDrag(undefined); }}
      onPointerCancel={() => setDrag(undefined)} />
  );

  return (
    <div ref={track} className="axis-ruler" role="group" aria-label={`${name} range`}>
      <svg className="axis-ruler__track" viewBox="0 0 100 40" preserveAspectRatio="none" aria-hidden="true">
        <line className="axis-ruler__base" x1="0" x2="100" y1="18" y2="18" vectorEffect="non-scaling-stroke" />
        <line className="axis-ruler__span" x1={position(start) * 100} x2={position(stop) * 100} y1="18" y2="18"
          strokeWidth="3" vectorEffect="non-scaling-stroke" />
        {count && count > MAX_TICKS
          ? <rect className="axis-ruler__band" x={Math.min(position(start), position(stop)) * 100} y="11"
            width={Math.abs(position(stop) - position(start)) * 100} height="14" />
          : ticks.map((value, index) => (
            <line key={index} className="axis-ruler__sample" x1={position(value) * 100} x2={position(value) * 100}
              y1="12" y2="24" vectorEffect="non-scaling-stroke" />
          ))}
      </svg>
      {handle("start", start)}
      {handle("stop", stop)}
      <div className="axis-ruler__scale" aria-hidden="true">
        <span>{formatValue(viewMin, 3)}</span>
        <span>{count ? `${count} ${count === 1 ? "point" : "points"}${log ? " · log" : ""}` : ""}</span>
        <span>{formatValue(viewMax, 3)}</span>
      </div>
    </div>
  );
}
