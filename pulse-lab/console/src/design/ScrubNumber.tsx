// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { forwardRef, useRef, useState, type InputHTMLAttributes, type PointerEvent as ReactPointerEvent } from "react";

type ScrubProps = Omit<InputHTMLAttributes<HTMLInputElement>, "value" | "onChange" | "step" | "min" | "max"> & {
  value: string | number | null | undefined;
  onValueChange: (text: string, number: number) => void;
  step?: number;
  min?: number;
  max?: number;
  unit?: string;
  integer?: boolean;
  /** Pixels of horizontal drag per step. */
  pixelsPerStep?: number;
  onScrubStart?: () => void;
  onScrubEnd?: () => void;
  inputClassName?: string;
};

function decimals(step: number) {
  if (!Number.isFinite(step) || step <= 0) return 0;
  return Math.max(0, Math.min(10, Math.ceil(-Math.log10(step) - 1e-9)));
}

export function formatScrub(value: number, step: number, integer = false) {
  if (integer) return String(Math.round(value));
  const digits = decimals(step);
  return String(Number(value.toFixed(digits)));
}

/**
 * Numeric field that keeps free typing and adds direct manipulation:
 * drag the grip (or the unit) sideways to scrub, Shift ×10, Alt ×0.1; ArrowUp/ArrowDown nudge by one step.
 */
const ScrubNumber = forwardRef<HTMLInputElement, ScrubProps>(function ScrubNumber({
  value, onValueChange, step = 1, min, max, unit, integer, pixelsPerStep = 6, onScrubStart, onScrubEnd,
  className = "", inputClassName = "", disabled, ...input
}, ref) {
  const drag = useRef<{ pointer: number; x: number; origin: number; moved: boolean } | null>(null);
  const [scrubbing, setScrubbing] = useState(false);
  const numeric = typeof value === "number" ? value : Number(value);
  const base = Number.isFinite(numeric) ? numeric : 0;

  function clamp(next: number) {
    let result = next;
    if (min !== undefined) result = Math.max(min, result);
    if (max !== undefined) result = Math.min(max, result);
    return integer ? Math.round(result) : result;
  }

  function emit(next: number, precisionStep = step) {
    const clamped = clamp(next);
    onValueChange(formatScrub(clamped, precisionStep, integer), clamped);
  }

  function factor(event: { shiftKey: boolean; altKey: boolean }) {
    return event.shiftKey ? 10 : event.altKey && !integer ? 0.1 : 1;
  }

  function start(event: ReactPointerEvent<HTMLSpanElement>) {
    if (disabled || event.button !== 0) return;
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    drag.current = { pointer: event.pointerId, x: event.clientX, origin: base, moved: false };
  }

  function move(event: ReactPointerEvent<HTMLSpanElement>) {
    const active = drag.current;
    if (!active || active.pointer !== event.pointerId) return;
    const delta = event.clientX - active.x;
    if (!active.moved && Math.abs(delta) < 2) return;
    if (!active.moved) {
      active.moved = true;
      setScrubbing(true);
      onScrubStart?.();
    }
    const unitStep = step * factor(event);
    emit(active.origin + Math.round(delta / pixelsPerStep) * unitStep, unitStep);
  }

  function end(event: ReactPointerEvent<HTMLSpanElement>) {
    const active = drag.current;
    if (!active || active.pointer !== event.pointerId) return;
    drag.current = null;
    if (active.moved) {
      setScrubbing(false);
      onScrubEnd?.();
    }
  }

  const grip = <span aria-hidden="true" className="pl-scrub__grip" onPointerDown={start} onPointerMove={move}
    onPointerUp={end} onPointerCancel={end} title="Drag sideways to scrub · Shift ×10 · Alt ×0.1">
    <svg width="8" height="14" viewBox="0 0 8 14"><path d="M2 2v10M6 2v10" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" /></svg>
  </span>;

  return <span className={`pl-scrub ${scrubbing ? "is-scrubbing" : ""} ${disabled ? "is-disabled" : ""} ${className}`}>
    {grip}
    <input ref={ref} {...input} disabled={disabled} value={value ?? ""} inputMode={input.inputMode ?? (integer ? "numeric" : "decimal")}
      step={input.type === "number" ? (integer ? 1 : "any") : undefined}
      min={input.type === "number" ? min : undefined} max={input.type === "number" ? max : undefined}
      className={`pl-scrub__input ${inputClassName}`} spellCheck={false} autoComplete="off"
      onChange={event => {
        const text = event.target.value;
        onValueChange(text, Number(text));
      }}
      onKeyDown={event => {
        input.onKeyDown?.(event);
        if (event.defaultPrevented || (event.key !== "ArrowUp" && event.key !== "ArrowDown")) return;
        event.preventDefault();
        const unitStep = step * factor(event);
        emit(base + (event.key === "ArrowUp" ? unitStep : -unitStep), unitStep);
      }} />
    {unit && <span className="pl-scrub__unit" aria-hidden="true" onPointerDown={start} onPointerMove={move}
      onPointerUp={end} onPointerCancel={end}>{unit}</span>}
  </span>;
});

export default ScrubNumber;
