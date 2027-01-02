// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { memo, useEffect, useId, useLayoutEffect, useMemo, useRef, useState, type CSSProperties, type KeyboardEvent, type MouseEvent,
  type PointerEvent } from "react";
import type { ScheduleEvent } from "../pulseCompiler";
import { eventLabel, hitInstruction, layoutSchedule, nearestInstruction, type GanttItem, type GanttLane } from "./scheduleLayout";
import { clampHeight, initialHeight, keepHeight, linkedHeight, MAX_SCHEDULE_HEIGHT, MIN_SCHEDULE_HEIGHT, type ScheduleHeight } from "./scheduleHeight";
import "./gantt.css";

const OVERVIEW_THRESHOLD = 2000;
const OVERVIEW_WIDTH = 1000;
const HEIGHT_STEP = 16;


function barStyle(item: GanttItem, end: number) {
  const width = item.width / end * 100;
  return { "--gantt-row": item.row, left: `${item.start / end * 100}%`,
    width: width === 0 ? undefined : `max(3px, ${width}%)` } as CSSProperties;
}

function barClass(item: GanttItem, linked: boolean) {
  return `pl-gantt__bar-item ${item.toneClass}${item.width === 0 ? " is-instant" : ""}${linked ? " is-linked" : ""}`;
}

// Each tone is one path per lane, so a dense schedule doesn't need one DOM node per event.
// The real focusable button is rendered above the overview; hit testing uses the sorted rows.
const LaneOverview = memo(function LaneOverview({ lane, end }: { lane: GanttLane; end: number }) {
  const paths = useMemo(() => {
    const byTone = new Map<string, string[]>();
    type Span = { start: number; end: number };
    function append(tone: string, span: Span, row: number) {
      let path = byTone.get(tone);
      if (!path) { path = []; byTone.set(tone, path); }
      const width = (span.end - span.start).toFixed(3);
      path.push(`M${span.start.toFixed(3)} ${row + 0.08}h${width}v0.84h-${width}z`);
    }
    for (const [row, items] of lane.rows.entries()) {
      const tails = new Map<string, Span>();
      for (const item of items) {
        const x = item.start / end * OVERVIEW_WIDTH;
        const right = x + Math.max(1, item.width / end * OVERVIEW_WIDTH);
        const tail = tails.get(item.toneClass);
        // At overview scale, touching spans of the same tone can share a shape.
        // This also bounds paint work when thousands of subpixel bars overlap.
        if (tail && x <= tail.end) {
          tail.end = Math.max(tail.end, right);
        } else {
          if (tail) append(item.toneClass, tail, row);
          tails.set(item.toneClass, { start: x, end: right });
        }
      }
      for (const [tone, tail] of tails) append(tone, tail, row);
    }
    return Array.from(byTone, ([tone, parts]) => ({ tone, path: parts.join("") }));
  }, [lane, end]);
  return <svg className="pl-gantt__overview" aria-hidden="true" focusable="false"
    viewBox={`0 0 ${OVERVIEW_WIDTH} ${lane.rows.length}`} preserveAspectRatio="none">
    {paths.map(({ tone, path }) => <path key={tone} className={tone} d={path} />)}
  </svg>;
});

function overviewHit(event: MouseEvent<HTMLDivElement>, lane: GanttLane, end: number) {
  const rect = event.currentTarget.getBoundingClientRect();
  if (!rect.width || !rect.height) return undefined;
  const row = Math.floor((event.clientY - rect.top) / rect.height * lane.rows.length);
  const items = lane.rows[row];
  if (!items) return undefined;
  return hitInstruction(items, (event.clientX - rect.left) / rect.width * end, 3 / rect.width * end);
}

function ScheduleGantt({ events, linked, onLink, onPick, compact }: {
  events: ScheduleEvent[]; linked: number | null; onLink: (index: number | null) => void; onPick: (index: number) => void; compact?: boolean;
}) {
  const helpId = useId();
  const [open, setOpen] = useState(true);
  const [active, setActive] = useState<number | null>(null);
  const pendingFocus = useRef<number | null>(null);
  const body = useRef<HTMLDivElement>(null);
  const pointerPick = useRef<{ lane: number; index: number | null } | null>(null);
  const [height, setHeight] = useState<ScheduleHeight | undefined>(initialHeight);
  const drag = useRef<{ pointer: number; y: number; height: number } | null>(null);
  const bodyId = useId();
  // A link opened in this page (a hash change) may ask for another height.
  useEffect(() => {
    const follow = () => {
      const height = linkedHeight();
      if (height !== undefined) setHeight(height);
    };
    window.addEventListener("hashchange", follow);
    return () => window.removeEventListener("hashchange", follow);
  }, []);
  const { lanes, count, end, positions } = useMemo(() => layoutSchedule(events), [events]);
  const activeIndex = active !== null && positions.has(active) ? active : lanes[0]?.chronological[0]?.index;
  const activePosition = activeIndex === undefined ? undefined : positions.get(activeIndex);
  const large = count > OVERVIEW_THRESHOLD;

  useLayoutEffect(() => {
    if (pendingFocus.current === null) return;
    body.current?.querySelector<HTMLButtonElement>(`[data-gantt-index="${pendingFocus.current}"]`)?.focus();
    pendingFocus.current = null;
  }, [activeIndex]);

  if (!count) return null;
  const linkedEvent = linked === null ? undefined : events[linked];
  const linkedPosition = linked === null ? undefined : positions.get(linked);
  const instructionPicker = compact && count <= 256;

  function focusItem(index: number) {
    if (index === activeIndex) {
      body.current?.querySelector<HTMLButtonElement>(`[data-gantt-index="${index}"]`)?.focus();
      return;
    }
    pendingFocus.current = index;
    setActive(index);
  }

  function navigate(event: KeyboardEvent<HTMLDivElement>) {
    const element = (event.target as HTMLElement).closest<HTMLButtonElement>("[data-gantt-index]");
    if (!element || event.altKey || event.ctrlKey || event.metaKey) return;
    const current = positions.get(Number(element.dataset.ganttIndex));
    if (!current) return;
    const { lane, position } = current;
    const items = lanes[lane].chronological;
    const item = items[position];
    let next: GanttItem | undefined;
    switch (event.key) {
      case "ArrowLeft": next = items[position - 1]; break;
      case "ArrowRight": next = items[position + 1]; break;
      case "ArrowUp": case "ArrowDown": {
        const adjacent = lanes[lane + (event.key === "ArrowUp" ? -1 : 1)];
        if (adjacent) next = nearestInstruction(adjacent.chronological, item.start);
        break;
      }
      case "Home": next = lanes[0].chronological[0]; break;
      case "End": {
        const last = lanes[lanes.length - 1].chronological;
        next = last[last.length - 1];
        break;
      }
      default: return;
    }
    event.preventDefault();
    if (next) focusItem(next.index);
  }

  function resize(next: ScheduleHeight) {
    setHeight(next);
    keepHeight(next);
  }

  const shownHeight = () => body.current?.getBoundingClientRect().height ?? MIN_SCHEDULE_HEIGHT;

  function resizeByKey(event: KeyboardEvent<HTMLDivElement>) {
    const step = event.shiftKey ? HEIGHT_STEP * 4 : HEIGHT_STEP;
    switch (event.key) {
      case "ArrowUp": resize(clampHeight(shownHeight() - step)); break;
      case "ArrowDown": resize(clampHeight(shownHeight() + step)); break;
      case "Home": resize(MIN_SCHEDULE_HEIGHT); break;
      case "End": resize("fit"); break;
      default: return;
    }
    event.preventDefault();
  }

  function startResize(event: PointerEvent<HTMLDivElement>) {
    if (event.button > 0) return;
    event.preventDefault();
    event.currentTarget.setPointerCapture?.(event.pointerId);
    drag.current = { pointer: event.pointerId, y: event.clientY, height: shownHeight() };
  }

  function moveResize(event: PointerEvent<HTMLDivElement>) {
    const start = drag.current;
    if (start?.pointer === event.pointerId) setHeight(clampHeight(start.height + event.clientY - start.y));
  }

  function endResize(event: PointerEvent<HTMLDivElement>) {
    if (drag.current?.pointer !== event.pointerId) return;
    drag.current = null;
    if (typeof height === "number") keepHeight(height);
  }

  const bodyStyle: CSSProperties | undefined = height === "fit" ? { maxHeight: "none" }
    : height === undefined ? undefined : { height, maxHeight: "none" };

  function renderBar(item: GanttItem) {
    return <button key={item.index} type="button" data-gantt-index={item.index}
      tabIndex={item.index === activeIndex ? 0 : -1}
      className={`${barClass(item, linked === item.index)}${large ? " pl-gantt__overview-active" : ""}`}
      style={barStyle(item, end)} aria-label={item.ariaLabel}
      onPointerEnter={() => onLink(item.index)} onFocus={() => { setActive(item.index); onLink(item.index); }}
      onClick={() => { setActive(item.index); onPick(item.index); }}>
      <span className="pl-gantt__label">{item.label}</span>
    </button>;
  }

  return <section className="pl-gantt" aria-label="Schedule Gantt">
    <header className="pl-gantt__bar">
      <button type="button" className="pl-gantt__toggle" aria-expanded={open} onClick={() => setOpen(!open)}>Schedule</button>
      <span className="pl-gantt__meta">{count} timed {count === 1 ? "instruction" : "instructions"} · {lanes.length} {lanes.length === 1 ? "channel" : "channels"} · {Number(end.toPrecision(6))} ns</span>
      <span className="pl-gantt__hint" role="status">{linkedEvent
        ? `${eventLabel(linkedEvent)} · ${linkedEvent.channel ?? "program"} · ${linkedEvent.start_ns} ns${linkedEvent.duration_ns ? ` + ${linkedEvent.duration_ns} ns` : ""}`
        : instructionPicker ? "" : "Inspect a scheduled instruction"}</span>
    </header>
    <span id={helpId} className="sr-only">Use the arrow keys to move between instructions and channels, Home and End to jump, and Enter to select.</span>
    {open && <div ref={body} id={bodyId} className="pl-gantt__body" style={bodyStyle} role="toolbar" aria-label="Scheduled instructions" aria-describedby={helpId}
      onKeyDown={navigate}
      onBlur={event => { if (!event.currentTarget.contains(event.relatedTarget)) onLink(null); }}
      onPointerLeave={() => onLink(body.current?.contains(document.activeElement) ? activeIndex ?? null : null)}>
      {lanes.map((lane, laneIndex) => {
        const { name, instructions, rows } = lane;
        const activeItem = activePosition?.lane === laneIndex ? lane.chronological[activePosition.position] : undefined;
        const linkedItem = linkedPosition?.lane === laneIndex ? lane.chronological[linkedPosition.position] : undefined;
        return <div key={name} className="pl-gantt__lane">
          <span className="pl-gantt__lane-name" title={name}>{name}</span>
          <div className={`pl-gantt__track${rows.length > 1 ? " is-stacked" : ""}`} style={{ "--gantt-rows": rows.length } as CSSProperties}
            onPointerMove={large ? event => {
              if ((event.target as Element).closest("[data-gantt-index]")) return;
              const index = overviewHit(event, lane, end)?.index ?? null;
              if (index !== linked) onLink(index);
            } : undefined}
            onPointerDown={large ? event => {
              if (event.button !== 0 || (event.target as Element).closest("[data-gantt-index]")) {
                pointerPick.current = null;
                return;
              }
              // Click coordinates may be rounded to integers in the browser: keep the
              // pointer's subpixel position so a dense bar is picked as it was hovered.
              pointerPick.current = { lane: laneIndex, index: overviewHit(event, lane, end)?.index ?? null };
            } : undefined}
            onPointerCancel={large ? () => { pointerPick.current = null; } : undefined}
            onClick={large ? event => {
              const pick = pointerPick.current;
              pointerPick.current = null;
              if ((event.target as Element).closest("[data-gantt-index]")) return;
              const index = pick?.lane === laneIndex ? pick.index : overviewHit(event, lane, end)?.index;
              if (index !== null && index !== undefined) { focusItem(index); onPick(index); }
            } : undefined}>
            {large ? <>
              <LaneOverview lane={lane} end={end} />
              {linkedItem && linkedItem.index !== activeIndex && <div aria-hidden="true"
                className={`${barClass(linkedItem, true)} pl-gantt__overview-highlight`} style={barStyle(linkedItem, end)} />}
              {activeItem && renderBar(activeItem)}
            </> : instructions.map(renderBar)}
          </div>
        </div>;
      })}
    </div>}
    {open && <div className="pl-gantt__foot">
      <div className="pl-gantt__resize" role="separator" aria-orientation="horizontal" tabIndex={0}
        aria-label="Resize the schedule" aria-controls={bodyId} aria-valuemin={MIN_SCHEDULE_HEIGHT} aria-valuemax={MAX_SCHEDULE_HEIGHT}
        aria-valuenow={typeof height === "number" ? height : undefined}
        aria-valuetext={height === "fit" ? "All rows" : typeof height === "number" ? `${height} pixels` : "Default height"}
        onKeyDown={resizeByKey} onPointerDown={startResize} onPointerMove={moveResize}
        onPointerUp={endResize} onPointerCancel={endResize} onDoubleClick={() => resize("fit")} />
      <button type="button" className="pl-gantt__fit" aria-pressed={height === "fit"} onClick={() => resize("fit")}>Fit rows</button>
    </div>}
    {open && instructionPicker && <div className="pl-gantt__picker">
      <select aria-label="Scheduled instruction" value={linked ?? ""} onChange={event => onPick(Number(event.currentTarget.value))}>
        <option value="" disabled>Inspect an instruction</option>
        {lanes.flatMap(({ name, instructions }) => instructions.map(({ event, index, label }) =>
          <option key={index} value={index}>{index + 1}. {label} · {name} · {event.start_ns} ns</option>,
        ))}
      </select>
    </div>}
  </section>;
}

export default memo(ScheduleGantt);
