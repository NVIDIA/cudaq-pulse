// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { memo, useMemo, useState, type CSSProperties } from "react";
import type { ScheduleEvent } from "../pulseCompiler";
import "./gantt.css";

function eventLabel(event: ScheduleEvent) {
  return event.operation ?? event.name ?? event.kind ?? event.id ?? "instruction";
}

function tone(kind: string) {
  if (/acq|measure|capture|readout/i.test(kind)) return "acquire";
  if (/probe/i.test(kind)) return "probe";
  if (/wait|sync|barrier|delay/i.test(kind)) return "wait";
  if (/freq|phase|gain|offset|register|set_|shift_/i.test(kind)) return "control";
  return "drive";
}

function ScheduleGantt({ events, linked, onLink, onPick, compact }: {
  events: ScheduleEvent[]; linked: number | null; onLink: (index: number | null) => void; onPick: (index: number) => void; compact?: boolean;
}) {
  const [open, setOpen] = useState(true);
  const { lanes, count, end } = useMemo(() => {
    type GanttItem = {
      event: ScheduleEvent; index: number; start: number; end: number; row: number;
      label: string; toneClass: string; ariaLabel: string; width: number;
    };
    const grouped = new Map<string, GanttItem[]>();
    let count = 0;
    let end = 1;
    for (let index = 0; index < events.length; index++) {
      const event = events[index];
      if (typeof event.start_ns !== "number") continue;
      const channel = event.channel ?? "program";
      let lane = grouped.get(channel);
      if (!lane) { lane = []; grouped.set(channel, lane); }
      const duration = event.duration_ns ?? 0;
      const finish = event.start_ns + duration;
      const label = eventLabel(event);
      lane.push({
        event, index, start: event.start_ns, end: finish, row: 0, label,
        toneClass: `pl-tone-${tone(label)}`,
        ariaLabel: `Instruction ${index} ${label} on ${channel} at ${event.start_ns} ns${event.duration_ns ? ` for ${event.duration_ns} ns` : ""}`,
        width: duration,
      });
      if (finish > end) end = finish;
      count++;
    }
    const lanes = Array.from(grouped, ([name, instructions]) => {
      const rows: Array<{ start: number; end: number }> = [];
      const sorted = instructions.slice().sort((left, right) => left.start - right.start);
      for (let i = 0; i < sorted.length; i++) {
        const instruction = sorted[i];
        const { start, end: finish } = instruction;
        // A channel can contain simultaneous operations from exclusive branches.
        const available = rows.findIndex(row => row.end <= start && row.start !== start);
        const row = available === -1 ? rows.length : available;
        rows[row] = { start, end: finish };
        instruction.row = row;
      }
      return { name, instructions, rows: rows.length };
    });
    return { lanes, count, end };
  }, [events]);
  if (!count) return null;
  const linkedEvent = linked === null ? undefined : events[linked];
  const instructionPicker = compact && count <= 256;

  return <section className="pl-gantt" aria-label="Schedule Gantt">
    <header className="pl-gantt__bar">
      <button type="button" className="pl-gantt__toggle" aria-expanded={open} onClick={() => setOpen(!open)}>Schedule</button>
      <span className="pl-gantt__meta">{count} timed {count === 1 ? "instruction" : "instructions"} · {lanes.length} {lanes.length === 1 ? "channel" : "channels"} · {Number(end.toPrecision(6))} ns</span>
      <span className="pl-gantt__hint" role="status">{linkedEvent
        ? `${eventLabel(linkedEvent)} · ${linkedEvent.channel ?? "program"} · ${linkedEvent.start_ns} ns${linkedEvent.duration_ns ? ` + ${linkedEvent.duration_ns} ns` : ""}`
        : instructionPicker ? "" : "Inspect a scheduled instruction"}</span>
    </header>
    {open && <div className="pl-gantt__body" onPointerLeave={() => onLink(null)}>
      {lanes.map(({ name, instructions, rows }) => <div key={name} className="pl-gantt__lane">
        <span className="pl-gantt__lane-name" title={name}>{name}</span>
        <div className={`pl-gantt__track${rows > 1 ? " is-stacked" : ""}`} style={{ "--gantt-rows": rows } as CSSProperties}>
          {instructions.map(({ index, start, row, label, toneClass, ariaLabel, width: duration }) => {
            const width = duration / end * 100;
            return <button key={index} type="button" className={`pl-gantt__bar-item ${toneClass}${width === 0 ? " is-instant" : ""}${linked === index ? " is-linked" : ""}`}
              style={{ "--gantt-row": row, left: `${start / end * 100}%`,
                width: width === 0 ? undefined : `max(3px, ${width}%)` } as CSSProperties}
              aria-label={ariaLabel}
              onPointerEnter={() => onLink(index)} onFocus={() => onLink(index)} onBlur={() => onLink(null)} onClick={() => onPick(index)}>
              <span className="pl-gantt__label">{label}</span>
            </button>;
          })}
        </div>
      </div>)}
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
