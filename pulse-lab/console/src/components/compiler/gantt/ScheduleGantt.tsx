// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useMemo, useState } from "react";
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

export default function ScheduleGantt({ events, linked, onLink, onPick }: {
  events: ScheduleEvent[]; linked: number | null; onLink: (index: number | null) => void; onPick: (index: number) => void;
}) {
  const [open, setOpen] = useState(true);
  const timed = useMemo(() => events.map((event, index) => ({ event, index }))
    .filter(({ event }) => typeof event.start_ns === "number"), [events]);
  const lanes = useMemo(() => [...new Set(timed.map(({ event }) => event.channel ?? "program"))], [timed]);
  const end = Math.max(1, ...timed.map(({ event }) => (event.start_ns ?? 0) + (event.duration_ns ?? 0)));
  if (!timed.length) return null;
  const linkedEvent = linked === null ? undefined : events[linked];

  return <section className="pl-gantt" aria-label="Schedule Gantt">
    <header className="pl-gantt__bar">
      <button type="button" className="pl-gantt__toggle" aria-expanded={open} onClick={() => setOpen(!open)}>Schedule</button>
      <span className="pl-gantt__meta">{timed.length} timed {timed.length === 1 ? "instruction" : "instructions"} · {lanes.length} {lanes.length === 1 ? "channel" : "channels"} · {Number(end.toPrecision(6))} ns</span>
      <span className="pl-gantt__hint" role="status">{linkedEvent
        ? `${eventLabel(linkedEvent)} · ${linkedEvent.channel ?? "program"} · ${linkedEvent.start_ns} ns${linkedEvent.duration_ns ? ` + ${linkedEvent.duration_ns} ns` : ""}`
        : "Inspect a scheduled instruction"}</span>
    </header>
    {open && <div className="pl-gantt__body" onPointerLeave={() => onLink(null)}>
      {lanes.map(lane => <div key={lane} className="pl-gantt__lane">
        <span className="pl-gantt__lane-name" title={lane}>{lane}</span>
        <div className="pl-gantt__track">
          {timed.filter(({ event }) => (event.channel ?? "program") === lane).map(({ event, index }) => {
            const start = (event.start_ns ?? 0) / end * 100;
            const width = (event.duration_ns ?? 0) / end * 100;
            const label = eventLabel(event);
            return <button key={index} type="button" className={`pl-gantt__bar-item pl-tone-${tone(label)}${width === 0 ? " is-instant" : ""}${linked === index ? " is-linked" : ""}`}
              style={{ left: `${start}%`, width: width === 0 ? undefined : `max(3px, ${width}%)` }}
              aria-label={`Instruction ${index} ${label} on ${lane} at ${event.start_ns} ns${event.duration_ns ? ` for ${event.duration_ns} ns` : ""}`}
              onPointerEnter={() => onLink(index)} onFocus={() => onLink(index)} onBlur={() => onLink(null)} onClick={() => onPick(index)}>
              <span className="pl-gantt__label">{label}</span>
            </button>;
          })}
        </div>
      </div>)}
    </div>}
  </section>;
}
