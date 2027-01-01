// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { ScheduleEvent } from "../pulseCompiler";

export function eventLabel(event: ScheduleEvent) {
  return event.operation ?? event.name ?? event.kind ?? event.id ?? "instruction";
}

function tone(kind: string) {
  if (/acq|measure|capture|readout/i.test(kind)) return "acquire";
  if (/probe/i.test(kind)) return "probe";
  if (/wait|sync|barrier|delay/i.test(kind)) return "wait";
  if (/freq|phase|gain|offset|register|set_|shift_/i.test(kind)) return "control";
  return "drive";
}

export type GanttItem = {
  event: ScheduleEvent; index: number; start: number; end: number; row: number;
  label: string; toneClass: string; ariaLabel: string; width: number;
};

export type GanttLane = {
  name: string; instructions: GanttItem[]; chronological: GanttItem[]; rows: GanttItem[][];
};

class MinHeap<T> {
  private items: T[] = [];
  constructor(private less: (a: T, b: T) => boolean) {}
  peek() { return this.items[0] as T | undefined; }
  push(item: T) {
    const items = this.items;
    let i = items.length;
    items.push(item);
    while (i > 0) {
      const parent = (i - 1) >> 1;
      if (!this.less(item, items[parent])) break;
      items[i] = items[parent];
      i = parent;
    }
    items[i] = item;
  }
  pop(): T | undefined {
    const items = this.items;
    if (!items.length) return undefined;
    const first = items[0];
    const last = items.pop()!;
    if (!items.length) return first;
    let i = 0;
    for (;;) {
      let child = i * 2 + 1;
      if (child >= items.length) break;
      if (child + 1 < items.length && this.less(items[child + 1], items[child])) child++;
      if (!this.less(items[child], last)) break;
      items[i] = items[child];
      i = child;
    }
    items[i] = last;
    return first;
  }
}

export function layoutSchedule(events: ScheduleEvent[]) {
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
  const positions = new Map<number, { lane: number; position: number }>();
  const lanes = Array.from(grouped, ([name, instructions], lane): GanttLane => {
    const rows: GanttItem[][] = [];
    const chronological = instructions.slice().sort((a, b) => a.start - b.start);
    const busy = new MinHeap<GanttItem>((a, b) => a.end < b.end);
    const free = new MinHeap<number>((a, b) => a < b);
    let previousStart: number | undefined;
    for (let i = 0; i < chronological.length; i++) {
      const item = chronological[i];
      // Do not recycle rows within a group of simultaneous starts, including zero-duration events.
      if (item.start !== previousStart) {
        while (busy.peek() && busy.peek()!.end <= item.start) free.push(busy.pop()!.row);
        previousStart = item.start;
      }
      const row = free.pop() ?? rows.length;
      if (!rows[row]) rows[row] = [];
      item.row = row;
      rows[row].push(item);
      busy.push(item);
      positions.set(item.index, { lane, position: i });
    }
    return { name, instructions, chronological, rows };
  });
  return { lanes, count, end, positions };
}

// First item after time. Rows and chronological lane items are sorted by start.
function upperBound(items: GanttItem[], time: number) {
  let lo = 0, hi = items.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (items[mid].start <= time) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

export function nearestInstruction(items: GanttItem[], time: number): GanttItem {
  const at = upperBound(items, time);
  const before = items[at - 1], after = items[at];
  if (!before) return after;
  if (!after) return before;
  return time - before.start <= after.start - time ? before : after;
}

export function hitInstruction(items: GanttItem[], time: number, tolerance: number): GanttItem | undefined {
  const at = upperBound(items, time);
  const before = items[at - 1], after = items[at];
  if (before && time <= Math.max(before.end, before.start + tolerance)) return before;
  if (after && after.width === 0 && after.start - time <= tolerance) return after;
}
