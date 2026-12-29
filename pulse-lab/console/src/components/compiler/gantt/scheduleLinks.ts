// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { ScheduleEvent } from "../pulseCompiler";

type SourceLocation = { path: string; line: number };
type OutputRow = { number: number; text: string; source?: SourceLocation };
type OutputFormat = "trace" | "scheduled_mlir" | "other";

export function eventSource(event: ScheduleEvent): SourceLocation | undefined {
  const location = event.source ?? event.location;
  if (location && typeof location === "object" && "kind" in location && location.kind === "unique-input-operation") return;
  const path = typeof location === "string" ? location : location?.path ?? location?.file;
  const line = typeof location === "object" ? location?.line ?? event.source_line : event.source_line;
  if (path && line !== undefined && Number.isSafeInteger(line) && line > 0) return { path, line };
}

const opcode = /^\s*(?:%[\w.$#-]+(?::\d+)?(?:\s*,\s*%[\w.$#-]+(?::\d+)?)*\s*=\s*)?(?:"([\w-]+\.[\w.-]+)"|([\w-]+\.[\w.-]+))(?=[\s(]|$)/;
const withoutProse = (line: string) => line.replace(/"(?:[^"\\]|\\.)*"|\/\/.*$/g, "");
const scheduledOpcodes: Record<string, string> = {
  "pulse.drive_baseband": "drive",
  "classical.submit": "submit",
  "classical.wait": "answer",
};

const attrBlock = /<\{([^{}]*)\}>/;
const startAttr = /(?:^|,)\s*start_cycles\s*=\s*(-?\d+)\s*:\s*i64\s*(?=,|$)/;
const durationAttr = /(?:^|,)\s*duration_cycles\s*=\s*(\d+)\s*:\s*i64\s*(?=,|$)/;
const periodAttr = /(?:^|,)\s*period_cycles\s*=\s*array<i64:\s*([\d,\s-]+)>/;
const unsupportedFlatOp = /^(?:cf\.|pulse\.(?:call|schedule_block|move)\b)/;
const scfOp = /^scf\./;
const retainedScopeOp = /^(?:scf\.|cf\.|pulse\.(?:call|if|schedule_block)\b)/;

function instruction(text: string) {
  const match = opcode.exec(text);
  if (!match) return {};
  const name = match[1] ?? match[2];
  const operation = scheduledOpcodes[name] ?? (name.startsWith("pulse.") ? name.slice(6) : undefined);
  const attributes = attrBlock.exec(withoutProse(text.slice(match[0].length)))?.[1];
  const start = attributes ? startAttr.exec(attributes)?.[1] : undefined;
  const duration = attributes ? durationAttr.exec(attributes)?.[1] : undefined;
  const periods = attributes ? periodAttr.exec(attributes)?.[1] : undefined;
  return { name, operation, start: start === undefined ? undefined : Number(start),
    duration: duration === undefined ? undefined : Number(duration),
    periods: periods?.split(",").map(Number) ?? [] };
}

function locationKey(operation: string | undefined, source?: SourceLocation) {
  return operation && source ? `${operation}\0${source.line}\0${source.path}` : undefined;
}

function scheduledKey(operation?: string, start?: number, duration?: number) {
  return operation && Number.isSafeInteger(start) && Number.isSafeInteger(duration) ? `${operation}\0${start}\0${duration}` : undefined;
}

function uniqueIndices(keys: (string | undefined)[]) {
  const indices = new Map<string, number>();
  keys.forEach((key, index) => {
    if (key !== undefined) indices.set(key, indices.has(key) ? -1 : index);
  });
  return indices;
}

const timedOperations = new Set(["drive", "readout", "probe", "wait", "submit", "answer"]);
const indexConstant = /^\s*(%[\w.$-]+)\s*=\s*arith\.constant\s+(-?\d+)\s*:\s*index\b/;
const forBounds = /\bscf\.for\s+%[\w.$-]+\s*=\s*(%[\w.$-]+)\s+to\s+(%[\w.$-]+)\s+step\s+(%[\w.$-]+)\b/;
type TimedRow = { number: number; start: number; duration: number; operation: string; periods: number[] };
type WalkNode = TimedRow | { trips: number; body: WalkNode[] };

/** The SDK's flat event table walks the printed schedule in block order. */
function flatEventLines(events: ScheduleEvent[], lines: OutputRow[]) {
  const constants = new Map<string, number>();
  const root: WalkNode[] = [];
  const loops: { indent: number; body: WalkNode[] }[] = [];
  let functions = 0;
  for (const { text, number } of lines) {
    const indent = text.length - text.trimStart().length;
    if (!text.trim() || text.trimStart().startsWith("//")) continue;
    while (loops.length && indent <= loops[loops.length - 1].indent) loops.pop();
    const current = loops[loops.length - 1]?.body ?? root;
    const { name, operation, start, duration, periods = [] } = instruction(text);
    if (name === "func.func" && ++functions > 1) return;
    if (name && unsupportedFlatOp.test(name)) return;
    const constant = indexConstant.exec(text);
    if (constant) constants.set(constant[1], constants.has(constant[1]) ? NaN : Number(constant[2]));
    if (name === "scf.for") {
      const bounds = forBounds.exec(text);
      if (!bounds || !text.trimEnd().endsWith("{")) return;
      const [from, to, step] = bounds.slice(1).map(value => constants.get(value) ?? NaN);
      const trips = Math.max(0, Math.ceil((to - from) / step));
      if (!Number.isSafeInteger(trips) || step <= 0 || trips > 4096 || loops.length > 8) return;
      const body: WalkNode[] = [];
      current.push({ trips, body });
      loops.push({ indent, body });
    } else if (name && scfOp.test(name) && name !== "scf.if" && name !== "scf.yield") return;
    else if (operation && timedOperations.has(operation)) {
      if (start === undefined || duration === undefined || periods.length !== loops.length ||
          !periods.every(Number.isSafeInteger)) return;
      current.push({ number, start, duration, operation, periods });
    }
  }
  const expected = events.flatMap((event, index) => {
    const operation = event.operation?.replace(/^pulse\./, "");
    return operation && timedOperations.has(operation) ? [{ event, index, operation }] : [];
  });
  const pairs: [number, number][] = [];
  let remaining = 16384;
  const iteration: number[] = [];
  const walk = (nodes: WalkNode[]): boolean => {
    for (let i = 0; i < nodes.length; i++) {
      if (--remaining < 0) return false;
      const node = nodes[i];
      if ("body" in node) {
        const depth = iteration.length;
        iteration.push(0);
        for (let trip = 0; trip < node.trips; trip++) {
          iteration[depth] = trip;
          if (!walk(node.body)) return false;
        }
        iteration.pop();
        continue;
      }
      const match = expected[pairs.length];
      let start = node.start;
      for (let depth = 0; depth < node.periods.length; depth++) start += node.periods[depth] * iteration[depth];
      if (!match || !Number.isSafeInteger(start) || match.operation !== node.operation ||
          match.event.start_cycles !== start || match.event.duration_cycles !== node.duration) return false;
      pairs.push([match.index, node.number]);
    }
    return true;
  };
  if (walk(root) && pairs.length === expected.length) return pairs;
}

/** Link the rendered trace or uniquely identify an instruction by recorded metadata. */
export function linkLines(events: ScheduleEvent[], rows: OutputRow[], format: OutputFormat,
  flatSchedule?: OutputRow[]) {
  const toLine = new Map<number, number>();
  const toEvent = new Map<number, number>();
  const repeated = new Set<number>();
  const link = (event: number, line: number) => {
    if (toLine.has(event)) return;
    toLine.set(event, line);
    if (toEvent.delete(line)) repeated.add(line);
    if (!repeated.has(line)) toEvent.set(line, event);
  };
  if (format === "trace") {
    rows.forEach(({ number }, index) => {
      const event = number - 1;
      if (event >= 0 && event < events.length) link(event, index + 1);
    });
  } else {
    const operations = rows.map(({ text }) => instruction(text));
    const sources = events.map(eventSource);
    const match = (eventKeys: (string | undefined)[], rowKeys: (string | undefined)[], canLink?: (event: number, row: number) => boolean) => {
      const rowIndices = uniqueIndices(rowKeys);
      for (const [key, event] of uniqueIndices(eventKeys)) {
        const row = rowIndices.get(key);
        if (event >= 0 && row !== undefined && row >= 0 && (!canLink || canLink(event, row))) link(event, row + 1);
      }
    };
    match(events.map(({ operation }, index) => locationKey(operation, sources[index])),
      operations.map(({ operation }, index) => locationKey(operation, rows[index].source)));
    const compatible = (event: number, row: number) => {
      const [origin, output] = [sources[event], rows[row].source];
      return !origin || !output || (origin.path === output.path && origin.line === output.line);
    };
    if (format === "scheduled_mlir" && flatSchedule) {
      const byLine = new Map(rows.map((row, index) => [row.number, index]));
      for (const [event, originalLine] of flatEventLines(events, flatSchedule) ?? []) {
        const line = byLine.get(originalLine);
        if (line !== undefined && compatible(event, line)) link(event, line + 1);
      }
    }
    // Retained regions can express relative or iteration-dependent schedules.
    // Use explicit source locations or the trace for such artifacts.
    const retainedScope = operations.filter(({ name }) => name === "func.func").length > 1 ||
      operations.some(({ name }) => name && retainedScopeOp.test(name));
    if (format === "scheduled_mlir" && !retainedScope) {
      match(events.map(event => scheduledKey(event.operation, event.start_cycles, event.duration_cycles)),
        operations.map(({ operation, start, duration }) => scheduledKey(operation, start, duration)),
        compatible);
    }
  }
  return { toLine, toEvent };
}
