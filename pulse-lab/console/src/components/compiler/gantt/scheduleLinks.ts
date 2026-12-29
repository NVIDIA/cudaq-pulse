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

function instruction(text: string) {
  const match = opcode.exec(text);
  if (!match) return {};
  const name = match[1] ?? match[2];
  const operation = scheduledOpcodes[name] ?? (name.startsWith("pulse.") ? name.slice(6) : undefined);
  const attributes = /<\{([^{}]*)\}>/.exec(withoutProse(text.slice(match[0].length)))?.[1];
  const start = attributes?.match(/(?:^|,)\s*start_cycles\s*=\s*(-?\d+)\s*:\s*i64\s*(?=,|$)/)?.[1];
  const duration = attributes?.match(/(?:^|,)\s*duration_cycles\s*=\s*(\d+)\s*:\s*i64\s*(?=,|$)/)?.[1];
  return { name, operation, start: start === undefined ? undefined : Number(start),
    duration: duration === undefined ? undefined : Number(duration) };
}

function locationKey(operation: string | undefined, source?: SourceLocation) {
  return operation && source ? JSON.stringify([operation, source.path, source.line]) : undefined;
}

function scheduledKey(operation?: string, start?: number, duration?: number) {
  return operation && Number.isSafeInteger(start) && Number.isSafeInteger(duration) ? JSON.stringify([operation, start, duration]) : undefined;
}

function uniqueIndices(keys: (string | undefined)[]) {
  const indices = new Map<string, number>();
  keys.forEach((key, index) => {
    if (key !== undefined) indices.set(key, indices.has(key) ? -1 : index);
  });
  return indices;
}

/** Link the rendered trace or uniquely identify an instruction by recorded metadata. */
export function linkLines(events: ScheduleEvent[], rows: OutputRow[], format: OutputFormat) {
  const toLine = new Map<number, number>();
  const toEvent = new Map<number, number>();
  const link = (event: number, line: number) => {
    if (toLine.has(event) || toEvent.has(line)) return;
    toLine.set(event, line);
    toEvent.set(line, event);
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
    // Retained regions can express relative or iteration-dependent schedules.
    // Use explicit source locations or the trace for such artifacts.
    const retainedScope = operations.filter(({ name }) => name === "func.func").length > 1 ||
      operations.some(({ name }) => name && /^(?:scf\.|cf\.|pulse\.(?:call|if|schedule_block)\b)/.test(name));
    if (format === "scheduled_mlir" && !retainedScope) {
      match(events.map(event => scheduledKey(event.operation, event.start_cycles, event.duration_cycles)),
        operations.map(({ operation, start, duration }) => scheduledKey(operation, start, duration)),
        (event, row) => {
          const [origin, output] = [sources[event], rows[row].source];
          return !origin || !output || (origin.path === output.path && origin.line === output.line);
        });
    }
  }
  return { toLine, toEvent };
}
