// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Time-domain model of a Pulse Builder program (.pulse.json, version 2).
 *
 * Operations on a channel run back to back. `wait` advances one channel, `parallel` starts its body
 * channels together and ends them together, `sync` aligns the listed channels. The timeline edits the
 * same document the builder and source editor use, so every change round-trips through the file.
 */

export type Json = null | boolean | number | string | Json[] | { [key: string]: Json };
export type Operation = { id?: string; kind: string; channel?: string; channels?: string[]; body?: Operation[]; [key: string]: unknown };
export interface Channel { id: string; kind: string; carrier?: number; [key: string]: unknown }
export interface Parameter { name: string; type?: string; unit?: string; default?: Json }
export interface Program { version: number; name?: string; label?: string; channels: Channel[]; parameters?: Parameter[]; operations: Operation[]; [key: string]: unknown }

/** Index path into nested operation lists: [3] is operations[3], [1, 2] is operations[1].body[2]. */
export type OpPath = number[];

export interface Block {
  key: string;
  path: OpPath;
  id: string;
  kind: string;
  channel: string;
  start: number;
  duration: number;
  /** Duration is a literal number that the timeline may rewrite. */
  resizable: boolean;
  /** The block can move later or earlier by adjusting the wait that precedes it on its channel. */
  movable: boolean;
  /** Pulses with an amplitude, literal or bound to a parameter default. */
  amplitude?: { value: number; parameter?: string };
  sigma?: number;
  marker: boolean;
}

export interface Layout { blocks: Block[]; channels: Channel[]; end: number }

const PULSE_KINDS = new Set(["gaussian", "square", "drag", "waveform", "flat_top", "cosine", "gaussian_square", "pulse"]);
const MARKER_KINDS = new Set(["frequency", "phase", "set_phase", "shift_phase", "set_frequency", "shift_frequency", "expectation", "classical_submit", "classical_wait"]);

export function parseProgram(text: string): Program {
  const value = JSON.parse(text) as Program;
  if (!value || typeof value !== "object" || !Array.isArray(value.channels) || !Array.isArray(value.operations)) {
    throw new Error("This file is not a Pulse Builder program with channels and operations.");
  }
  return value;
}

function parameterValue(program: Program, name: string) {
  const value = program.parameters?.find(parameter => parameter.name === name)?.default;
  return typeof value === "number" ? value : undefined;
}

function numeric(program: Program, value: unknown): { value: number; parameter?: string } | undefined {
  if (typeof value === "number" && Number.isFinite(value)) return { value };
  if (typeof value === "string") {
    const bound = parameterValue(program, value);
    if (bound !== undefined) return { value: bound, parameter: value };
  }
  return undefined;
}

export function layoutProgram(program: Program): Layout {
  const cursor = new Map<string, number>(program.channels.map(channel => [channel.id, 0]));
  const blocks: Block[] = [];
  const at = (channel: string) => cursor.get(channel) ?? 0;
  const align = (channels: string[]) => {
    const time = Math.max(0, ...channels.map(at));
    channels.forEach(channel => cursor.set(channel, time));
    return time;
  };

  function walk(operations: Operation[], prefix: OpPath) {
    operations.forEach((op, index) => {
      const path = [...prefix, index];
      if (op.kind === "parallel" && Array.isArray(op.body)) {
        const members = op.channels ?? [...new Set(op.body.map(item => item.channel).filter((id): id is string => Boolean(id)))];
        align(members);
        walk(op.body, path);
        align(members);
        return;
      }
      if (op.kind === "sync") {
        align(op.channels ?? program.channels.map(channel => channel.id));
        return;
      }
      const channel = op.channel ?? program.channels[0]?.id;
      if (!channel) return;
      const duration = numeric(program, op.duration_ns);
      const start = at(channel);
      const marker = !duration && (MARKER_KINDS.has(op.kind) || op.kind === "measure" || !PULSE_KINDS.has(op.kind));
      const length = duration?.value ?? 0;
      blocks.push({
        key: path.join("."), path, id: op.id ?? `${op.kind}-${path.join(".")}`, kind: op.kind, channel, start, duration: length,
        resizable: typeof op.duration_ns === "number",
        movable: op.kind !== "wait" && !marker,
        amplitude: PULSE_KINDS.has(op.kind) ? numeric(program, op.amplitude) : undefined,
        sigma: numeric(program, op.sigma_ns)?.value,
        marker,
      });
      cursor.set(channel, start + length);
    });
  }

  walk(program.operations, []);
  return { blocks, channels: program.channels, end: Math.max(0, ...cursor.values(), ...blocks.map(block => block.start + block.duration)) };
}

function container(program: Program, path: OpPath): Operation[] {
  let list = program.operations;
  for (const index of path.slice(0, -1)) list = list[index].body ?? [];
  return list;
}

const clone = (program: Program): Program => JSON.parse(JSON.stringify(program)) as Program;

function uniqueId(program: Program, base: string) {
  const used = new Set<string>();
  const visit = (operations: Operation[]) => operations.forEach(op => {
    if (op.id) used.add(op.id);
    if (op.body) visit(op.body);
  });
  visit(program.operations);
  let id = base;
  for (let suffix = 2; used.has(id); suffix++) id = `${base}_${suffix}`;
  return id;
}

/** Shift a pulse on its channel by changing (or inserting) the wait directly before it. */
export function moveBlock(program: Program, block: Block, delta: number): Program {
  if (!block.movable || delta === 0) return program;
  const next = clone(program);
  const list = container(next, block.path);
  const index = block.path[block.path.length - 1];
  const previous = list[index - 1];
  if (previous?.kind === "wait" && previous.channel === block.channel && typeof previous.duration_ns === "number") {
    const duration = round(previous.duration_ns + delta);
    if (duration <= 0) list.splice(index - 1, 1);
    else previous.duration_ns = duration;
  } else if (delta > 0) {
    list.splice(index, 0, { id: uniqueId(next, `wait_before_${block.id}`), kind: "wait", channel: block.channel, duration_ns: round(delta) });
  }
  return next;
}

export function resizeBlock(program: Program, block: Block, duration: number): Program {
  if (!block.resizable) return program;
  const next = clone(program);
  const op = container(next, block.path)[block.path[block.path.length - 1]];
  op.duration_ns = round(duration);
  if (typeof op.sigma_ns === "number" && typeof block.sigma === "number" && block.duration > 0) {
    op.sigma_ns = round(block.sigma * duration / block.duration);
  }
  return next;
}

export function setAmplitude(program: Program, block: Block, value: number): Program {
  if (!block.amplitude) return program;
  const next = clone(program);
  const amplitude = round(Math.max(-1, Math.min(1, value)), 4);
  if (block.amplitude.parameter) {
    const parameter = next.parameters?.find(item => item.name === block.amplitude?.parameter);
    if (parameter) parameter.default = amplitude;
  } else {
    container(next, block.path)[block.path[block.path.length - 1]].amplitude = amplitude;
  }
  return next;
}

/** How far left a block may move: the wait before it can shrink to zero, but not past it. */
export function earliestStart(program: Program, block: Block) {
  const list = container(program, block.path);
  const previous = list[block.path[block.path.length - 1] - 1];
  if (previous?.kind === "wait" && previous.channel === block.channel && typeof previous.duration_ns === "number") {
    return block.start - previous.duration_ns;
  }
  return block.start;
}

export function round(value: number, digits = 6) {
  return Number(value.toFixed(digits));
}

export interface SnapGrid { label: string; step: number; minimum: number; source: string }

export function snap(value: number, grid: SnapGrid | undefined) {
  if (!grid || grid.step <= 0) return round(value, 4);
  return round(Math.round(value / grid.step) * grid.step, 6);
}

/** Write the program in the compact style the starter files use: one object per line inside arrays. */
export function formatProgram(program: Program): string {
  const inline = (value: Json): string => {
    if (Array.isArray(value)) return `[${value.map(inline).join(", ")}]`;
    if (value && typeof value === "object") {
      const entries = Object.entries(value).filter(([, item]) => item !== undefined);
      return entries.length ? `{ ${entries.map(([key, item]) => `${JSON.stringify(key)}: ${inline(item as Json)}`).join(", ")} }` : "{}";
    }
    return JSON.stringify(value);
  };
  const block = (value: Json, indent: string): string => {
    if (Array.isArray(value)) {
      if (!value.length) return "[]";
      if (value.every(item => item === null || typeof item !== "object")) return inline(value);
      return `[\n${value.map(item => indent + "  " + objectLine(item, indent + "  ")).join(",\n")}\n${indent}]`;
    }
    return inline(value);
  };
  const objectLine = (value: Json, indent: string): string => {
    if (value && typeof value === "object" && !Array.isArray(value) && Array.isArray((value as Operation).body)) {
      const { body, ...rest } = value as Operation;
      const head = Object.entries(rest).filter(([, item]) => item !== undefined)
        .map(([key, item]) => `${JSON.stringify(key)}: ${inline(item as Json)}`).join(", ");
      return `{ ${head}, "body": ${block(body as Json, indent)} }`;
    }
    return inline(value);
  };
  const lines = Object.entries(program).filter(([, value]) => value !== undefined)
    .map(([key, value]) => `  ${JSON.stringify(key)}: ${block(value as Json, "  ")}`);
  return `{\n${lines.join(",\n")}\n}\n`;
}
