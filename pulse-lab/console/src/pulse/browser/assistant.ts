// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { AxisValue, Recipe, SweepAxis } from "../../components/sweeps/sweepData";
import { PulseRpcError } from "../rpc";
import { encodeGraph, parseGraph } from "./visualWorkspace";

const numberPattern = String.raw`[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:e[+-]?\d+)?`;
const rangePattern = new RegExp(String.raw`\b(?:from|between)\s+(${numberPattern})\s*(?:to|and|\.\.)\s*(${numberPattern})(?=\s|$|[.!?]$)`, "gi");
const countPattern = new RegExp(String.raw`(?<![\w.+-])(${numberPattern})\s+(?:points|steps|samples)\b`, "gi");
const pulsePattern = new RegExp(String.raw`^set\s+operation\s+([a-z0-9][a-z0-9_.:-]{0,127})\s+(amplitude|duration(?:_ns)?)\s+to\s+(${numberPattern})(?:\s+(ns))?\s*[.!?]?$`, "i");

function reject(message: string): never {
  throw new PulseRpcError(message, "assistant_command");
}

export function assistantPrompt(value: unknown) {
  if (typeof value !== "string" || !value.trim() || value.length > 4000) {
    reject("Enter an experiment change of up to 4,000 characters.");
  }
  return value.trim().replace(/−/g, "-");
}

export function isPulseEdit(prompt: string) {
  return /^set\s+operation\b/i.test(prompt);
}

function operationRecords(rows: unknown, depth = 0): Record<string, unknown>[] {
  if (!Array.isArray(rows)) return [];
  if (depth > 16) reject("Visual operation regions can nest up to 16 levels.");
  return rows.flatMap(row => {
    if (!row || typeof row !== "object" || Array.isArray(row)) return [];
    return [row, ...operationRecords(row.body, depth + 1), ...operationRecords(row.else_body, depth + 1)];
  });
}

export function editPulse(text: string, prompt: string) {
  const command = pulsePattern.exec(prompt);
  if (!command) reject("Use ‘Set operation pulse amplitude to 0.12’ or ‘Set operation pulse duration to 24 ns’ with the operation ID.");
  const [, id, field, raw, unit] = command;
  const amplitude = field.toLowerCase() === "amplitude";
  const key = amplitude ? "amplitude" : "duration_ns";
  const value = Number(raw);
  if (!Number.isFinite(value) || (amplitude ? Boolean(unit) : value <= 0)) {
    reject("Enter a finite amplitude or a positive duration in nanoseconds.");
  }
  const program = parseGraph(text);
  const matched = operationRecords(program.operations).filter(row => row.id === id);
  if (matched.length !== 1) reject("Choose one operation ID from the registered visual program.");
  const operation = matched[0];
  if (operation.kind !== "square" && operation.kind !== "gaussian") {
    reject("The browser assistant can edit square and Gaussian pulse amplitudes and durations.");
  }
  const previous = operation[key];
  if (typeof previous !== "number") reject("Edit parameter bindings and implicit defaults in the Pulse Builder.");
  if (value === previous) reject("The pulse value is already set to that number.");
  operation[key] = value;
  const label = amplitude ? "amplitude" : "duration";
  const suffix = amplitude ? "" : " ns";
  return { ...encodeGraph(program), summary: `${id} ${label} · ${previous}${suffix} → ${value}${suffix}` };
}

function axisDescription(axis: SweepAxis) {
  const unit = axis.unit ? " " + axis.unit : "";
  return `${axis.start} to ${axis.stop}${unit}, ${axis.count} points`;
}

export function editSweep(recipe: Recipe, prompt: string, selection: unknown, coordinates?: Record<string, AxisValue>) {
  const lower = prompt.toLowerCase();
  const axes = recipe.axes ?? [];
  const matching = axes.filter(axis => {
    if (typeof selection === "string" && selection) return axis.name === selection;
    return [axis.name, axis.name.split("_")[0], axis.label].some(alias => {
      if (!alias) return false;
      const literal = alias.toLowerCase().replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      return new RegExp(String.raw`\b${literal}\b`).test(lower);
    });
  });
  const selected = matching.length === 1 ? matching[0] : matching.length === 0 && axes.length === 1 && !selection ? axes[0] : undefined;
  if (!selected) reject("Name one sweep axis in the selected experiment.");
  const { start, stop, count } = selected;
  if (selected.spacing === "values" || (selected.type && selected.type !== "float") ||
      typeof start !== "number" || typeof stop !== "number") {
    reject("Edit this typed point list in the sweep builder.");
  }
  const ranges = [...prompt.matchAll(rangePattern)];
  const counts = [...prompt.matchAll(countPattern)];
  const range = ranges[0];
  const requestedCount = counts[0];
  const narrow = /\b(?:narrow|refine|zoom)\b/i.test(prompt);
  if (ranges.length > 1 || counts.length > 1 || (!range && /\b(?:from|between)\b/i.test(prompt)) ||
      (!range && !narrow && !requestedCount)) {
    reject("Use ‘Narrow the detuning sweep’ or ‘Set detuning from -5 to 5 with 7 points’.");
  }
  const next = { ...selected, count: requestedCount ? Number(requestedCount[1]) : count };
  if (range) {
    next.start = Number(range[1]);
    next.stop = Number(range[2]);
  } else if (narrow) {
    const minimum = Math.min(start, stop);
    const maximum = Math.max(start, stop);
    const coordinate = coordinates?.[selected.name];
    const center = typeof coordinate === "number" && Number.isFinite(coordinate) ? coordinate : minimum / 2 + maximum / 2;
    const span = maximum / 4 - minimum / 4;
    const low = Math.min(Math.max(center - span / 2, minimum), maximum - span);
    const bounds = [low, low + span];
    const rounded = bounds.map(value => Number(value.toPrecision(15)));
    if (rounded[0] !== rounded[1] && rounded[0] >= minimum && rounded[1] <= maximum) bounds.splice(0, 2, ...rounded);
    [next.start, next.stop] = start <= stop ? bounds : bounds.reverse();
  }
  if (next.start === start && next.stop === stop && next.count === count) reject("The sweep already has those settings.");
  return { recipe: { ...recipe, axes: axes.map(axis => axis === selected ? next : axis) },
    summary: `${selected.label || selected.name} · ${axisDescription(selected)} → ${axisDescription(next)}` };
}
