// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { SweepAxis } from "../sweeps/sweepData";

export type RoutineKind = "visual" | "python" | "rust" | "mlir" | "packed" | "native" | "command";

export type Routine = {
  kind: RoutineKind;
  source: string;
  entry?: string;
  options?: Record<string, unknown>;
  dependencies?: string[];
  command?: string[];
  [key: string]: unknown;
};

export type RecipeDocument = {
  version: 1;
  name: string;
  target: string;
  routine: Routine;
  axes: SweepAxis[];
  parameters?: Record<string, unknown>;
  backend?: string;
  shots?: number;
  calibration?: string;
  [key: string]: unknown;
};

export type GeneratedRoutine = {
  path: string;
  entry?: string;
  language?: string;
  routine_options?: Record<string, unknown>;
  parameters?: Array<{ name: string; default?: unknown }>;
};

export const routineKinds: Array<{ id: RoutineKind; label: string }> = [
  { id: "visual", label: "Pulse graph" },
  { id: "python", label: "Python" },
  { id: "rust", label: "Rust" },
  { id: "mlir", label: "Pulse MLIR" },
  { id: "packed", label: "Packed pulse input" },
  { id: "native", label: "Native worker" },
  { id: "command", label: "External command" },
];

export function routineKind(path: string): RoutineKind {
  if (/\.pulse\.json$/i.test(path)) return "visual";
  if (/\.py$/i.test(path)) return "python";
  if (/\.rs$/i.test(path)) return "rust";
  if (/\.mlir(?:bc)?$/i.test(path)) return "mlir";
  if (/\.packed$/i.test(path)) return "packed";
  return "command";
}

export function inferredEntry(kind: RoutineKind, text: string): string {
  if (kind === "python") {
    const kernel = /^@(?:[a-z_]\w*\.)*kernel(?:[ \t]*\([\s\S]*?\))?[ \t]*\r?\n(?:^@[^\n]*\n)*^(?:async\s+)?def\s+([a-z_]\w*)\s*\(/im.exec(text);
    return kernel?.[1] ?? /^(?:async\s+)?def\s+([a-z_]\w*)\s*\(/im.exec(text)?.[1] ?? "";
  }
  if (kind === "rust") {
    return /\bpub\s+fn\s+lab_kernel\b/.test(text) ? "lab_kernel" : /\bpub\s+fn\s+([a-z_]\w*)\s*\(/i.exec(text)?.[1] ?? "";
  }
  if (kind === "mlir") {
    const symbol = /\bfunc\.func\s+(?:public\s+)?@(?:"([^"]+)"|([a-z_][\w.$-]*))\s*\(/i.exec(text);
    return symbol?.[1] ?? symbol?.[2] ?? "";
  }
  return "";
}

export type FixedParameterKind = "number" | "integer" | "boolean" | "text" | "json";

export interface FixedParameterRow {
  id: number;
  name: string;
  kind: FixedParameterKind;
  text: string;
}

export function fixedParameterKind(value: unknown): FixedParameterKind {
  if (typeof value === "number") return Number.isSafeInteger(value) ? "integer" : "number";
  if (typeof value === "boolean") return "boolean";
  return typeof value === "string" ? "text" : "json";
}

export function fixedParameterText(value: unknown, kind: FixedParameterKind): string {
  if (kind === "boolean") return value === true || value === "true" ? "true" : "false";
  if (kind === "json" || typeof value === "object") return JSON.stringify(value, null, 2);
  return String(value);
}

const decimal = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i;

export function fixedParameterValue(row: FixedParameterRow): unknown {
  const label = row.name || "A fixed parameter";
  if (row.kind === "text") return row.text;
  if (row.kind === "boolean") return row.text === "true";
  if (row.kind === "json") {
    try { return JSON.parse(row.text); }
    catch { throw new Error(`${label} needs valid JSON.`); }
  }
  const value = Number(row.text);
  if (!decimal.test(row.text.trim()) || !Number.isFinite(value)) throw new Error(`${label} needs a finite number.`);
  if (row.kind === "integer" && !Number.isSafeInteger(value)) {
    throw new Error(`${label} needs a whole number in the safe integer range.`);
  }
  return value;
}

export function fixedParameterValues(rows: FixedParameterRow[]): Record<string, unknown> {
  const names = new Set<string>();
  return Object.fromEntries(rows.map(row => {
    if (!row.name.trim()) throw new Error("Name each fixed parameter.");
    if (names.has(row.name)) throw new Error(`The fixed parameter ${row.name} appears more than once.`);
    names.add(row.name);
    return [row.name, fixedParameterValue(row)];
  }));
}

export function fixedParametersJSON(parameters: Record<string, unknown>): string {
  return JSON.stringify(parameters, (_key, value) => {
    if (typeof value === "number" && !Number.isFinite(value)) {
      throw new Error("Fixed parameters must contain finite numbers, including inside JSON values.");
    }
    return value;
  }, 2);
}

export function nextRecipePath(source: string, recipes: Array<{path: string}>) {
  const stem = source.split("/").pop()?.replace(/\.[^./]+$/, "") || "experiment";
  const base = stem.replace(/[^\w.-]+/g, "-") || "experiment";
  const used = new Set(recipes.map(recipe => recipe.path));
  let path = "experiments/" + base + ".lab.json";
  for (let suffix = 2; used.has(path); suffix++) path = "experiments/" + base + "-" + suffix + ".lab.json";
  return path;
}

export const sourceTemplates = {
  python: { label: "Python", path: "routines/pulse.py", text: "import cudaq_pulse as pulse\n" },
  rust: { label: "Rust", path: "routines/pulse.rs", text: "" },
  mlir: { label: "Pulse MLIR", path: "routines/pulse.mlir", text: "module {\n}\n" },
  blank: { label: "Blank file", path: "", text: "" },
};
