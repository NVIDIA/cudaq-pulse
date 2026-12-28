// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { Recipe } from "../components/sweeps/sweepData";
import { parseTargetProfile, type TargetProfile } from "../components/topology/workspaceHardware";

type Fields = Record<string, unknown>;

export interface GateCalibration {
  id: string;
  gate: string;
  carriers: number[];
  transition?: [number, number];
  line?: string;
  source: string;
  value: Fields;
}

export interface MlirDefinition {
  id: string;
  name: string;
  source: string;
  mlir: string;
}

export interface DefinitionCall {
  name: string;
  carriers: number[];
  operation: string;
}

export interface CalibrationProfile {
  topology: TargetProfile;
  gates: GateCalibration[];
  definitions: MlirDefinition[];
  warnings: string[];
}

function record(value: unknown): Fields {
  return value !== null && typeof value === "object" && !Array.isArray(value) ? value as Fields : {};
}

function rows(value: unknown): unknown[] {
  return Array.isArray(value) ? value : [];
}

function text(value: unknown) {
  return typeof value === "string" && value.trim() ? value : undefined;
}

function carrier(value: unknown) {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0 ? value : undefined;
}

function carriers(value: unknown): number[] {
  const values = rows(value).map(carrier);
  return values.every(id => id !== undefined) && new Set(values).size === values.length ? values as number[] : [];
}

function makeGate(value: unknown, bound: number[], source: string, line?: string): GateCalibration[] {
  const fields = record(value);
  const gate = text(fields.gate);
  if (!gate || !bound.length) return [];
  const levels = carriers(fields.transition);
  const transition: [number, number] | undefined = levels.length === 2 ? [levels[0], levels[1]] : undefined;
  return [{ id: `gate:${source}`, gate, carriers: bound, transition, source, line, value: fields }];
}

function systemGates(document: Fields): GateCalibration[] {
  const gates = rows(document.qudits).flatMap((value, index) => {
    const qudit = record(value);
    const id = carrier(qudit.index);
    return id === undefined ? [] : rows(qudit.calibrations).flatMap((gate, row) =>
      makeGate(gate, [id], `qudits[${index}].calibrations[${row}]`));
  });
  for (const [index, value] of rows(document.couplings).entries()) {
    const coupling = record(value);
    const pair = carriers(coupling.qudits);
    if (pair.length === 2) gates.push(...rows(coupling.calibrations).flatMap((gate, row) =>
      makeGate(gate, pair, `couplings[${index}].calibrations[${row}]`)));
  }
  return gates;
}

function lineGates(controllerRows: unknown[], compileTarget: boolean): GateCalibration[] {
  return controllerRows.flatMap((value, index) => {
    const controller = record(value);
    const lines = compileTarget ? record(controller.limits) : controller;
    const source = `control_system.controllers[${index}]${compileTarget ? ".limits" : ""}`;
    return rows(lines.drive_lines).flatMap((value, lineIndex) => {
      const line = record(value);
      const id = carrier(line.qudit);
      const reached = id === undefined ? carriers(line.qudits) : [id];
      return rows(line.calibrations).flatMap((gate, row) =>
        makeGate(gate, reached, `${source}.drive_lines[${lineIndex}].calibrations[${row}]`, text(line.name)));
    });
  });
}

export function parseCalibrationProfile(value: unknown): CalibrationProfile | null {
  const document = record(value);
  const topology = parseTargetProfile(document);
  if (!topology) return null;
  const target = document.format === "cudaq-pulse.target/1";
  const warnings: string[] = [];
  const block = record(document.calibrations);
  const definitionPath = target ? "calibration_definitions" : "calibrations.definitions";
  if (!target && document.calibrations !== undefined && block.format !== "cudaq-pulse.calibrations/1") {
    warnings.push("This file uses an unrecognized MLIR calibration block format.");
  }
  const entries = target ? record(document.calibration_definitions)
    : block.format === "cudaq-pulse.calibrations/1" ? record(block.definitions) : {};
  const definitions = Object.entries(entries).flatMap(([name, source]) => {
    const mlir = Array.isArray(source) && source.every(line => typeof line === "string") ? source.join("\n") : source;
    if (typeof mlir !== "string" || !mlir.trim()) {
      warnings.push(`Definition ${name} does not contain Pulse MLIR text.`);
      return [];
    }
    return [{ id: `mlir:${name}`, name, source: `${definitionPath}[${JSON.stringify(name)}]`, mlir }];
  });
  const gates = target ? rows(document.gate_calibrations).flatMap((value, index) => {
    const id = carrier(record(value).qudit);
    return id === undefined ? [] : makeGate(value, [id], `gate_calibrations[${index}]`);
  }) : systemGates(document);
  gates.push(...lineGates(rows(record(document.control_system).controllers), target));
  return { topology, gates, definitions, warnings };
}

export function calibrationSourcePath(recipe: Recipe): string | undefined {
  const routine = recipe.routine;
  const options = routine?.options;
  const language = routine?.kind === "visual" ? options?.language : routine?.kind;
  const device = text(options?.device_profile);
  if (device) return device;
  if (language === "python" || language === "rust") {
    return text(options?.system_file) ?? (language === "rust" ? text(options?.target_json) : undefined) ?? text(options?.target_profile);
  }
  return text(options?.target_profile);
}

export function collectDefinitionCalls(program: unknown): DefinitionCall[] {
  const found: DefinitionCall[] = [];
  function collect(operations: unknown, depth: number) {
    if (depth > 16) return;
    for (const value of rows(operations)) {
      const step = record(value);
      if (step.kind === "definition_call") {
        const name = text(step.definition);
        const operation = text(step.id);
        const bound = carriers(step.carriers);
        if (name && operation && bound.length) found.push({ name, carriers: bound, operation });
      }
      collect(step.body, depth + 1);
      collect(step.else_body, depth + 1);
    }
  }
  collect(record(program).operations, 0);
  return found;
}

export interface QubitField {
  field: string;
  label: string;
  unit: string;
  values: Map<number, number>;
}

const unitSuffixes: Array<[RegExp, string]> = [
  [/_ghz$/, "GHz"], [/_mhz$/, "MHz"], [/_hz$/, "Hz"], [/_ns$/, "ns"], [/_us$/, "µs"], [/_ms$/, "ms"], [/_rad$/, "rad"], [/_db$/, "dB"],
];
const targetIndexFields = new Set(["layout", "carrier_ids", "clock_ratio"]);

function describeField(path: string) {
  const suffix = unitSuffixes.find(([pattern]) => pattern.test(path));
  const base = suffix ? path.replace(suffix[0], "") : path;
  return { label: base.replace(/[._]+/g, " ").trim(), unit: suffix?.[1] ?? "" };
}

/** Numeric per-qubit fields from a system file (qudits[]) or a target file (arrays indexed by carrier id). */
export function qubitNumericFields(value: unknown, ids: number[]): QubitField[] {
  const document = record(value);
  const fields = new Map<string, Map<number, number>>();
  const add = (path: string, id: number, number: unknown) => {
    if (typeof number !== "number" || !Number.isFinite(number) || !ids.includes(id)) return;
    const values = fields.get(path) ?? new Map<number, number>();
    values.set(id, number);
    fields.set(path, values);
  };
  if (Array.isArray(document.qudits)) {
    for (const item of rows(document.qudits)) {
      const qudit = record(item);
      const id = carrier(qudit.index);
      if (id === undefined) continue;
      for (const [key, field] of Object.entries(qudit)) {
        if (key === "index") continue;
        if (typeof field === "number") add(key, id, field);
        else for (const [inner, nested] of Object.entries(record(field))) add(`${key}.${inner}`, id, nested);
      }
    }
  } else if (ids.length) {
    const highest = Math.max(...ids);
    for (const [key, field] of Object.entries(document)) {
      if (targetIndexFields.has(key) || !Array.isArray(field) || field.length <= highest) continue;
      if (!field.every(item => typeof item === "number" || item === null)) continue;
      for (const id of ids) add(key, id, field[id]);
    }
  }
  return [...fields].map(([field, values]) => ({ field, values, ...describeField(field) }));
}

export function calibrationForCarrier(profile: CalibrationProfile, selected: number | undefined, calls: DefinitionCall[], partner?: number) {
  const matches = (bound: number[]) => (selected === undefined || bound.includes(selected))
    && (partner === undefined || bound.includes(partner));
  const uses = new Map<string, DefinitionCall[]>();
  for (const call of calls) {
    const found = uses.get(call.name);
    if (found) found.push(call);
    else uses.set(call.name, [call]);
  }
  const defined = profile.definitions.flatMap(definition => {
    const observed = uses.get(definition.name);
    const visible = observed?.filter(call => matches(call.carriers));
    return visible?.length ? [{ definition, calls: visible }] : [];
  });
  return {
    gates: profile.gates.filter(gate => matches(gate.carriers)),
    defined,
    templates: profile.definitions.filter(definition => !uses.has(definition.name)),
  };
}
