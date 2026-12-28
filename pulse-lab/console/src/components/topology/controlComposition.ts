// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

export const partKinds = ["Reference", "Sequencer", "DAC", "ADC", "Tones", "Memory", "Discriminator",
  "DigitalLink", "FineDelay", "Output", "Input", "Stage", "Cable", "Attenuator", "Amplifier"] as const;
export type PartKind = typeof partKinds[number];

type NumericField = {
  type: "number";
  name: string;
  label: string;
  initial: number;
  min?: number;
  integer?: boolean;
};

type RefField = {
  type: "ref" | "refs";
  name: string;
  label: string;
  kinds: PartKind[];
  optional?: boolean;
};

type BandField = { type: "band"; name: "band_hz"; label: string };
export type PartField = NumericField | RefField | BandField;

const number = (name: string, label: string, initial: number, min?: number, integer = false): NumericField =>
  ({ type: "number", name, label, initial, min, integer });
const ref = (name: string, label: string, kind: PartKind, optional = false): RefField =>
  ({ type: "ref", name, label, kinds: [kind], optional });

const clock = number("clock_ghz", "Clock (GHz)", 2, 0);
const rate = number("rate_ghz", "Sample rate (GHz)", 2, 0);
const latency = number("latency_ns", "Latency (ns)", 0, 0);
const delay = number("delay_ns", "Delay (ns)", 0, 0);
const gain = number("gain_db", "Gain (dB)", 0);
const band: BandField = { type: "band", name: "band_hz", label: "Passband (Hz)" };
const sequencer = ref("sequencer", "Sequencer", "Sequencer");
const tones = ref("tones", "Tone bank", "Tones");

export const partFields = {
  Reference: [number("ghz", "Reference clock (GHz)", 0.01, 0)],
  Sequencer: [clock, ref("reference", "Reference", "Reference", true), number("issue_cycles", "Issue cycles", 1, 1, true)],
  DAC: [rate, number("grid_samples", "Sample grid", 1, 1, true), number("min_samples", "Minimum samples", 0, 0, true)],
  ADC: [rate, number("pipeline_ns", "Pipeline delay (ns)", 0, 0)],
  Tones: [number("count", "Tone count", 1, 1, true)],
  Memory: [number("samples", "Capacity (samples)", 4096, 1, true)],
  Discriminator: [latency],
  DigitalLink: [latency],
  FineDelay: [number("step_ns", "Step (ns)", 0.125, 0), number("range_ns", "Range (ns)", 0.5, 0)],
  Output: [sequencer, { type: "refs", name: "dacs", label: "DACs (I, Q order)", kinds: ["DAC"] }, tones,
    ref("memory", "Waveform memory", "Memory"), ref("fine_delay", "Fine delay", "FineDelay", true)],
  Input: [sequencer, ref("adc", "ADC", "ADC"), ref("discriminator", "Discriminator", "Discriminator"), tones],
  Stage: [delay, gain, band],
  Cable: [delay, number("loss_db", "Loss (dB)", 0, 0), band],
  Attenuator: [number("db", "Attenuation (dB)", 0, 0), band],
  Amplifier: [delay, gain, band],
} satisfies Record<PartKind, PartField[]>;
export const stageKinds: PartKind[] = ["Stage", "Cable", "Attenuator", "Amplifier"];

export interface Part { id: string; kind: PartKind; fields: Record<string, unknown> }
export type LineKind = "drive" | "probe" | "return";
export interface Line { id: string; kind: LineKind; carrier: number | null; terminal: string; stages: string[] }
export interface Wire { id: string; source: string; target: string; via?: string }
export type Measurement = { ns: number | null } & (
  { kind: "wire"; wire: string } | { kind: "round_trip" | "probe"; carrier: number | null }
);
export interface Composition { version: 1; parts: Part[]; lines: Line[]; wires: Wire[]; measurements: Measurement[] }
export interface CompositionPreview {
  control_system: { controllers?: unknown[]; reference_clock_ghz?: number };
  graph: string;
  explanation: string;
  device?: { name: string; clock_ghz: number; carriers: number[] };
  mlir?: string;
}

export const compositionExtension = ".electronics.json";
export const starterCompositionFile = `starter${compositionExtension}`;
export const starterCompositionPath = `devices/${starterCompositionFile}`;
export const defaultCompositionPath = "devices/control.electronics.json";
export const lineLabels: Record<LineKind, string> = { drive: "Drive", probe: "Probe", return: "Return" };
export const measurementLabels = { wire: "Wire latency", round_trip: "Readout round trip", probe: "Probe delay" };

export function blankComposition(): Composition {
  return { version: 1, parts: [], lines: [], wires: [], measurements: [] };
}

export function createPart(kind: PartKind, id: string): Part {
  const fields = Object.fromEntries(partFields[kind].flatMap(field =>
    field.type === "number" ? [[field.name, field.initial]] : []));
  return { id, kind, fields };
}

export function exampleComposition(): Composition {
  return {
    version: 1,
    parts: [
      { id: "reference", kind: "Reference", fields: { ghz: 0.01 } },
      { id: "sequencer", kind: "Sequencer", fields: { clock_ghz: 2, reference: "reference" } },
      { id: "drive-dac", kind: "DAC", fields: { rate_ghz: 2, grid_samples: 2 } },
      { id: "probe-dac", kind: "DAC", fields: { rate_ghz: 2, grid_samples: 2 } },
      { id: "adc", kind: "ADC", fields: { rate_ghz: 2, pipeline_ns: 8 } },
      { id: "tones", kind: "Tones", fields: { count: 2 } },
      { id: "memory", kind: "Memory", fields: { samples: 65536 } },
      { id: "discriminator", kind: "Discriminator", fields: { latency_ns: 12 } },
      { id: "digital-link", kind: "DigitalLink", fields: { latency_ns: 4 } },
      { id: "drive-out", kind: "Output", fields: { sequencer: "sequencer", dacs: ["drive-dac"], tones: "tones", memory: "memory" } },
      { id: "probe-out", kind: "Output", fields: { sequencer: "sequencer", dacs: ["probe-dac"], tones: "tones", memory: "memory" } },
      { id: "readout-in", kind: "Input", fields: { sequencer: "sequencer", adc: "adc", discriminator: "discriminator", tones: "tones" } },
      { id: "cable", kind: "Cable", fields: { delay_ns: 2, loss_db: 1 } },
    ],
    lines: [
      { id: "drive", kind: "drive", carrier: 0, terminal: "drive-out", stages: ["cable"] },
      { id: "probe", kind: "probe", carrier: 0, terminal: "probe-out", stages: ["cable"] },
      { id: "return", kind: "return", carrier: 0, terminal: "readout-in", stages: ["cable"] },
    ],
    wires: [{ id: "feedback", source: "readout-in", target: "sequencer", via: "digital-link" }],
    measurements: [],
  };
}

export function sharedReadoutExample(first: number, second: number): Composition {
  const example = exampleComposition();
  const parts = example.parts.map(part => part.id === "probe-out"
    ? { ...part, fields: { ...part.fields, memory: "probe-memory" } }
    : part);
  return {
    ...example,
    parts: [...parts,
      { id: "probe-memory", kind: "Memory", fields: { samples: 65536 } },
      { id: "return-cable", kind: "Cable", fields: { delay_ns: 4 } },
    ],
    lines: [...example.lines.map(line => ({ ...line, carrier: first })),
      ...example.lines.map(line => ({
        ...line, id: `${line.id}-2`, carrier: second,
        stages: line.kind === "return" ? ["return-cable"] : line.stages,
      })),
    ],
    wires: [],
  };
}

export function nextId(base: string, doc: Composition) {
  const used = new Set([...doc.parts, ...doc.lines, ...doc.wires].map(row => row.id));
  if (!used.has(base)) return base;
  let suffix = 2;
  while (used.has(`${base}-${suffix}`)) suffix++;
  return `${base}-${suffix}`;
}

function object(value: unknown): value is Record<string, unknown> {
  return Boolean(value && typeof value === "object" && !Array.isArray(value));
}

const stringList = (value: unknown): value is string[] => Array.isArray(value) && value.every(item => typeof item === "string");
const numericDraft = (value: unknown) => value === null || typeof value === "number";
const owns = (record: object, key: string) => Object.prototype.hasOwnProperty.call(record, key);

export function parseComposition(text: string): Composition {
  const parsed: unknown = JSON.parse(text);
  if (!object(parsed) || parsed.version !== 1 || !Array.isArray(parsed.parts) || !Array.isArray(parsed.lines)
    || (parsed.wires !== undefined && !Array.isArray(parsed.wires))
    || (parsed.measurements !== undefined && !Array.isArray(parsed.measurements))) {
    throw new Error("Choose a version 1 control electronics document.");
  }
  const wires = parsed.wires ?? [];
  const measurements = parsed.measurements ?? [];
  const part = (row: unknown) => object(row) && typeof row.id === "string"
    && typeof row.kind === "string" && owns(partFields, row.kind) && object(row.fields);
  const line = (row: unknown) => object(row) && typeof row.id === "string" && typeof row.kind === "string"
    && owns(lineLabels, row.kind) && numericDraft(row.carrier) && typeof row.terminal === "string" && stringList(row.stages);
  const wire = (row: unknown) => object(row) && typeof row.id === "string" && typeof row.source === "string"
    && typeof row.target === "string" && (row.via === undefined || row.via === null || typeof row.via === "string");
  const measurement = (row: unknown) => object(row) && numericDraft(row.ns) && (row.kind === "wire"
    ? typeof row.wire === "string" : (row.kind === "round_trip" || row.kind === "probe") && numericDraft(row.carrier));
  if (!parsed.parts.every(part) || !parsed.lines.every(line) || !wires.every(wire) || !measurements.every(measurement)) {
    throw new Error("A part or connection has an invalid shape. Open the source file in Compiler to repair it.");
  }
  return { ...parsed, wires, measurements } as unknown as Composition;
}

export function renamePart(doc: Composition, oldId: string, newId: string): Composition {
  const replace = (id: string) => id === oldId ? newId : id;
  return {
    ...doc,
    parts: doc.parts.map(part => {
      if (part.id === oldId) return { ...part, id: newId };
      const fields = { ...part.fields };
      for (const field of partFields[part.kind]) {
        const value = fields[field.name];
        if (field.type === "ref" && typeof value === "string") fields[field.name] = replace(value);
        if (field.type === "refs" && stringList(value)) fields[field.name] = value.map(replace);
      }
      return { ...part, fields };
    }),
    lines: doc.lines.map(line => ({ ...line, terminal: replace(line.terminal), stages: line.stages.map(replace) })),
    wires: doc.wires.map(wire => ({ ...wire, source: replace(wire.source), target: replace(wire.target),
      ...(wire.via ? { via: replace(wire.via) } : {}) })),
  };
}

export function disconnectPart(doc: Composition, id: string): Composition {
  return {
    ...doc,
    parts: doc.parts.filter(part => part.id !== id).map(part => {
      const fields = { ...part.fields };
      for (const field of partFields[part.kind]) {
        const value = fields[field.name];
        if (field.type === "ref" && value === id) delete fields[field.name];
        if (field.type === "refs" && stringList(value)) fields[field.name] = value.filter(name => name !== id);
      }
      return { ...part, fields };
    }),
    lines: doc.lines.map(line => ({
      ...line, terminal: line.terminal === id ? "" : line.terminal, stages: line.stages.filter(stage => stage !== id),
    })),
    wires: doc.wires.map(wire => {
      const next = { ...wire, source: wire.source === id ? "" : wire.source, target: wire.target === id ? "" : wire.target };
      if (next.via === id) delete next.via;
      return next;
    }),
  };
}
