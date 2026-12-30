// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { IqRecording } from "../../pulse/recordedIq";
import type { SimulationModel } from "../../pulse/simulationModel";

export type Fields = Record<string, unknown>;

export interface RecordedRecipe {
  name?: string;
  target?: string;
  routine?: { kind?: string; source?: string; entry?: string; options?: Fields };
}

export interface RecordedSourceInput {
  path: string;
  revision: string;
  size: number;
}

export interface RecordedRun {
  id: string;
  action: string;
  status: string;
  created_at?: string;
  input_revision?: string;
  reproduced_from?: string;
  source_revision?: string;
  recorded_iq?: IqRecording["origin"];
  recipe?: RecordedRecipe;
  recipe_path?: string;
  point_index?: number;
  point_count?: number;
  completed_points?: number;
  decoder_point?: number | null;
  execution?: { mode?: string; backend?: string };
  simulation_model?: SimulationModel;
  files?: Record<string, unknown>;
  source_inputs?: RecordedSourceInput[];
  results?: RecordedPoint[];
  schedule?: unknown;
  artifacts?: unknown;
  diagnostics?: unknown[];
  error?: unknown;
  editor_draft?: boolean;
  visual_source?: { path: string; source: string };
}

export interface RecordedPoint {
  index: number;
  point?: Fields;
  display_point?: Fields;
  metrics?: Fields;
  populations?: number[];
  schedule?: unknown;
  artifacts?: unknown;
  partial?: boolean;
  measurements?: unknown;
  branches?: unknown;
  branch_count?: number;
  record_count?: number;
}

export interface RecordedArtifact {
  name: string;
  encoding: "utf-8" | "base64" | "download";
  size: number;
  text: string;
}

export interface ScheduleEvent {
  index: number;
  kind: string;
  label: string;
  lane: string;
  start?: number;
  duration?: number;
  unit: string;
  qudits?: number[];
  conditions: unknown[];
  raw: Fields;
}

export interface TimelineLane {
  label: string;
  events: { event: ScheduleEvent; tier: number }[];
  tiers: number;
}

export interface RecordedTimeline {
  events: ScheduleEvent[];
  lanes: TimelineLane[];
  min: number;
  max: number;
  unit: string;
  hiddenTiming: number;
}

export interface Waveform {
  loopBody?: boolean;
  index: number;
  event: Fields;
  definition: unknown;
  i: number[];
  q: number[];
  rate?: number;
}

export interface RecordedReadoutRoute {
  logicalLine: number;
  qudit?: number;
  controller?: number;
  driver?: string;
  physicalPlace?: number;
}

interface SharedOutput {
  qudits: number[];
  toneCapacity: number;
}

export interface RecordedDriveTone {
  eventIndex: number;
  instruction: string;
  logicalLine: number;
  qudit: number;
  slot: number;
  startCycles?: number;
  durationCycles?: number;
}

export interface RecordedSharedOutput extends SharedOutput {
  tones: RecordedDriveTone[];
}

export const record = (value: unknown): Fields =>
  value !== null && typeof value === "object" && !Array.isArray(value) ? value as Fields : {};

export const scalar = (value: unknown): number | undefined =>
  typeof value === "number" && Number.isFinite(value) ? value : undefined;

const number = (...values: unknown[]) => values.map(scalar).find(value => value !== undefined);
const label = (value: unknown) => typeof value === "string" || typeof value === "number" ? String(value) : undefined;

function controlIndex(value: unknown) {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0 ? value : undefined;
}

export function sharedOutput(line: Fields): SharedOutput | undefined {
  if (line.broadcast === true || line.frequency_hz != null || !Array.isArray(line.qudits)) return;
  const qudits = [...new Set<number>(line.qudits)];
  const capacity = controlIndex(line.max_concurrent_tones ?? 1);
  if (qudits.length < 2 || qudits.length !== line.qudits.length || qudits.some(qudit => controlIndex(qudit) === undefined) ||
    capacity === undefined || capacity === 0) return;
  return { qudits: qudits.sort((a, b) => a - b), toneCapacity: capacity };
}

export function recordedSharedOutputs(payload: unknown, role: "drive" | "readout"): RecordedSharedOutput[] {
  const program = record(payload);
  if (program.format !== "cudaq-pulse.controller/1" || !Array.isArray(program.lines)) return [];
  const outputs = new Map<string, RecordedSharedOutput>();
  const lines = new Map<number, { qudit: number; output: RecordedSharedOutput }>();
  for (const value of program.lines) {
    const line = record(value);
    if (line.role !== role || line.max_concurrent_tones == null) continue;
    const logicalLine = controlIndex(line.line);
    const qudit = controlIndex(line.qudit);
    const group = sharedOutput(line);
    if (logicalLine === undefined || qudit === undefined || !group?.qudits.includes(qudit)) continue;
    const key = JSON.stringify([group.qudits, group.toneCapacity]);
    let output = outputs.get(key);
    if (!output) {
      output = { ...group, tones: [] };
      outputs.set(key, output);
    }
    lines.set(logicalLine, { qudit, output });
  }
  if (Array.isArray(program.events)) program.events.forEach((value, eventIndex) => {
    const event = record(value);
    if (typeof event.kind !== "string") return;
    const logicalLine = controlIndex(event.line);
    const slot = controlIndex(event.tone_slot);
    if (logicalLine === undefined || slot === undefined) return;
    const line = lines.get(logicalLine);
    if (!line || slot >= line.output.toneCapacity || (event.qudit !== undefined && event.qudit !== line.qudit)) return;
    line.output.tones.push({
      eventIndex, instruction: event.kind, logicalLine, qudit: line.qudit, slot,
      startCycles: scalar(event.start_cycles), durationCycles: scalar(event.duration_cycles),
    });
  });
  return [...outputs.values()];
}

export function requestedControllerPartition(options: Fields | undefined) {
  const controller = record(options?.controller);
  if (options?.controller_export === false || controller.version === 2) return undefined;
  return controlIndex(controller.controller);
}

export function recordedControllerPartition(payload: unknown) {
  const program = record(payload);
  const index = controlIndex(program.controller);
  if (program.format !== "cudaq-pulse.controller/1" || index === undefined) return undefined;
  return {
    index,
    clockGHz: scalar(program.clock_ghz),
    sampleRateGHz: program.sample_rate_ghz === null ? null : scalar(program.sample_rate_ghz),
  };
}

export function broadcastQudits(event: ScheduleEvent) {
  return event.qudits && event.qudits.length > 1 ? event.qudits.map(qudit => `q${qudit}`).join(", ") : undefined;
}

export function controllerReadoutRoutes(payload: unknown, schedule?: unknown): RecordedReadoutRoute[] {
  const program = record(payload);
  if (program.format !== "cudaq-pulse.controller/1" || !Array.isArray(program.lines)) return [];

  const controller = controlIndex(program.controller);
  const limits = record(program.limits);
  const driver = [limits.backend, limits.model, limits.version]
    .filter((part): part is string => typeof part === "string" && part.trim().length > 0).join(" · ") || undefined;
  const places = record(schedule).line_places;
  // A controller partition may contain a subset with renumbered lines.
  const fullPlaces = Array.isArray(places) && places.length === program.lines.length ? places : undefined;
  return program.lines.flatMap(value => {
    const line = record(value);
    const logicalLine = controlIndex(line.line);
    if (line.role !== "readout" || logicalLine === undefined) return [];
    return [{ logicalLine, qudit: controlIndex(line.qudit), controller, driver,
      physicalPlace: controlIndex(fullPlaces?.[logicalLine]) }];
  });
}

export function scheduleEvents(schedule: unknown): ScheduleEvent[] {
  const metadata = record(schedule);
  const rows = Array.isArray(schedule) ? schedule : metadata.events ?? metadata.instructions;
  const events = Array.isArray(rows) ? rows : [];
  const motion = Array.isArray(metadata.motion_events) ? metadata.motion_events : [];
  const existingIds = new Set(events.map(row => record(row).id));
  const instructions = [...events, ...motion.filter(row => {
    const id = record(row).id;
    return id === undefined || !existingIds.has(id);
  })];

  const clock = scalar(metadata.clock_ghz);
  const tick = number(metadata.tick_ns, metadata.clock_period_ns, clock && clock > 0 ? 1 / clock : undefined);
  const scale = tick !== undefined && tick > 0 ? tick : undefined;
  return instructions.map((value, index) => {
    const raw = record(value);
    const explicitStart = scalar(raw.start_ns);
    const explicitEnd = scalar(raw.end_ns);
    const explicitDuration = scalar(raw.duration_ns);
    const rawStart = number(raw.start_tick, raw.start_ticks, raw.start_cycle, raw.start_cycles, raw.start);
    const rawEnd = number(raw.end_tick, raw.end_ticks, raw.end_cycle, raw.end_cycles, raw.end);
    const rawDuration = number(raw.duration_ticks, raw.duration_cycles, raw.duration);
    const declaredUnit = label(metadata.unit ?? metadata.time_unit);
    const nanoseconds = scale !== undefined || declaredUnit === "ns" || explicitStart !== undefined ||
      explicitEnd !== undefined || explicitDuration !== undefined;
    function timing(explicit: number | undefined, count: number | undefined) {
      if (explicit !== undefined) return explicit;
      if (count === undefined) return undefined;
      if (scale !== undefined) return count * scale;
      if (!nanoseconds || declaredUnit === "ns") return count;
      return undefined;
    }
    const kind = label(raw.operation ?? raw.kind ?? raw.op ?? raw.type) ?? "operation";
    const start = timing(explicitStart, rawStart);
    const end = timing(explicitEnd, rawEnd);
    const duration = timing(explicitDuration, rawDuration) ??
      (start !== undefined && end !== undefined ? Math.max(0, end - start) : undefined);
    const lane = label(raw.channel ?? raw.lane ?? raw.site ?? raw.resource) ??
      (label(raw.line) !== undefined ? `line ${raw.line}` : "program");
    const controller = record(raw.controller);
    const context = Array.isArray(raw.context) ? raw.context.map(record) : [];
    const branches = context.filter(parent => parent.kind === "branch");
    const conditions = Array.isArray(controller.conditions) && controller.conditions.length > 0
      ? controller.conditions : Array.isArray(raw.conditions) ? raw.conditions : branches;
    const transfers = kind === "move" && Array.isArray(raw.moves) ? raw.moves.map(value => {
      const move = record(value);
      const site = (value: unknown) => controlIndex(value) === undefined ? "unknown site" : `site ${value}`;
      const carrier = controlIndex(move.carrier) === undefined ? "Unknown carrier" : `Carrier ${move.carrier}`;
      return `${carrier}: ${site(move.from)} → ${site(move.to)}`;
    }) : [];
    const repeated = context.some(parent => parent.kind === "loop" && (scalar(parent.trips) ?? 0) > 1);
    const motionLabel = transfers.length ? transfers.join(" · ") + (repeated ? " · first iteration" : "") : undefined;
    const operationLabel = kind === "expectation" ? "Expectation" : kind;
    const primary = controlIndex(raw.qudit);
    const members = Array.isArray(raw.qudits) && raw.qudits.length > 0 && raw.qudits.every(id => controlIndex(id) !== undefined) &&
      (primary === undefined || raw.qudits.includes(primary)) ? [...new Set<number>(raw.qudits)] : undefined;
    return { index, kind, label: label(raw.label ?? raw.name) ?? motionLabel ?? operationLabel, lane, start, duration,
      unit: nanoseconds ? "ns" : declaredUnit ?? "ticks", ...(members && { qudits: members }), conditions, raw };
  });
}

export function buildTimeline(events: ScheduleEvent[], schedule: unknown): RecordedTimeline {
  const unit = events.find(event => event.start !== undefined)?.unit ?? events[0]?.unit ?? "ns";
  const grouped = new Map<string, ScheduleEvent[]>();
  let min = 0;
  const metadata = record(schedule);
  let max = unit === "ns" ? scalar(metadata.duration_ns) ?? 0 : 0;
  let hiddenTiming = 0;
  for (const event of events) {
    if (event.start === undefined || event.unit !== unit) {
      hiddenTiming += 1;
      continue;
    }
    min = Math.min(min, event.start);
    max = Math.max(max, event.start + (event.duration ?? 0));
    const lane = grouped.get(event.lane);
    if (lane) lane.push(event);
    else grouped.set(event.lane, [event]);
  }
  const lanes: TimelineLane[] = [];
  for (const [lane, entries] of grouped) {
    const ends: number[] = [];
    const timed = [...entries].sort((a, b) => a.start! - b.start! || a.index - b.index);
    const trackEvents = timed.map(event => {
      const start = event.start!;
      const duration = Math.max(event.duration ?? 0, (max - min) / 120);
      const free = ends.findIndex(end => end <= start);
      const tier = free === -1 ? ends.length : free;
      ends[tier] = start + duration;
      return { tier, event };
    });
    lanes.push({ label: lane, events: trackEvents, tiers: ends.length });
  }
  return { events, lanes, min, max: max > min ? max : min + 1, unit, hiddenTiming };
}

const shades = {
  readout: ["--pl-sig-probe", "#38bdf8"], time: ["--pl-sig-wait", "#a855f7"], control: ["--pl-sig-control", "#f59e0b"], pulse: ["--pl-sig-drive", "#76b900"],
  motion: ["--pl-sig-feedback", "#2dd4bf"],
} as const;

// Canvas fills cannot read var(), so resolve the signal token for the active theme.
function tone([token, fallback]: readonly [string, string]) {
  if (typeof document === "undefined") return fallback;
  return getComputedStyle(document.documentElement).getPropertyValue(token).trim() || fallback;
}

export function operationTone(kind: string) {
  if (kind === "move") return tone(shades.motion);
  if (/acq|measure|capture|readout/i.test(kind)) return tone(shades.readout);
  if (/wait|sync|barrier|delay/i.test(kind)) return tone(shades.time);
  if (/freq|phase|frame|gain|offset|register|set_/i.test(kind)) return tone(shades.control);
  return tone(shades.pulse);
}

export function formatValue(value: unknown): string {
  if (typeof value === "number" && Number.isFinite(value)) {
    return new Intl.NumberFormat("en-US", { maximumSignificantDigits: 8, useGrouping: false }).format(value);
  }
  if (value === undefined || value === null) return "—";
  return typeof value === "object" ? JSON.stringify(value) : String(value);
}

export function statusLabel(status: string) {
  return status.replace(/_/g, " ").replace(/^./, character => character.toUpperCase());
}

const active = new Set(["queued", "pending", "running", "cancelling", "cancel_requested"]);

export const isActive = (status?: string) => status ? active.has(status) : false;

export function getArtifacts(artifacts: unknown): string[] {
  if (Array.isArray(artifacts)) return artifacts.flatMap(entry => {
    const item = record(entry);
    return label(typeof entry === "string" ? entry : item.name ?? item.id) ?? [];
  });
  return Object.keys(record(artifacts));
}

export function artifactLabel(name: string) {
  switch (name) {
    case "controller": return "Controller program";
    case "measurement_branches": return "Measurement branches";
    case "acquisition_windows": return "Acquisition windows";
    case "shot_records": return "Shot records";
    case "iq_samples": return "IQ samples";
    case "density_matrix": return "Final density matrix";
    case "schedule": return "Schedule";
    case "scheduled_mlir": return "Scheduled MLIR";
    case "scheduled_bytecode": return "Scheduled bytecode";
    case "generic_mlir": return "Generic MLIR";
    default: return name;
  }
}

export function sourceQuery(run: RecordedRun, point?: RecordedPoint, event?: ScheduleEvent) {
  const raw = event?.raw ?? {};
  const location = record(raw.source ?? raw.location);
  const reference = typeof raw.source === "string" ? raw.source :
    typeof raw.location === "string" ? raw.location : label(location.path ?? location.file);
  const primary = run.visual_source?.source ?? run.recipe?.routine?.source;
  const files = Object.keys(run.files ?? {});
  const recorded = reference ? files.find(path => path === reference) ??
    files.filter(path => reference.endsWith(`/${path}`)).sort((a, b) => b.length - a.length)[0] : undefined;
  const source = recorded ?? primary;
  if (!source || (files.length > 0 && !files.includes(source)) || /\.(?:mlirbc|packed|bin)$/i.test(source)) return undefined;
  const line = number(location.line, raw.source_line);
  const params = new URLSearchParams({ run: run.id, source });
  if (line !== undefined && Number.isInteger(line) && line >= 1 && (recorded || reference === primary || !reference)) {
    params.set("line", String(line));
  }
  if (point) params.set("point", String(point.index));
  return { path: source, href: `/?${params}`, line: params.get("line") };
}

export function graphQuery(run: RecordedRun, point?: RecordedPoint, event?: ScheduleEvent) {
  if (!run.visual_source) return null;
  const params = new URLSearchParams({ run: run.id, source: run.visual_source.source, visual: "recorded" });
  const operation = event?.raw.operation_id;
  if (typeof operation === "string") params.set("operation", operation);
  if (point) params.set("point", String(point.index));
  return `/?${params}`;
}

function numericSamples(value: unknown): number[] {
  return Array.isArray(value) && value.every(item => scalar(item) !== undefined) ? value as number[] : [];
}

function* waveformEvents(events: unknown[], loopBody = false): Generator<{ event: Fields; loopBody: boolean }> {
  for (const raw of events) {
    const event = record(raw);
    if (event.kind === "loop" && Array.isArray(event.body)) {
      yield* waveformEvents(event.body, true);
    } else {
      yield { event, loopBody };
    }
  }
}

export function getWaveforms(payload: unknown): Waveform[] {
  const program = record(payload);
  const events = program.events;
  if (!Array.isArray(events)) return [];
  const library = Array.isArray(program.waveforms) ? program.waveforms : [];
  const sharedSamples = Array.isArray(program.samples) ? program.samples : [];
  const lines = Array.isArray(program.lines) ? program.lines.map(record) : [];
  return [...waveformEvents(events)].flatMap(({ event, loopBody }, index) => {
    if (event.waveform === null || event.waveform === undefined) return [];
    const address = scalar(event.waveform);
    const definition = address !== undefined ? library[address] ?? event.waveform : event.waveform;
    const samples = record(event.samples ?? (address !== undefined ? sharedSamples[address] : undefined));
    if (program.format === "cudaq-pulse.controller/2") {
      const line = lines.find(item => item.line === event.line);
      const qudits = line?.qudits;
      const tone = Array.isArray(event.tones) && event.tones.length === 1 ? record(event.tones[0]) : {};
      event = {
        ...event,
        qudit: event.qudit ?? (Array.isArray(qudits) && qudits.length === 1 ? qudits[0] : undefined),
        frequency_hz: event.frequency_hz ?? tone.frequency_hz,
        phase_rad: event.phase_rad ?? tone.phase_rad,
      };
    }
    return [{ index, event, definition, loopBody, i: numericSamples(samples.re), q: numericSamples(samples.im),
      rate: scalar(program.sample_rate_ghz) }];
  });
}
