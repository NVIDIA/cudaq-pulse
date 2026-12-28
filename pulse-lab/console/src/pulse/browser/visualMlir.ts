// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** Emits unscheduled Pulse MLIR. Resource placement and timing belong to the C ABI. */
import { gaussianAreaPlan, maxSolvedCycles, solveMeasuredGaussianArea } from "./gaussianArea";
import { migrateKinds } from "./visualVocabulary";

type Fields = Record<string, unknown>;
type Unit = "" | "ns" | "Hz" | "rad" | "cycles";
type Parameter = { name: string; type: "float" | "integer"; unit: Unit; default: number };
type Transition = [lower: number, upper: number];
type PhysicalLine = { place: number; transition?: Transition };
type Channel = { id: string; kind: "drive" | "broadcast_drive" | "readout" | "coupling" | "move"; carriers: number[]; name?: string; physical?: PhysicalLine; index?: number };
type SiteMove = { carrier: number; from: number; to: number };
type Lane = { line: string; tone?: string; alternateTones?: Record<string, string> };
type ResultType = "waveform" | "measurement" | "probe" | "decision" | "number_float" | "number_integer";
type Result = { name: string; type: ResultType } | { name: string; type: "pending"; declaration: ClassicalFunction; waited: boolean };
type Observation = { carrier: number; operator: "number" | "parity"; metric: string };
type BlockContext = { channels: Map<string, string>; parameters: Map<string, unknown>; carriers: Map<number, number> };
type BlockExport = { name: string; type: "waveform" | "measurement" | "probe" | "decision"; destination?: string };
type BlockExpansion = { body: Fields[]; exports: BlockExport[] };
type Link = { id: string; index: number; name?: string };
type Reply = "bit" | "float" | "integer";
type Handler = "none" | "identity" | "not_bit";
type ClassicalFunction = { name: string; device: number; key: number; reply: Reply; handler: Handler; min: number; nominal: number; max: number };

const quditType = "!pulse.qudit";
const waveformType = "!pulse.waveform";
const toneType = "!pulse.tone";
const lineTypes = { drive: "!pulse.drive_line", broadcast_drive: "!pulse.drive_line", readout: "!pulse.readout_line", coupling: "!pulse.coupling_line", move: "!pulse.move_line" };
const toneChanges = { frequency: "shift_frequency", set_frequency: "set_frequency", phase: "shift_phase", set_phase: "set_phase" } as const;
const arithmetic = { "+": "addf", "-": "subf", "*": "mulf", "/": "divf" } as const;
const shapes = new Set(["square", "gaussian", "cosine", "tanh_ramp", "drag", "gaussian_square"]);
const toneOperations = new Set([...shapes, ...Object.keys(toneChanges), "drive_waveform"]);
const calibratedGates = new Set(["X", "X90", "Y", "Y90", "Z", "S", "T"]);
const wireTypes = { bit: "bits:1", float: "f64", integer: "i64" } as const;
const replyTypes = { bit: "i1", float: "f64", integer: "i64" } as const;
export const browserVisualShapes: ReadonlySet<string> = new Set([...shapes, "samples"]);
export const browserVisualOperations: ReadonlySet<string> = new Set([
  ...shapes, ...Object.keys(toneChanges), "waveform", "waveform_math", "drive_waveform", "wait", "sync", "sequence", "parallel",
  "calibrated_gate", "gaussian_area", "measure", "probe", "acquire", "conditional", "conditional_logic", "repeat", "round_period", "expectation", "include",
  "classical_submit", "classical_wait", "classical_compare", "variable_wait", "move", "schedule_region",
]);
const units = new Set<unknown>(["", "ns", "Hz", "rad", "cycles"]);
const scalarFields = ["duration_ns", "amplitude", "sigma_ns", "beta_ns", "width_ns", "hz", "radians", "gain", "gain_q", "offset_cycles", "area_rad"];

function object(value: unknown, label: string): Fields {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error(`${label} must be an object.`);
  return value as Fields;
}

function list(value: unknown, label: string, limit = 1000): unknown[] {
  if (!Array.isArray(value) || value.length > limit) throw new Error(`${label} must be a list of at most ${limit} items.`);
  return value;
}

function identifier(value: unknown, label: string, symbol = false): string {
  const pattern = symbol ? /^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$/ : /^[A-Za-z_][A-Za-z0-9_]{0,79}$/;
  if (typeof value !== "string" || !pattern.test(value)) throw new Error(`Choose a valid ${label}.`);
  return value;
}

function numeric(value: unknown, label: string): number {
  if (typeof value !== "number" || !Number.isFinite(value) || Math.abs(value) > 1e18) {
    throw new Error(`${label} must be a finite number within ±10¹⁸.`);
  }
  return value;
}

function integer(value: unknown, label: string, min: number, max: number): number {
  const number = numeric(value, label);
  if (!Number.isSafeInteger(number) || number < min || number > max) throw new Error(`${label} must be an integer between ${min} and ${max}.`);
  return number;
}

function sampleRateRatio(rate: number, clockPeriodFs: number) {
  const [decimal, exponent = "0"] = rate.toString().split("e");
  const [whole, fractional = ""] = decimal.split(".");
  const power = Number(exponent) - fractional.length;
  let numerator = BigInt(whole + fractional) * BigInt(clockPeriodFs);
  let denominator = 1_000_000n;
  if (power < 0) denominator *= 10n ** BigInt(-power);
  else numerator *= 10n ** BigInt(power);
  let left = numerator;
  let right = denominator;
  while (right) [left, right] = [right, left % right];
  numerator /= left;
  denominator /= left;
  const limit = 1n << 63n;
  if (numerator >= limit || denominator >= limit) throw new Error("The sample rate cannot be represented as a controller-clock ratio.");
  return { numerator, denominator };
}

function operationList(value: unknown): Fields[] {
  return list(value ?? [], "Operations").map(row => object(row, "Operation"));
}

function channel(value: unknown, preserveCarrierOrder = false): Channel {
  const row = object(value, "Channel");
  const id = identifier(row.id, "channel ID", true);
  const kind = row.kind;
  if (kind === "move") {
    if (row.carrier !== undefined || row.carriers !== undefined) throw new Error(`Motion channel ${id} uses a move line index.`);
    return { id, kind, carriers: [], index: integer(row.index ?? 0, "Move line index", 0, 1_000_000) };
  }
  if (kind !== "drive" && kind !== "broadcast_drive" && kind !== "readout" && kind !== "coupling") {
    throw new Error(`Channel ${id} must use a drive, broadcast drive, readout, coupling, or move line.`);
  }
  const name = row.line == null || row.line === "" ? undefined : capturedName(row.line, "line");
  if (name && kind === "coupling") throw new Error(`Channel ${id} uses coupling carriers to identify its line.`);
  const multiCarrier = kind === "coupling" || kind === "broadcast_drive";
  const physical = multiCarrier ? list(row.carriers, kind === "coupling" ? "Coupling carriers" : "Broadcast carriers", kind === "coupling" ? 2 : 128) : [row.carrier];
  if ((multiCarrier && row.carrier !== undefined) || (!multiCarrier && row.carriers !== undefined)
      || (kind === "broadcast_drive" && row.index !== undefined)) {
    throw new Error(`Channel ${id} has incompatible carrier fields.`);
  }
  const carriers = physical.map(carrier => integer(carrier, "Physical carrier", 0, 1_000_000));
  if (!preserveCarrierOrder) carriers.sort((a, b) => a - b);
  if (kind === "broadcast_drive" && carriers.length < 2) throw new Error(`Broadcast drive ${id} needs at least two distinct carriers.`);
  if (!carriers.length || new Set(carriers).size !== carriers.length) throw new Error(`Channel ${id} needs distinct carriers.`);
  return { id, kind, carriers, name };
}

function parameter(value: unknown): Parameter {
  const row = object(value, "Parameter");
  const name = identifier(row.name, "parameter name");
  const type = row.type ?? "float";
  const unit = row.unit ?? "";
  if ((type !== "float" && type !== "integer") || !units.has(unit)) throw new Error(`Parameter ${name} needs a numeric type and a supported unit.`);
  const amount = numeric(row.default ?? 0, `Default for ${name}`);
  if (type === "integer" && !Number.isSafeInteger(amount)) throw new Error(`Default for ${name} must be an integer.`);
  return { name, type, unit: unit as Unit, default: amount };
}

function blockLibrary(value: unknown): Map<string, Fields> {
  const rows = Object.entries(object(value ?? {}, "Visual block library"));
  if (rows.length > 32) throw new Error("A visual block library can hold up to 32 named snapshots.");
  return new Map(rows.map(([name, entry]) => {
    identifier(name, "block name", true);
    const snapshot = object(entry, `Block ${name}`);
    if (Object.prototype.hasOwnProperty.call(snapshot, "program")) {
      rejectUnknown(snapshot, ["program", "origin"], `Block ${name}`);
      if (snapshot.origin != null) {
        const origin = object(snapshot.origin, `Block ${name} origin`);
        rejectUnknown(origin, ["path", "revision"], `Block ${name} origin`);
        if (Object.values(origin).some(value => typeof value !== "string" || value.length > 1000)) {
          throw new Error(`Block ${name} origin fields must be short text values.`);
        }
      }
    }
    const definition = Object.prototype.hasOwnProperty.call(snapshot, "program") ? object(snapshot.program, `Block ${name} program`) : snapshot;
    if (definition.version !== 2) throw new Error(`Block ${name} needs a version 2 snapshot.`);
    return [name, definition];
  }));
}

function rejectUnknown(fields: Fields, names: Iterable<string>, label: string) {
  const known = new Set(names);
  const extra = Object.keys(fields).find(key => !known.has(key));
  if (extra !== undefined) throw new Error(`${label} contains unsupported field ${extra}.`);
}

const defaultTransition: Transition = [0, 1];

function transition(value: unknown): Transition {
  if (!Array.isArray(value) || value.length !== 2) throw new Error("Specify two transition levels.");
  const lower = integer(value[0], "Lower transition level", 0, 127);
  const upper = integer(value[1], "Upper transition level", 0, 127);
  if (lower >= upper) throw new Error("The transition's lower level must be below its upper level.");
  return [lower, upper];
}

function sameTransition(value: unknown, expected: Transition): boolean {
  return Array.isArray(value) && value.length === 2 && value[0] === expected[0] && value[1] === expected[1];
}

function transitionLabel(levels: Transition) { return `[${levels.join(", ")}]`; }

function physicalLine(channel: Channel, options: Fields): PhysicalLine | undefined {
  if (channel.kind !== "drive" && channel.kind !== "readout") return;
  const system = object(options.control_system ?? {}, "Captured control system");
  const carrier = channel.carriers[0];
  const matching = [];
  for (const value of list(system.controllers ?? [], "Captured controllers", 1024)) {
    const limits = object(object(value, "Captured controller").limits ?? {}, "Captured controller limits");
    for (const row of list(limits[`${channel.kind}_lines`] ?? [], "Captured physical lines", 8192)) {
      if (typeof row === "number") {
        if (row === carrier) matching.push({ qudit: carrier } as Fields);
      } else {
        const capture = object(row, "Captured physical line");
        if (capture.qudit === carrier || Array.isArray(capture.qudits) && capture.qudits.includes(carrier)) matching.push(capture);
      }
    }
  }
  if (!channel.name) {
    if (matching.length > 1) throw new Error(`Channel ${channel.id} needs the name of one captured ${channel.kind} line.`);
    return;
  }
  const named = matching.filter(row => row.name === channel.name);
  if (named.length !== 1) throw new Error(`Choose a captured ${channel.kind} line named ${channel.name} for carrier ${carrier}.`);
  const row = named[0];
  if (channel.kind === "drive" && options.own_carrier === true) {
    throw new Error(`Named drive line ${channel.name} needs the host compiler for a target with separate transition carriers.`);
  }
  if (row.qudit !== carrier || row.amplitude_scale_rad_per_ns != null || row.calibrations != null || (row.delay_ns ?? 0) !== 0) {
    throw new Error(`Named line ${channel.name} needs the host compiler for shared lines, line-level calibration overrides, or line delays.`);
  }
  return { place: matching.indexOf(row), transition: row.transition == null ? undefined : transition(row.transition) };
}

function broadcastFrequency(channel: Channel, options: Fields, clock: number): number {
  const label = `Broadcast drive ${channel.id}`;
  const system = object(options.control_system ?? {}, "Captured control system");
  const controllers = list(system.controllers ?? [], "Captured controllers", 1024);
  if (controllers.length !== 1) throw new Error(`${label} needs a captured target with one controller.`);
  const controller = object(controllers[0], "Captured controller");
  const limits = object(controller.limits ?? controller, "Captured controller limits");
  const lines = list(limits.drive_lines ?? [], "Captured drive lines", 8192);
  if (lines.length !== 1) throw new Error(`${label} needs exactly one physical drive line in the captured controller.`);
  const line = object(lines[0], "Captured broadcast line");
  const members = line.qudits;
  if (line.broadcast !== true || !Array.isArray(members) ||
      members.length !== channel.carriers.length ||
      !channel.carriers.every(carrier => members.includes(carrier)) ||
      (channel.name && line.name !== channel.name)) {
    throw new Error(`${label} needs a captured broadcast line with carriers [${channel.carriers.join(", ")}]${channel.name ? ` named ${channel.name}` : ""}.`);
  }
  const fields = new Set(["qudits", "broadcast", "name", "frequency_hz", "max_concurrent_tones", "delay_ns"]);
  if ((line.delay_ns ?? 0) !== 0 || (line.max_concurrent_tones ?? 1) !== 1
      || Object.entries(line).some(([name, value]) => value != null && !fields.has(name))) {
    throw new Error(`${label} needs the Python or Rust compiler for captured line delays, overrides, or tone limits.`);
  }
  if ((controller.index ?? 0) !== 0 || (controller.grid_cycles ?? 1) !== 1 ||
      (limits.cycles_per_timestep ?? 1) !== 1 || (limits.instruction_cycles ?? 1) !== 1 ||
      (limits.min_idle_cycles ?? 0) !== 0 || (limits.clock_skew_cycles ?? 0) !== 0 ||
      [limits.clock_ghz, limits.sample_rate_ghz].some(rate =>
        rate != null && Math.abs(numeric(rate, "Captured clock or sample rate") - clock) / clock > 1e-12) ||
      [controller.clock_ratio, controller.sample_rate, controller.samples_per_controller_cycle].some(ratio =>
        ratio != null && (!Array.isArray(ratio) || ratio.length !== 2 || ratio[0] !== 1 || ratio[1] !== 1)) ||
      controller.persistent_tone_state === true ||
      [controller.max_program_duration_cycles, limits.waveform_memory_samples, limits.max_frequencies_per_line,
        limits.max_pulses, limits.max_slew_per_ns, limits.max_frequency_offset_hz].some(value => value != null) ||
      (limits.max_line_instructions != null && Object.keys(object(limits.max_line_instructions, "Captured line limits")).length)) {
    throw new Error(`${label} needs the Python or Rust compiler for captured controller timing or limits.`);
  }
  if (line.frequency_hz != null && (options.own_carrier === true || options.frequency_frame === "shared_reference")) {
    throw new Error(`${label} needs absolute carrier frequencies for its explicit line frequency.`);
  }
  if (options.own_carrier === true) return 0;
  const frequencies = options.drive_frequencies_hz;
  const tones = channel.carriers.map(carrier =>
    numeric(Array.isArray(frequencies) ? frequencies[carrier] : undefined, `Captured drive frequency for carrier ${carrier}`));
  if (line.frequency_hz != null) return numeric(line.frequency_hz, `Frequency for ${label}`);
  if (tones.some(frequency => frequency !== tones[0])) {
    throw new Error(`${label} needs a shared carrier frequency or an explicit line frequency.`);
  }
  return tones[0];
}

function dispatchKey(name: string) {
  let key = 2166136261;
  for (const character of name) key = Math.imul(key ^ character.charCodeAt(0), 16777619);
  return key >>> 0;
}

function capturedName(value: unknown, role: "line" | "link"): string {
  if (typeof value !== "string" || !value.trim() || value.length > 120 || /[\u0000-\u001F]/.test(value)) {
    throw new Error(`Choose a valid captured ${role} name.`);
  }
  return value;
}

class VisualMlir {
  readonly lines: string[] = [];
  readonly sourceMap: Record<string, { start_line: number; end_line: number }> = Object.create(null);
  readonly channels = new Map<string, Channel>();
  readonly functions = new Map<string, ClassicalFunction>();
  readonly parameters = new Map<string, Parameter>();
  readonly carriers = new Map<number, string>();
  readonly used = new Set<string>();
  readonly observations: Observation[] = [];
  readonly ids = new Set<string>();
  readonly clockPeriod: number;
  readonly clock: number;
  private expandedOperations = 0;
  private includes = new WeakMap<Fields, BlockExpansion>();
  private links = new Map<string, Link>();
  private linkValues = new Map<number, string>();
  private linkModels = new Map<number, Fields>();
  private physical = false;
  private broadcast?: { channel: Channel; frequency: number };
  private selectedTransitions = new Map<string, Map<string, Transition>>();
  private moves = new WeakMap<Fields, SiteMove[]>();
  private branchDepth = 0;
  private waitSites = 0;
  private sequence = 0;
  private depth = 2;

  constructor(readonly document: Fields, readonly options: Fields) {
    const clock = numeric(options.clock_ghz ?? 2, "Controller clock");
    if (clock <= 0 || clock > 1000) throw new Error("Choose a positive controller clock at or below 1,000 GHz.");
    this.clockPeriod = Math.round(1e6 / clock);
    this.clock = 1e6 / this.clockPeriod;
    if (!Number.isSafeInteger(this.clockPeriod) || Math.abs(this.clock - clock) / clock > 1e-12) {
      throw new Error("The controller clock must correspond to a whole number of femtoseconds per cycle.");
    }
    const addresses = new Set<string>();
    for (const value of list(document.channels ?? [], "Channels", 128)) {
      const raw = object(value, "Channel");
      if (raw.kind === "link") {
        const id = identifier(raw.id, "classical link ID", true);
        const index = integer(raw.index ?? 0, "Classical link index", 0, 1_000_000);
        const address = `link:${index}`;
        if (raw.carrier !== undefined || raw.carriers !== undefined) throw new Error(`Classical link ${id} uses a link index.`);
        if (this.channels.has(id) || this.links.has(id) || addresses.has(address)) throw new Error(`Channel ${id} duplicates a classical link.`);
        const name = raw.line ? capturedName(raw.line, "link") : undefined;
        this.links.set(id, { id, index, name });
        addresses.add(address);
        continue;
      }
      const spec = channel(value);
      const { id, kind, carriers } = spec;
      const physical = physicalLine(spec, options);
      const address = `${kind}:${carriers.join(",")}:${physical?.place ?? spec.index ?? 0}`;
      if (this.channels.has(id) || this.links.has(id) || addresses.has(address)) throw new Error(`Channel ${id} duplicates an existing channel or physical line.`);
      addresses.add(address);
      this.channels.set(id, { ...spec, physical });
      for (const carrier of carriers) {
        if (!this.carriers.has(carrier)) this.carriers.set(carrier, `%carrier_${this.carriers.size}`);
      }
    }
    if (!this.channels.size) throw new Error("Add a physical channel before generating Pulse MLIR.");
    const broadcast = [...this.channels.values()].find(spec => spec.kind === "broadcast_drive");
    if (broadcast) {
      if (this.channels.size !== 1 || this.links.size) throw new Error("Direct Pulse MLIR supports broadcast drive as the graph's only physical line.");
      this.broadcast = { channel: broadcast, frequency: broadcastFrequency(broadcast, options, this.clock) };
    }
    for (const value of list(document.parameters ?? [], "Parameters", 128)) {
      const port = parameter(value);
      if (this.parameters.has(port.name)) throw new Error(`Parameter ${port.name} needs a unique name.`);
      this.parameters.set(port.name, port);
    }
  }

  private emit(text: string) { this.lines.push("  ".repeat(this.depth) + text); }
  private fresh() { return `%lab_v${++this.sequence}`; }
  private value(text: string) {
    const name = this.fresh();
    this.emit(`${name} = ${text}`);
    return name;
  }
  private constant(value: number) { return this.value(`arith.constant ${value.toExponential(17)} : f64`); }

  private usesUnit(value: unknown, unit: Unit, depth = 0): boolean {
    if (depth > 8 || !unit) return false;
    if (typeof value === "string") return this.parameters.get(value)?.unit === unit;
    if (!value || typeof value !== "object" || Array.isArray(value)) return false;
    const row = value as Fields;
    return [row.left, row.right, row.value].some(item => this.usesUnit(item, unit, depth + 1));
  }

  private number(value: unknown, unit: Unit, label: string, depth = 0, validateOnly = false): number | string {
    if (typeof value === "number") return numeric(value, label);
    if (typeof value === "string") {
      const parameter = this.parameters.get(value);
      if (!parameter || parameter.unit !== unit) throw new Error(`${label} needs a declared parameter with ${unit || "no"} units.`);
      const name = `%parameter_${value}`;
      if (validateOnly) return name;
      this.used.add(value);
      return parameter.type === "integer" ? this.value(`arith.sitofp ${name} : i64 to f64`) : name;
    }
    if (depth >= 8) throw new Error("Scalar arithmetic can nest up to eight operations.");
    const row = object(value, label);
    if (row.op === "neg") {
      const operand = this.number(row.value, unit, label, depth + 1, validateOnly);
      return typeof operand === "number" ? -operand : validateOnly ? operand : this.value(`arith.negf ${operand} : f64`);
    }
    if (typeof row.op !== "string" || !Object.prototype.hasOwnProperty.call(arithmetic, row.op)) {
      throw new Error(`${label} arithmetic uses +, -, *, /, and neg.`);
    }
    const op = row.op as keyof typeof arithmetic;
    const rightCarriesUnit = op === "*" && this.usesUnit(row.right, unit);
    const left = this.number(row.left, rightCarriesUnit ? "" : unit, label, depth + 1, validateOnly);
    const right = this.number(row.right, (op === "*" && !rightCarriesUnit) || op === "/" ? "" : unit, label, depth + 1, validateOnly);
    if (op === "/" && right === 0) throw new Error(`${label} cannot divide by zero.`);
    if (typeof left === "number" && typeof right === "number") {
      return numeric(op === "+" ? left + right : op === "-" ? left - right : op === "*" ? left * right : left / right, label);
    }
    return validateOnly ? "%parameter_expression" : this.value(`arith.${arithmetic[op]} ${this.operand(left)}, ${this.operand(right)} : f64`);
  }

  private operand(number: number | string) { return typeof number === "number" ? this.constant(number) : number; }

  private areaPlan(row: Fields) {
    const name = identifier(row.channel, "drive channel", true);
    const channel = this.channels.get(name);
    if (!channel || channel.kind !== "drive" || channel.name) throw new Error("A Gaussian rotation needs a default drive channel.");
    const model = object(this.options.area_drives ?? {}, "Calibrated drives")[channel.carriers[0]];
    const duration = (row.mode ?? "duration") === "duration"
      ? this.number(row.duration_ns ?? 16, "ns", "Gaussian duration", 0, true) : undefined;
    return gaussianAreaPlan({ peak_ceiling: 0.2, ...row, duration_ns: duration }, model, this.clock);
  }

  private needsSpecialPlacement(operations: Fields[]): boolean {
    // The generic entry loader strips max_duration_cycles before scheduling.
    return operations.some(row => {
      if (row.kind === "schedule_region" && typeof row.max_duration_cycles === "number") return true;
      if (row.kind === "gaussian_area" &&
          typeof this.number(row.area_rad ?? Math.PI / 2, "rad", "Gaussian rotation", 0, true) === "string") {
        const plan = this.areaPlan(row);
        if (plan.kind === "measured") throw new Error("A measured Rabi response requires a rotation known while compiling.");
        if (plan.cap !== undefined) return true;
      }
      return this.needsSpecialPlacement(operationList(row.body))
        || this.needsSpecialPlacement(operationList(row.else_body))
        || this.needsSpecialPlacement(this.includes.get(row)?.body ?? []);
    });
  }

  private driveGaussianArea(row: Fields, lanes: Map<string, Lane>) {
    const plan = this.areaPlan(row);
    const angle = this.number(row.area_rad ?? Math.PI / 2, "rad", "Gaussian rotation");
    let ticks: string, amplitude: string, sigma: string;
    if (plan.kind === "measured") {
      if (typeof angle !== "number") throw new Error("A measured Rabi response requires a rotation known while compiling.");
      const solved = solveMeasuredGaussianArea(plan, angle, this.clock);
      ticks = this.value(`arith.constant ${solved.cycles} : i64`);
      sigma = this.constant(solved.cycles / 4);
      amplitude = this.constant(solved.amplitude);
    } else if (typeof angle === "string" && plan.responseLimit !== undefined) {
      const negative = this.value(`arith.negf ${angle} : f64`);
      const magnitude = this.value(`arith.maximumf ${angle}, ${negative} : f64`);
      const scaled = this.value(`arith.mulf ${magnitude}, ${this.constant(1 / plan.responseLimit)} : f64`);
      const needed = this.value(`arith.maximumf ${scaled}, ${this.constant(plan.minimum)} : f64`);
      const within = this.value(`arith.cmpf ole, ${needed}, ${this.constant(maxSolvedCycles)} : f64`);
      const bounded = this.value(`arith.select ${within}, ${needed}, ${this.constant(0)} : f64`);
      const floor = this.value(`arith.fptosi ${bounded} : f64 to i64`);
      const floorFloat = this.value(`arith.sitofp ${floor} : i64 to f64`);
      const extra = this.value(`arith.cmpf ogt, ${bounded}, ${floorFloat} : f64`);
      const oneOrZero = this.value(`arith.extui ${extra} : i1 to i64`);
      ticks = this.value(`arith.addi ${floor}, ${oneOrZero} : i64`);
      const cycles = this.value(`arith.sitofp ${ticks} : i64 to f64`);
      sigma = this.value(`arith.mulf ${cycles}, ${this.constant(0.25)} : f64`);
      const response = this.value(`arith.mulf ${cycles}, ${this.constant(plan.perCycle)} : f64`);
      amplitude = this.value(`arith.divf ${angle}, ${response} : f64`);
    } else {
      const required = typeof angle === "number" && plan.responseLimit !== undefined
        ? Math.abs(angle) / plan.responseLimit : plan.minimum;
      if ((row.mode ?? "duration") !== "duration" && required > maxSolvedCycles) {
        throw new Error("The rotation needs more than 4,194,304 controller cycles.");
      }
      const cycles = Math.max(plan.minimum, Math.ceil(required));
      ticks = this.value(`arith.constant ${cycles} : i64`);
      sigma = this.constant(cycles / 4);
      const response = plan.perCycle * cycles;
      if (typeof angle === "number") {
        const value = angle / response;
        amplitude = this.constant(plan.cap === undefined ? value : Math.max(-plan.cap, Math.min(plan.cap, value)));
      } else amplitude = this.value(`arith.mulf ${angle}, ${this.constant(1 / response)} : f64`);
    }
    this.driveWaveform(row, this.value(`pulse.gaussian ${ticks}, ${amplitude}, ${sigma} : i64, f64, f64 -> ${waveformType}`), lanes);
  }

  private time(value: unknown, label: string, wholeCycles: boolean): string {
    return this.cycleValue(this.number(value, "ns", label), label, wholeCycles);
  }

  private cycleValue(number: number | string, label: string, wholeCycles: boolean): string {
    if (typeof number === "number") {
      const cycles = number * this.clock;
      if (cycles <= 0 || (wholeCycles && (!Number.isSafeInteger(Math.round(cycles)) || Math.round(cycles) < 1))) {
        throw new Error(`${label} must fit in the controller clock with positive duration.`);
      }
      return wholeCycles ? this.value(`arith.constant ${Math.round(cycles)} : i64`) : this.constant(cycles);
    }
    const scaled = this.value(`arith.mulf ${number}, ${this.constant(this.clock)} : f64`);
    if (!wholeCycles) return scaled;
    const rounded = this.value(`arith.addf ${scaled}, ${this.constant(0.5)} : f64`);
    return this.value(`arith.fptosi ${rounded} : f64 to i64`);
  }

  private integerOperand(value: unknown, depth = 0, unit: Unit = "cycles"): string {
    const label = unit === "cycles" ? "Acquisition offset" : "Classical integer";
    if (typeof value === "number") return this.value(`arith.constant ${integer(value, label, unit === "cycles" && depth === 0 ? 0 : Number.MIN_SAFE_INTEGER, Number.MAX_SAFE_INTEGER)} : i64`);
    if (typeof value === "string") {
      const parameter = this.parameters.get(value);
      if (parameter?.type !== "integer" || parameter.unit !== unit) throw new Error(`${label} needs a declared integer parameter with ${unit || "no"} units.`);
      this.used.add(value);
      return `%parameter_${value}`;
    }
    if (depth >= 8) throw new Error(`${label} arithmetic can nest up to eight operations.`);
    const row = object(value, label);
    const operations = { "+": "addi", "-": "subi", "*": "muli" } as const;
    if (row.op === "neg") return this.value(`arith.subi ${this.value("arith.constant 0 : i64")}, ${this.integerOperand(row.value, depth + 1, unit)} : i64`);
    if (row.op !== "+" && row.op !== "-" && row.op !== "*") throw new Error(`${label} needs whole-number +, -, *, or neg arithmetic.`);
    return this.value(`arith.${operations[row.op]} ${this.integerOperand(row.left, depth + 1, unit)}, ${this.integerOperand(row.right, depth + 1, unit)} : i64`);
  }

  private waveform(shape: unknown, row: Fields, allowZeroFlatWidth = false): string {
    if (shape === "samples") {
      const rate = row.sample_rate_ghz;
      const explicitRate = rate !== undefined && rate !== null && rate !== "";
      const defaults = [0, 0.06, 0.06, 0];
      const samples = list(row.samples === undefined ? defaults : row.samples, "Waveform samples", explicitRate ? 250 : 252);
      if (!samples.length) throw new Error("A samples waveform needs at least one sample.");
      let attributes = "";
      if (explicitRate) {
        const sampleRate = numeric(rate, "Sample rate");
        if (sampleRate <= 0 || sampleRate > 1000) throw new Error("The sample rate must be positive and at most 1,000 GHz.");
        const { numerator, denominator } = sampleRateRatio(sampleRate, this.clockPeriod);
        if ((BigInt(samples.length) * denominator) % numerator) throw new Error("The samples must span a whole number of controller cycles.");
        attributes = ` {rate = array<i64: ${numerator}, ${denominator}>}`;
      }
      const literals = samples.map(sample => numeric(sample, "Waveform sample").toExponential(17)).join(", ");
      return this.value(`pulse.custom_samples [${literals}]${attributes} : ${waveformType}`);
    }
    if (typeof shape !== "string" || !shapes.has(shape)) throw new Error("Choose a supported waveform shape.");
    const duration = this.number(row.duration_ns ?? 32, "ns", "Duration");
    const values = [this.cycleValue(duration, "Duration", true), this.operand(this.number(row.amplitude ?? 0.16, "", "Amplitude"))];
    const types = ["i64", "f64"];
    if (shape === "square") values.push(this.constant(0));
    else if (shape !== "cosine") values.push(this.time(row.sigma_ns ?? 8, "Sigma", false));
    if (shape !== "cosine") types.push("f64");
    if (shape === "drag") {
      const beta = this.number(row.beta_ns ?? 0.5, "ns", "Beta");
      values.push(typeof beta === "number" ? this.constant(beta * this.clock) : this.value(`arith.mulf ${beta}, ${this.constant(this.clock)} : f64`));
      types.push("f64");
    }
    if (shape === "gaussian_square") {
      const width = this.number(row.width_ns ?? 16, "ns", "Flat width");
      if (typeof duration !== "number" || typeof width !== "number" || width >= duration || width < 0 || (width === 0 && !allowZeroFlatWidth)) {
        throw new Error("A Gaussian square needs a fixed flat width shorter than its fixed duration.");
      }
      const edge = (Math.round(duration * this.clock) - Math.round(width * this.clock)) / 2;
      if (!Number.isSafeInteger(edge) || edge < 1) throw new Error("A Gaussian square needs equal whole-cycle edges around its flat top.");
      values.push(this.value(`arith.constant ${edge} : i64`));
      types.push("i64");
    }
    return this.value(`pulse.${shape} ${values.join(", ")} : ${types.join(", ")} -> ${waveformType}`);
  }

  private lane(name: unknown, lanes: Map<string, Lane>) {
    const id = identifier(name, "channel ID", true);
    const lane = lanes.get(id);
    const channel = this.channels.get(id);
    if (!lane || !channel) throw new Error(`Channel ${id} is not declared.`);
    return { id, lane, channel, kind: channel.kind, type: lineTypes[channel.kind] };
  }

  private reference(value: unknown, scope: Map<string, Result>, type: Result["type"]): string {
    const name = identifier(value, `${type} reference`, true);
    const result = scope.get(name);
    if (result?.type !== type) throw new Error(`${name} must reference an earlier ${type} in this region.`);
    return result.name;
  }

  private bind(value: unknown, name: string, type: ResultType, scope: Map<string, Result>) {
    const id = identifier(value, `${type} name`, true);
    if (scope.has(id)) throw new Error(`Output ${id} is already defined in this region.`);
    scope.set(id, { name, type });
  }

  private combine(row: Fields, scope: Map<string, Result>) {
    const left = this.reference(row.left, scope, "waveform");
    const action = row.action ?? "add";
    if (action === "scale") {
      const real = this.operand(this.number(row.gain ?? 1, "", "Real gain"));
      const imaginary = this.number(row.gain_q ?? 0, "", "Imaginary gain");
      if (imaginary === 0) return this.value(`pulse.scale ${left}, ${real} : ${waveformType}, f64 -> ${waveformType}`);
      const gain = this.value(`complex.create ${real}, ${this.operand(imaginary)} : complex<f64>`);
      return this.value(`pulse.scale ${left}, ${gain} : ${waveformType}, complex<f64> -> ${waveformType}`);
    }
    if (action === "negate" || action === "derivative") return this.value(`pulse.${action === "negate" ? "neg" : action} ${left} : ${waveformType}`);
    if (action !== "add" && action !== "subtract" && action !== "multiply") throw new Error("Choose a supported waveform operation.");
    const op = { add: "add", subtract: "sub", multiply: "mul" }[action];
    return this.value(`pulse.${op} ${left}, ${this.reference(row.right, scope, "waveform")} : ${waveformType}`);
  }

  private acquire(row: Fields, scope: Map<string, Result>) {
    const probe = this.reference(row.probe, scope, "probe");
    let weights = this.reference(row.weights, scope, "waveform");
    if (row.weights_q) {
      const quadrature = this.reference(row.weights_q, scope, "waveform");
      const imaginary = this.value(`complex.create ${this.constant(0)}, ${this.constant(1)} : complex<f64>`);
      const shifted = this.value(`pulse.scale ${quadrature}, ${imaginary} : ${waveformType}, complex<f64> -> ${waveformType}`);
      weights = this.value(`pulse.add ${weights}, ${shifted} : ${waveformType}`);
    }
    const offset = this.integerOperand(row.offset_cycles ?? 0);
    const levels = list(row.levels ?? [[0, 0, 0], [1, 0, 0]], "Discriminator coefficients", 32);
    if (levels.length < 2 || levels.some(level => !Array.isArray(level) || level.length !== 3)) {
      throw new Error("Supply at least two discriminator rows of [I, Q, bias].");
    }
    const coefficients = levels.flat().map(value => this.operand(this.number(value, "", "Discriminator coefficient")));
    const output = this.value(`pulse.acquire ${probe}, ${offset}, ${weights}, levels(${coefficients.join(", ")}) : i64 -> !pulse.measurement`);
    this.bind(row.result ?? "measurement", output, "measurement", scope);
  }

  private sync(input: unknown, lanes: Map<string, Lane>) {
    const selected = list(input, "Synchronize channels", 128).map(name => this.lane(name, lanes));
    if (selected.length < 2 || new Set(selected.map(item => item.id)).size !== selected.length) {
      throw new Error("Synchronize at least two distinct channels.");
    }
    const output = this.fresh();
    const types = selected.map(item => item.type).join(", ");
    this.emit(`${output}:${selected.length} = pulse.sync ${selected.map(item => item.lane.line).join(", ")} : ${types} -> ${types}`);
    selected.forEach(({ id, lane }, index) => lanes.set(id, { ...lane, line: `${output}#${index}` }));
  }

  private baseTransition(channel: Channel): Transition {
    if (channel.physical?.transition) return channel.physical.transition;
    const captured = this.capturedTones(channel)?.default_transition;
    return captured == null ? defaultTransition : transition(captured);
  }

  private alternateTransition(row: Fields, channel: Channel): Transition | undefined {
    const calibrated = row.kind === "calibrated_gate";
    if (row.transition == null && !calibrated) return;
    if (!calibrated && (channel.kind !== "drive" || channel.name)) {
      throw new Error("Select a target transition on an unnamed drive channel.");
    }
    const levels = row.transition == null ? defaultTransition : transition(row.transition);
    return sameTransition(levels, this.baseTransition(channel)) ? undefined : levels;
  }

  private capturedTones(channel: Channel): Fields | undefined {
    const tones = this.options.line_tones;
    if (!Array.isArray(tones)) return;
    const row = tones.find(value => {
      const item = object(value, "Captured tone line");
      return item.qudit === channel.carriers[0] && item.is_readout === (channel.kind === "readout");
    });
    return row === undefined ? undefined : object(row, "Captured tone line");
  }

  private toneFrequency(channel: Channel, levels: Transition): number {
    const carrier = channel.carriers[0];
    const tones = this.capturedTones(channel)?.tones;
    const numericTones = object(this.options.derived_numeric ?? {}, "Derived target frequencies").line_tones;
    const candidates = [...(Array.isArray(tones) ? tones : []), ...(Array.isArray(numericTones) ? numericTones.filter(value => {
      const item = object(value, "Derived tone");
      return item.qudit === carrier && item.is_readout === (channel.kind === "readout");
    }) : [])];
    const row = candidates.map(value => object(value, "Captured tone"))
      .find(item => sameTransition(item.transition, levels) && item.frequency_hz != null);
    if (row === undefined) throw new Error(`Carrier ${carrier} needs a captured tone for ${transitionLabel(levels)}.`);
    return numeric(row.frequency_hz, `Frequency for transition ${transitionLabel(levels)}`);
  }

  private withTone(lane: Lane, key: string | undefined, tone: string): Lane {
    return key === undefined ? { ...lane, tone } : { ...lane, alternateTones: { ...lane.alternateTones, [key]: tone } };
  }

  private driveWaveform(row: Fields, waveform: string, lanes: Map<string, Lane>) {
    const { id, lane, channel, kind, type } = this.lane(row.channel, lanes);
    if (kind !== "drive" && kind !== "broadcast_drive" && kind !== "coupling") throw new Error("Choose a drive or coupling channel for the waveform.");
    const key = this.alternateTransition(row, channel)?.join(",");
    if (!lane.tone) {
      const line = this.value(`pulse.drive_baseband ${lane.line}, ${waveform} : ${type}, ${waveformType} -> ${type}`);
      lanes.set(id, { line });
      return;
    }
    const line = this.fresh(), tone = this.fresh();
    const inputTone = key === undefined ? lane.tone : lane.alternateTones?.[key];
    this.emit(`${line}, ${tone} = pulse.drive ${lane.line}, ${waveform}, ${inputTone} : ${type}, ${waveformType}, ${toneType} -> ${type}, ${toneType}`);
    lanes.set(id, this.withTone({ ...lane, line }, key, tone));
  }

  private calibration(channel: Channel, gate: string, levels: Transition): Fields {
    const carrier = channel.carriers[0];
    const rows = this.options.gate_calibrations;
    if (!Array.isArray(rows)) throw new Error(`Attach a target profile with ${gate} calibration for carrier ${carrier}.`);
    const candidates = rows.filter(value => {
      const row = object(value, "Captured gate calibration");
      return row.qudit === carrier && row.gate === gate.toLowerCase() && sameTransition(row.transition, levels);
    });
    if (candidates.length !== 1) throw new Error(`Choose one captured ${gate} calibration for carrier ${carrier}, transition ${transitionLabel(levels)}.`);
    return object(object(candidates[0], "Gate calibration").pulse, `${gate} calibration pulse`);
  }

  private calibratedDrive(row: Fields, lanes: Map<string, Lane>) {
    const { id, lane, channel, kind } = this.lane(row.channel, lanes);
    if (kind !== "drive" || !lane.tone) throw new Error("Choose a drive channel for the calibrated gate.");
    const gate = row.gate ?? "X90";
    if (typeof gate !== "string" || !calibratedGates.has(gate)) throw new Error("Choose a supported calibrated single-carrier gate.");
    const levels = row.transition == null ? defaultTransition : transition(row.transition);
    const key = this.alternateTransition(row, channel)?.join(",");
    const pulse = this.calibration(channel, gate, levels);
    const phase = numeric(pulse.phase_rad, "Calibrated phase");
    if (pulse.shape === "virtual_z") {
      const inputTone = key === undefined ? lane.tone : lane.alternateTones?.[key];
      const tone = this.value(`pulse.shift_phase ${inputTone}, ${this.constant(phase)} : ${toneType}, f64 -> ${toneType}`);
      lanes.set(id, this.withTone(lane, key, tone));
      return;
    }
    if (pulse.shape !== "drag") throw new Error(`Captured ${gate} must specify a DRAG or virtual-Z pulse.`);
    const duration = numeric(pulse.duration_ns, "Calibrated duration");
    let wave = this.waveform("drag", { duration_ns: duration, amplitude: numeric(pulse.amplitude, "Calibrated amplitude"),
      sigma_ns: numeric(pulse.sigma_ns, "Calibrated sigma"), beta_ns: numeric(pulse.beta_ns, "Calibrated beta") });
    if (phase || pulse.phase_rotation != null) {
      const rotation = pulse.phase_rotation == null ? [Math.cos(phase), Math.sin(phase)] : list(pulse.phase_rotation, "Phase rotation", 2);
      if (rotation.length !== 2) throw new Error("The captured phase rotation needs real and imaginary coefficients.");
      const real = this.constant(numeric(rotation[0], "Real phase rotation"));
      const imag = this.constant(numeric(rotation[1], "Imaginary phase rotation"));
      const length = this.time(duration, "Calibrated duration", true);
      const factor = this.value(`pulse.square ${length}, ${real}, ${imag} : i64, f64, f64 -> ${waveformType}`);
      wave = this.value(`pulse.mul ${wave}, ${factor} : ${waveformType}`);
    }
    this.driveWaveform(row, wave, lanes);
  }

  private calibratedReadout(channel: Channel): string {
    const pulse = this.calibration(channel, "readout", this.baseTransition(channel));
    if (pulse.shape !== "readout") throw new Error(`Channel ${channel.id} needs a captured readout envelope.`);
    const duration = numeric(pulse.duration_ns, "Calibrated readout duration");
    const amplitude = numeric(pulse.amplitude ?? 1, "Calibrated readout amplitude");
    const sigma = numeric(pulse.sigma_ns ?? 0, "Calibrated readout sigma");
    if (sigma === 0) return this.waveform("square", { duration_ns: duration, amplitude });
    return this.waveform("gaussian_square", { duration_ns: duration, amplitude, sigma_ns: sigma,
      width_ns: Math.max(duration - 4 * sigma, 0) }, true);
  }

  private resolveLink(port: unknown) {
    const name = identifier(port, "classical link ID", true);
    const link = this.links.get(name);
    if (!link) throw new Error(`Declare classical link ${name} before submitting a function.`);
    const captures = this.options.classical_links;
    if (captures === undefined || Array.isArray(captures) && !captures.length) return link.index;
    if (!Array.isArray(captures)) throw new Error("Captured classical links must be a list.");
    const matches = captures.map(item => object(item, "Captured classical link"))
      .filter(item => link.name ? item.name === link.name : item.id === link.index);
    if (matches.length !== 1) throw new Error(`Select one captured target link for ${name}.`);
    const capture = matches[0];
    if (capture.per_controller) throw new Error("Use the host runtime for per-controller classical link instances.");
    const index = integer(capture.id, "Captured link index", 0, 1_000_000);
    this.linkModels.set(index, capture);
    return index;
  }

  private classicalSubmit(row: Fields, scope: Map<string, Result>) {
    if (this.branchDepth) throw new Error("Bounded browser submits need distinct sites outside conditional and retained repeat bodies.");
    const device = this.resolveLink(row.channel);
    const name = identifier(row.function ?? "decode_bit", "classical function name");
    const reply = row.reply ?? "bit";
    if (reply !== "bit" && reply !== "float" && reply !== "integer") throw new Error("Choose a single bit, float, or integer reply.");
    const handler = row.simulator_handler ?? "none";
    if (handler !== "none" && handler !== "identity" && handler !== "not_bit") throw new Error("Choose a supported simulator handler.");
    if (handler === "not_bit" && reply !== "bit") throw new Error("not_bit needs one measurement bit and one bit reply.");
    const args = list(row.arguments ?? [], "Classical wire arguments", 1);
    if (args.length !== 1) throw new Error("A bounded browser handler takes one matching wire argument.");
    const arg = object(args[0], "Classical wire argument");
    rejectUnknown(arg, ["type", "value", "measurements"], "Classical wire argument");
    const expected = reply === "bit" ? "bits" : reply;
    if (arg.type !== expected) throw new Error("A bounded browser handler needs matching argument and reply types.");
    let operand: string;
    if (reply === "bit") {
      const values = list(arg.measurements ?? [], "Measurement arguments", 1);
      if (values.length !== 1 || arg.value !== undefined) throw new Error("A bit argument needs one earlier measurement.");
      operand = this.reference(values[0], scope, "measurement");
    } else {
      if (arg.measurements !== undefined) throw new Error("A numeric wire argument uses value.");
      operand = reply === "integer" ? this.integerOperand(arg.value, 0, "") : this.operand(this.number(arg.value, "", "Classical argument"));
    }
    const min = numeric(row.min_latency_ns ?? 0, "Minimum classical latency");
    const nominal = numeric(row.nominal_latency_ns ?? 120, "Nominal classical latency");
    const max = numeric(row.max_latency_ns ?? 120, "Maximum classical latency");
    if (min < 0 || nominal < min || max < nominal) throw new Error("Classical latencies must satisfy minimum ≤ nominal ≤ maximum.");
    const keys = this.linkModels.get(device)?.dispatch_keys;
    const dispatcher = keys === undefined ? {} : object(keys, "Captured dispatcher");
    const captured = Object.prototype.hasOwnProperty.call(dispatcher, name) ? dispatcher[name] : undefined;
    const key = captured === undefined ? dispatchKey(name) : integer(object(captured, "Captured dispatch key").key, "Dispatch key", 0, 0xFFFF_FFFF);
    const declaration: ClassicalFunction = { name, device, key, reply, handler, min, nominal, max };
    const prior = this.functions.get(name);
    if (prior && JSON.stringify(prior) !== JSON.stringify(declaration)) throw new Error(`Classical function ${name} has conflicting signatures, link bindings or timing.`);
    this.functions.set(name, declaration);
    const link = this.linkValues.get(device) ?? this.value(`classical.get_link {device = ${device} : i64} : !classical.link`);
    const updated = this.fresh(), future = this.fresh();
    const inputType = reply === "bit" ? "!pulse.measurement" : replyTypes[reply];
    this.emit(`${updated}, ${future} = classical.submit ${link}, @${name}(${operand}) : (${inputType}) -> (!classical.link, !classical.future)`);
    this.linkValues.set(device, updated);
    const id = identifier(row.result ?? "pending", "pending result name", true);
    if (scope.has(id)) throw new Error(`Output ${id} is already defined in this region.`);
    scope.set(id, { name: future, type: "pending", declaration, waited: false });
  }

  private classicalWait(row: Fields, scope: Map<string, Result>) {
    if (this.branchDepth) throw new Error("Await browser classical replies outside conditional and retained repeat bodies.");
    if (row.timeout_ns != null || row.in_time_result) {
      throw new Error("Browser classical waits need a distinct bounded submit with no timeout or in-time output.");
    }
    const id = identifier(row.call, "pending call", true);
    const pending = scope.get(id);
    if (pending?.type !== "pending" || pending.waited) throw new Error(`Await one earlier pending result that has not been consumed: ${id}.`);
    const { name, reply } = pending.declaration;
    const result = this.value(`classical.wait ${pending.name}, @${name} : ${replyTypes[reply]}`);
    this.bind(row.result ?? "answer", result, reply === "bit" ? "decision" : reply === "float" ? "number_float" : "number_integer", scope);
    pending.waited = true;
  }

  private numericReply(ref: unknown, scope: Map<string, Result>) {
    const name = identifier(ref, "classical numeric reply", true);
    const value = scope.get(name);
    if (value?.type !== "number_float" && value?.type !== "number_integer") throw new Error(`${name} must reference an earlier numeric classical reply.`);
    return value;
  }

  private classicalCompare(row: Fields, scope: Map<string, Result>) {
    const left = this.numericReply(row.left, scope);
    const test = row.operator ?? ">=";
    const ops = { "==": ["eq", "oeq"], "!=": ["ne", "one"], "<": ["slt", "olt"],
      "<=": ["sle", "ole"], ">": ["sgt", "ogt"], ">=": ["sge", "oge"] } as const;
    if (typeof test !== "string" || !Object.prototype.hasOwnProperty.call(ops, test)) throw new Error("Choose a numeric comparison operator.");
    const [whole, fractional] = ops[test as keyof typeof ops];
    const result = left.type === "number_integer"
      ? this.value(`arith.cmpi ${whole}, ${left.name}, ${this.integerOperand(row.right ?? 0, 0, "")} : i64`)
      : this.value(`arith.cmpf ${fractional}, ${left.name}, ${this.operand(this.number(row.right ?? 0, "", "Threshold"))} : f64`);
    this.bind(row.result ?? "decision", result, "decision", scope);
  }

  private variableWait(row: Fields, scope: Map<string, Result>, lanes: Map<string, Lane>) {
    const value = this.numericReply(row.duration, scope);
    const unit = row.unit ?? "ns";
    if (unit !== "ns" && unit !== "cycles" || unit === "cycles" && value.type !== "number_integer") {
      throw new Error("A bounded wait uses numeric nanoseconds or integer cycles.");
    }
    const minimum = integer(row.min_cycles ?? 0, "Minimum wait cycles", 0, Number.MAX_SAFE_INTEGER);
    const maximum = integer(row.max_cycles === undefined ? 128 : row.max_cycles, "Maximum bounded wait cycles", minimum, Number.MAX_SAFE_INTEGER);
    const { id, lane, type } = this.lane(row.channel, lanes);
    const amount = unit === "cycles" || value.type === "number_float" ? value.name : this.value(`arith.sitofp ${value.name} : i64 to f64`);
    const length = unit === "cycles" ? amount : this.cycleValue(amount, "Classical delay", true);
    const time = this.value(`pulse.duration_from_int ${length} : (i64) -> !pulse.duration`);
    const line = this.value(`pulse.wait ${lane.line}, ${time} {classical.variable, pulse.break_site = ${this.waitSites++} : i64, pulse.min_cycles = ${minimum} : i64, pulse.max_cycles = ${maximum} : i64, pulse.variable_wait} : (${type}, !pulse.duration) -> ${type}`);
    lanes.set(id, { ...lane, line });
  }

  private classicalDeclarations() {
    return [...this.functions.values()].map(({ name, device, key, reply, min, nominal, max }) => {
      const override = key === dispatchKey(name) ? "" : ", dispatch_key_override";
      const wire = JSON.stringify(wireTypes[reply]);
      return `  classical.callable @${name} {device = ${device} : i64, dispatch_key = ${key} : i64${override}, args = [${wire}], results = [${wire}], latency_min_ns = ${min.toExponential(17)} : f64, latency_nominal_ns = ${nominal.toExponential(17)} : f64, latency_max_ns = ${max.toExponential(17)} : f64, mode = "bounded", submit = "eager"}`;
    });
  }

  private classicalLinkAttribute() {
    const rows = [...this.linkModels].map(([device, link]) => {
      const costs = ["fixed_ns", "bytes_per_ns", "feedback_ns", "start_uncertainty_ns"].filter(key => link[key] !== undefined)
        .map(key => {
          const number = numeric(link[key], key);
          if (number < 0) throw new Error(`${key} must be nonnegative.`);
          return `${key} = ${number.toExponential(17)} : f64`;
        });
      for (const key of ["slots", "slot_bytes"]) {
        if (link[key] !== undefined) costs.push(`${key} = ${integer(link[key], key, 1, Number.MAX_SAFE_INTEGER)} : i64`);
      }
      if (link.name) costs.push(`name = ${JSON.stringify(capturedName(link.name, "link"))}`);
      return `"${device}" = {${costs.join(", ")}}`;
    });
    return `classical.links = {${rows.join(", ")}}`;
  }

  private initialize(channel: Channel): Lane {
    const carrierArgs = channel.carriers.map(carrier => this.carriers.get(carrier)).join(", ");
    const carrierTypes = channel.carriers.map(() => quditType).join(", ");
    const type = lineTypes[channel.kind];
    if (channel.kind === "move") return { line: this.value(`pulse.get_move_line {line = ${channel.index} : i64} : ${type}`) };
    if (channel.kind === "coupling") return { line: this.value(`pulse.get_coupling_line ${carrierArgs} : (${carrierTypes}) -> ${type}`) };
    const role = channel.kind === "broadcast_drive" ? "drive" : channel.kind;
    const frequencies = this.options[`${role}_frequencies_hz`];
    const attributes: string[] = [];
    const carrier = channel.carriers[0];
    let frequency: number | undefined;
    const namedTransition = channel.physical?.transition;
    if (channel.kind === "broadcast_drive") {
      frequency = this.broadcast?.frequency;
    } else if (channel.kind === "drive" && namedTransition && !sameTransition(this.capturedTones(channel)?.default_transition ?? defaultTransition, namedTransition)) {
      frequency = this.toneFrequency(channel, namedTransition);
    } else if (Array.isArray(frequencies) && carrier < frequencies.length) {
      frequency = numeric(frequencies[carrier], `Frequency for ${channel.id}`);
    } else if (this.physical) {
      const drive = this.options.drive_frequencies_hz;
      frequency = Array.isArray(drive) ? numeric(drive[carrier] ?? 0, `Frequency for ${channel.id}`) : 0;
    }
    if (frequency !== undefined) attributes.push(`frequency_hz = ${frequency.toExponential(17)} : f64`);
    if (channel.physical?.place) attributes.push(`line = ${channel.physical.place} : i64`);
    if (namedTransition) attributes.push(`transition = array<i64: ${namedTransition.join(", ")}>`);
    const attrs = attributes.length ? ` {${attributes.join(", ")}}` : "";
    const line = this.fresh(), tone = this.fresh();
    this.emit(`${line}, ${tone} = pulse.get_${role}_line ${carrierArgs}${attrs} : (${carrierTypes}) -> (${type}, ${toneType})`);
    const alternateTones: Record<string, string> = {};
    for (const [key, levels] of this.selectedTransitions.get(channel.id) ?? []) {
      const hz = this.constant(this.toneFrequency(channel, levels));
      const phase = this.constant(0);
      const attrs = this.options.own_carrier === true ? ` {pulse.transition = array<i64: ${levels.join(", ")}>}` : "";
      alternateTones[key] = this.value(`pulse.tone ${hz}, ${phase}${attrs} : f64, f64 -> ${toneType}`);
    }
    return { line, tone, alternateTones };
  }

  private boundChannel(value: unknown, context: BlockContext): string {
    const name = identifier(value, "block channel port", true);
    const binding = context.channels.get(name);
    if (!binding) throw new Error(`No binding for block channel port ${name}.`);
    return binding;
  }

  private boundScalar(value: unknown, context: BlockContext, depth = 0): unknown {
    if (typeof value === "string") {
      if (!context.parameters.has(value)) throw new Error(`No binding for block parameter port ${value}.`);
      return context.parameters.get(value);
    }
    if (!value || typeof value !== "object" || Array.isArray(value)) return value;
    if (depth >= 8) throw new Error("Block scalar arithmetic can nest up to eight operations.");
    const row = object(value, "Block scalar binding");
    if (row.op === "neg") return { ...row, value: this.boundScalar(row.value, context, depth + 1) };
    return { ...row, left: this.boundScalar(row.left, context, depth + 1), right: this.boundScalar(row.right, context, depth + 1) };
  }

  private integerBinding(value: unknown): boolean {
    if (typeof value === "number") return Number.isSafeInteger(value);
    if (typeof value === "string") return this.parameters.get(value)?.type === "integer";
    const row = object(value, "Integer block binding");
    if (row.op === "neg") return this.integerBinding(row.value);
    return row.op !== "/" && this.integerBinding(row.left) && this.integerBinding(row.right);
  }

  private expandBlock(row: Fields, definition: Fields, caller: BlockContext | undefined,
                      depth: number, active: Set<Fields>): BlockExpansion {
    if (active.has(definition)) throw new Error(`Reusable block ${String(row.block)} recursively includes itself.`);
    const bindings = object(row.bindings ?? {}, "Block bindings");
    rejectUnknown(bindings, ["channels", "parameters"], "Block bindings");
    const channelInputs = object(bindings.channels ?? {}, "Channel port bindings");
    const channelPorts = list(definition.channels ?? [], "Block channel ports", 128).map(value => {
      const formal = object(value, "Channel port");
      return formal.kind === "link" ? { id: identifier(formal.id, "classical link port", true), kind: "link" as const, carriers: [] } : channel(value, true);
    });
    rejectUnknown(channelInputs, channelPorts.map(port => port.id), "Channel port bindings");
    const channels = new Map<string, string>();
    const carriers = new Map<number, number>();
    for (const port of channelPorts) {
      const reference = channelInputs[port.id];
      const name = caller ? this.boundChannel(reference, caller) : identifier(reference, `binding for channel port ${port.id}`, true);
      if (channels.has(port.id)) throw new Error(`Block channel port ${port.id} is declared twice.`);
      if (port.kind === "link") {
        if (!this.links.has(name)) throw new Error(`Channel port ${port.id} needs a classical link.`);
        channels.set(port.id, name);
        continue;
      }
      const actual = this.channels.get(name);
      if (!actual || actual.kind !== port.kind || actual.carriers.length !== port.carriers.length) {
        throw new Error(`Channel port ${port.id} needs a ${port.kind} channel with ${port.carriers.length} carrier(s).`);
      }
      channels.set(port.id, name);
      for (const [index, original] of port.carriers.entries()) {
        const placed = actual.carriers[index];
        if (carriers.has(original) && carriers.get(original) !== placed) {
          throw new Error(`Channel ports disagree on the placement of block carrier ${original}.`);
        }
        carriers.set(original, placed);
      }
    }

    const parameterInputs = object(bindings.parameters ?? {}, "Parameter port bindings");
    const parameterPorts = list(definition.parameters ?? [], "Block parameter ports", 128).map(parameter);
    rejectUnknown(parameterInputs, parameterPorts.map(port => port.name), "Parameter port bindings");
    const parameters = new Map<string, unknown>();
    for (const port of parameterPorts) {
      if (parameters.has(port.name)) throw new Error(`Block parameter port ${port.name} is declared twice.`);
      const input = Object.prototype.hasOwnProperty.call(parameterInputs, port.name) ? parameterInputs[port.name] : port.default;
      const bound = caller ? this.boundScalar(input, caller) : input;
      this.number(bound, port.unit, `Block parameter ${port.name}`, 0, true);
      if (port.type === "integer" && !this.integerBinding(bound)) throw new Error(`Block parameter ${port.name} needs an integer binding.`);
      parameters.set(port.name, bound);
    }

    const ports = object(definition.exports ?? {}, "Block exports");
    const outputs = object(row.outputs ?? {}, "Export port bindings");
    const names = Object.keys(ports);
    if (names.length > 32) throw new Error("A reusable block can expose up to 32 output ports.");
    rejectUnknown(outputs, names, "Export port bindings");
    const exports = names.map<BlockExport>(port => {
      identifier(port, "block export port", true);
      const declared = object(ports[port], `Export ${port}`);
      rejectUnknown(declared, ["type", "value"], `Export ${port}`);
      const type = declared.type;
      if (type !== "waveform" && type !== "measurement" && type !== "probe" && type !== "decision") {
        throw new Error(`Export ${port} needs a waveform, measurement, probe, or decision type.`);
      }
      const name = identifier(declared.value, "block output reference", true);
      const destination = Object.prototype.hasOwnProperty.call(outputs, port) ? identifier(outputs[port], "bound export name", true) : undefined;
      return { name, type, destination };
    });

    active.add(definition);
    try {
      const body = this.expandRegion(definition.operations, blockLibrary(definition.blocks), depth + 1,
        active, { channels, parameters, carriers }, String(row.id));
      if (!body.length) throw new Error("An included block needs at least one operation.");
      return { body, exports };
    } finally {
      active.delete(definition);
    }
  }

  private expandRegion(input: unknown, library: Map<string, Fields>, depth: number, active: Set<Fields>,
                       context?: BlockContext, prefix?: string): Fields[] {
    if (depth > 16) throw new Error("Visual operation regions and reusable blocks can nest up to 16 levels.");
    return operationList(input).map((raw, index) => {
      if (++this.expandedOperations > 1000) throw new Error("The expanded visual graph exceeds 1,000 operations.");
      const name = identifier(raw.id ?? (prefix ? `op-${depth}-${index + 1}` : undefined), "operation ID", true);
      const id = prefix ? `${prefix}:${name}` : name;
      const row: Fields = { ...raw, id };
      if (row.kind === "include") {
        try {
          const block = identifier(row.block, "block name", true);
          const definition = library.get(block);
          if (!definition) throw new Error(`Attach a visual block named ${block} before including it.`);
          this.includes.set(row, this.expandBlock(row, definition, context, depth, active));
        } catch (reason) {
          throw new Error(`${id} (include): ${reason instanceof Error ? reason.message : "Invalid reusable block."}`);
        }
        return row;
      }
      if (context) {
        if (row.channel !== undefined) row.channel = this.boundChannel(row.channel, context);
        if (row.channels !== undefined) row.channels = list(row.channels, "Channels", 128).map(value => this.boundChannel(value, context));
        for (const field of scalarFields) if (row[field] !== undefined) row[field] = this.boundScalar(row[field], context);
        if (Array.isArray(row.levels)) row.levels = row.levels.map(level => Array.isArray(level) ? level.map(value => this.boundScalar(value, context)) : level);
        if (Array.isArray(row.moves)) row.moves = row.moves.map(value => {
          const move = object(value, "Site assignment");
          const carrier = integer(move.carrier, "Moving carrier", 0, 1_000_000);
          return { ...move, carrier: context.carriers.get(carrier) ?? carrier };
        });
        if (row.kind === "classical_compare" && row.right !== undefined) row.right = this.boundScalar(row.right, context);
        if (row.kind === "classical_submit" && Array.isArray(row.arguments)) row.arguments = row.arguments.map(value => {
          const argument = object(value, "Classical wire argument");
          return argument.type === "bits" ? argument : { ...argument, value: this.boundScalar(argument.value, context) };
        });
      }
      for (const region of ["body", "else_body"]) if (row[region] !== undefined) {
        row[region] = this.expandRegion(row[region], library, depth + 1, active, context, prefix ? `${id}:${region}` : undefined);
      }
      return row;
    });
  }

  private include(row: Fields, lanes: Map<string, Lane>, scope: Map<string, Result>, depth: number) {
    const block = this.includes.get(row);
    if (!block) throw new Error("Resolve the reusable block before lowering it.");
    const local = new Map<string, Result>();
    this.region(block.body, lanes, local, depth + 1);
    for (const { name, type, destination } of block.exports) {
      const value = this.reference(name, local, type);
      if (destination) this.bind(destination, value, type, scope);
    }
  }

  private usesClassical(rows: Fields[]): boolean {
    return rows.some(row => row.kind === "classical_submit" || this.usesClassical(operationList(row.body)) ||
      this.usesClassical(operationList(row.else_body)) || this.usesClassical(this.includes.get(row)?.body ?? []));
  }

  private collectTransitions(rows: Fields[]) {
    for (const row of rows) {
      if ((row.kind === "calibrated_gate" || toneOperations.has(String(row.kind))) && typeof row.channel === "string") {
        const channel = this.channels.get(row.channel);
        const levels = channel && this.alternateTransition(row, channel);
        if (channel && levels) {
          const selected = this.selectedTransitions.get(channel.id) ?? new Map<string, Transition>();
          selected.set(levels.join(","), levels);
          this.selectedTransitions.set(channel.id, selected);
        }
      }
      for (const region of [row.body, row.else_body, this.includes.get(row)?.body]) {
        if (region) this.collectTransitions(operationList(region));
      }
    }
  }

  private collectMoves(rows: Fields[]) {
    for (const row of rows) {
      if (row.kind === "move") {
        const entries = list(row.moves ?? [{ carrier: 0, from: 0, to: 1 }], "Site assignments", 128).map(entry => {
          const move = object(entry, "Site assignment");
          rejectUnknown(move, ["carrier", "from", "to"], "Site assignment");
          const carrier = integer(move.carrier, "Moving carrier", 0, 1_000_000);
          const from = integer(move.from, "Source site", 0, 1_000_000);
          const to = integer(move.to, "Destination site", 0, 1_000_000);
          if (from === to) throw new Error("A move must change the carrier's site.");
          return { carrier, from, to };
        });
        if (!entries.length || (["carrier", "from", "to"] as const).some(field =>
          new Set(entries.map(entry => entry[field])).size !== entries.length)) {
          throw new Error("Supply one or more moves with distinct carriers, source sites, and destination sites.");
        }
        this.moves.set(row, entries);
        for (const { carrier } of entries) {
          if (!this.carriers.has(carrier)) this.carriers.set(carrier, `%carrier_${this.carriers.size}`);
        }
      }
      for (const region of [row.body, row.else_body, this.includes.get(row)?.body]) {
        if (region) this.collectMoves(operationList(region));
      }
    }
  }

  private move(row: Fields, lanes: Map<string, Lane>) {
    const { id, lane, type, kind } = this.lane(row.channel, lanes);
    if (kind !== "move") throw new Error("Choose a motion channel.");
    const moves = this.moves.get(row)!;
    const ticks = this.time(row.duration_ns ?? 1_000, "Move duration", true);
    const duration = this.value(`pulse.duration_from_int ${ticks} : (i64) -> !pulse.duration`);
    const from = moves.map(move => move.from).join(", ");
    const to = moves.map(move => move.to).join(", ");
    const carriers = moves.map(move => this.carriers.get(move.carrier));
    const types = [type, "!pulse.duration", ...moves.map(() => quditType)];
    const line = this.value(`pulse.move ${[lane.line, duration, ...carriers].join(", ")} {from_sites = array<i64: ${from}>, to_sites = array<i64: ${to}>} : (${types.join(", ")}) -> ${type}`);
    lanes.set(id, { ...lane, line });
  }

  private touched(rows: Fields[], depth = 0): string[] {
    if (depth > 16) throw new Error("Visual operation regions can nest up to 16 levels.");
    const names = new Set<string>();
    for (const row of rows) {
      if (typeof row.channel === "string" && !this.links.has(row.channel)) names.add(row.channel);
      if (Array.isArray(row.channels)) for (const name of row.channels) if (typeof name === "string") names.add(name);
      for (const region of [row.body, row.else_body, this.includes.get(row)?.body]) {
        if (region) for (const name of this.touched(operationList(region), depth + 1)) names.add(name);
      }
    }
    return [...names];
  }

  private condition(value: unknown, scope: Map<string, Result>, depth = 0): string {
    if (depth > 8) throw new Error("Conditions can nest up to eight operations.");
    const row = object(value, "Condition");
    const keys = Object.keys(row);
    if (keys.length !== 1) throw new Error("A condition must select one Boolean operation.");
    if (keys[0] === "measurement") {
      const name = identifier(row.measurement, "condition reference", true);
      const value = scope.get(name);
      if (value?.type === "decision") return value.name;
      return this.value(`pulse.is_set ${this.reference(row.measurement, scope, "measurement")} : !pulse.measurement -> i1`);
    }
    if (keys[0] === "not") {
      const input = this.condition(row.not, scope, depth + 1);
      return this.value(`arith.xori ${input}, ${this.value("arith.constant true : i1")} : i1`);
    }
    const operator = keys[0] === "all" ? "andi" : keys[0] === "any" ? "ori" : undefined;
    if (!operator) throw new Error("Choose measurement, not, all, or any for the condition.");
    const [first, ...rest] = list(row[keys[0]], "Condition inputs", 32);
    let flag = this.condition(first, scope, depth + 1);
    for (const input of rest) flag = this.value(`arith.${operator} ${flag}, ${this.condition(input, scope, depth + 1)} : i1`);
    return flag;
  }

  private lanePorts(names: string[], lanes: Map<string, Lane>) {
    return names.flatMap(name => {
      const { lane, type } = this.lane(name, lanes);
      return [[lane.line, type], ...(lane.tone ? [[lane.tone, toneType]] : []),
        ...Object.values(lane.alternateTones ?? {}).map(tone => [tone, toneType])];
    });
  }

  private assignPorts(names: string[], lanes: Map<string, Lane>, values: string[]) {
    let index = 0;
    for (const name of names) {
      const { lane } = this.lane(name, lanes);
      const line = values[index++];
      const tone = lane.tone ? values[index++] : undefined;
      const alternateTones = Object.fromEntries(Object.keys(lane.alternateTones ?? {}).map(key => [key, values[index++]]));
      lanes.set(name, { line, tone, alternateTones });
    }
  }

  private yieldPorts(names: string[], lanes: Map<string, Lane>, extra?: [string, string], terminator = "scf.yield") {
    const ports = this.lanePorts(names, lanes);
    if (extra) ports.push(extra);
    if (ports.length) this.emit(`${terminator} ${ports.map(([value]) => value).join(", ")} : ${ports.map(([, type]) => type).join(", ")}`);
    else if (terminator === "pulse.yield") this.emit(terminator);
  }

  private scheduleRegion(row: Fields, lanes: Map<string, Lane>, depth: number) {
    const body = operationList(row.body);
    if (!body.length) throw new Error("Add an operation to the schedule policy region.");
    if (this.usesClassical(body)) throw new Error("Place bounded browser classical submits outside schedule policy regions.");
    const policy = row.policy ?? "alap";
    if (policy !== "asap" && policy !== "alap") throw new Error("Choose ASAP or ALAP for the local placement policy.");
    const raw = row.max_duration_cycles;
    const maximum = raw == null || raw === "" || Array.isArray(raw) && !raw.length
      ? undefined : integer(raw, "Maximum duration cycles", 1, Number.MAX_SAFE_INTEGER);
    const budget = maximum === undefined ? "" : ` {max_duration_cycles = ${maximum} : i64}`;
    const names = this.touched(body);
    const ports = this.lanePorts(names, lanes);
    const inputs = ports.map(([value]) => value).join(", ");
    const types = ports.map(([, type]) => type).join(", ");
    const result = ports.length ? this.fresh() : "";
    const assignment = ports.length ? `${result}:${ports.length} = ` : "";
    this.emit(`${assignment}pulse.schedule_block ${policy} (${inputs}) <{callee = ${JSON.stringify(row.id)}}>${budget} : (${types}) -> (${types}) {`);
    ++this.depth;
    const local = new Map(lanes);
    if (ports.length) {
      const args = ports.map(() => this.fresh());
      this.emit(`^bb0(${ports.map(([, type], index) => `${args[index]}: ${type}`).join(", ")}):`);
      ++this.depth;
      this.assignPorts(names, local, args);
    }
    this.region(body, local, new Map(), depth + 1);
    this.yieldPorts(names, local, undefined, "pulse.yield");
    this.depth -= ports.length ? 2 : 1;
    this.emit("}");
    if (ports.length) this.assignPorts(names, lanes, ports.map((_, index) => `${result}#${index}`));
  }

  private branch(row: Fields, lanes: Map<string, Lane>, scope: Map<string, Result>, depth: number) {
    const body = operationList(row.body), otherwise = operationList(row.else_body);
    if (!body.length) throw new Error("Add an operation to the measurement branch.");
    if (row.negate !== undefined && typeof row.negate !== "boolean") throw new Error("Invert condition must be true or false.");
    const value = { measurement: row.condition };
    const expression = row.kind === "conditional_logic" ? row.expression : row.negate ? { not: value } : value;
    const flag = this.condition(expression, scope);
    const names = this.touched([...body, ...otherwise]);
    const ports = this.lanePorts(names, lanes);
    const result = ports.length ? this.fresh() : "";
    this.emit(ports.length ? `${result}:${ports.length} = scf.if ${flag} -> (${ports.map(([, type]) => type).join(", ")}) {` : `scf.if ${flag} {`);
    for (const [index, region] of [body, otherwise].entries()) {
      if (index) this.emit("} else {");
      const local = new Map(lanes);
      ++this.depth;
      ++this.branchDepth;
      this.region(region, local, new Map(scope), depth + 1);
      --this.branchDepth;
      this.yieldPorts(names, local);
      --this.depth;
    }
    this.emit("}");
    if (ports.length) this.assignPorts(names, lanes, ports.map((_, index) => `${result}#${index}`));
  }

  private repeat(row: Fields, lanes: Map<string, Lane>, scope: Map<string, Result>, depth: number) {
    if (Boolean(row.carry) !== Boolean(row.result)) throw new Error("Name both the body measurement and the exported last-round measurement.");
    const carry = row.carry ? identifier(row.carry, "body measurement", true) : undefined;
    if (carry && scope.has(carry)) throw new Error("The carried measurement must be defined in the repeat body.");
    const body = operationList(row.body);
    if (!body.length) throw new Error("Add an operation to the repeat.");
    const periods = body.filter(item => item.kind === "round_period");
    if (periods.length > 1) throw new Error("A repeat takes one fixed round period.");
    const period = periods[0] ? this.number(periods[0].duration_ns ?? 64, "ns", "Round period") : undefined;
    const ticks = typeof period === "number" ? Math.round(period * this.clock) : 0;
    if (period !== undefined && (ticks < 1 || !Number.isSafeInteger(ticks))) throw new Error("A repeat needs a fixed positive round period in controller cycles.");
    const count = integer(row.count ?? 2, "Repeat count", 1, 100_000);
    const index = this.fresh();
    const start = this.value("arith.constant 0 : index"), end = this.value(`arith.constant ${count} : index`), step = this.value("arith.constant 1 : index");
    const names = this.touched(body);
    const ports = this.lanePorts(names, lanes);
    if (carry) ports.push([this.value("ub.poison : !pulse.measurement"), "!pulse.measurement"]);
    const local = new Map(lanes);
    const localScope = new Map(scope);
    const result = ports.length ? this.fresh() : "";
    let loop = `scf.for ${index} = ${start} to ${end} step ${step}`;
    if (ports.length) {
      const args = ports.map(() => this.fresh());
      loop = `${result}:${ports.length} = ${loop} iter_args(${ports.map(([value], i) => `${args[i]} = ${value}`).join(", ")}) -> (${ports.map(([, type]) => type).join(", ")})`;
      this.assignPorts(names, local, args);
    }
    this.emit(`${loop} {`);
    ++this.depth;
    ++this.branchDepth;
    this.region(body.filter(item => item.kind !== "round_period"), local, localScope, depth + 1);
    --this.branchDepth;
    this.yieldPorts(names, local, carry ? [this.reference(carry, localScope, "measurement"), "!pulse.measurement"] : undefined);
    --this.depth;
    this.emit(`}${period === undefined ? "" : ` {pulse.period_cycles = ${ticks} : i64}`}`);
    if (periods[0]) {
      const id = this.claimOperation(periods[0].id);
      const line = this.lines.length + 2;
      this.sourceMap[id] = { start_line: line, end_line: line };
    }
    if (ports.length) this.assignPorts(names, lanes, ports.map((_, index) => `${result}#${index}`));
    if (carry) this.bind(row.result, `${result}#${ports.length - 1}`, "measurement", scope);
  }

  private expectation(row: Fields, lanes: Map<string, Lane>, depth: number) {
    if (depth) throw new Error("Place simulation expectations at the top level.");
    const metric = identifier(row.metric ?? "observation", "expectation metric");
    const operator = row.operator ?? "number";
    if (!/^[A-Za-z]/.test(metric) || ["population", "simulated_duration_ns"].includes(metric) ||
        (operator !== "number" && operator !== "parity") || this.observations.some(item => item.metric === metric)) {
      throw new Error("Choose a unique expectation metric and Number or Parity.");
    }
    const carrier = integer(row.carrier ?? 0, "Observation carrier", 0, 1_000_000);
    const selected = [...this.channels.values()].filter(channel => channel.kind !== "coupling" && channel.carriers[0] === carrier)
      .map(channel => this.lane(channel.id, lanes));
    if (!selected.length) throw new Error("Add a drive or readout line for the expectation carrier.");
    const types = selected.map(item => item.type).join(", ");
    const output = selected.map(() => this.fresh());
    const number = this.observations.length;
    this.observations.push({ carrier, operator, metric });
    this.emit(`${output.join(", ")} = simulation.expectation ${selected.map(item => item.lane.line).join(", ")} {number = ${number} : i64, operator_name = ${JSON.stringify(`${metric}__${number}`)}} : ${types} -> ${types}`);
    selected.forEach(({ id, lane }, index) => lanes.set(id, { ...lane, line: output[index] }));
  }

  private claimOperation(value: unknown) {
    // expandRegion validates raw IDs before qualifying them with their call paths.
    const id = String(value);
    if (this.ids.has(id) || this.ids.size >= 1000) throw new Error(`Operation ID ${id} is duplicated or the graph exceeds 1,000 operations.`);
    this.ids.add(id);
    return id;
  }

  private region(rows: Fields[], lanes: Map<string, Lane>, scope: Map<string, Result>, depth = 0) {
    if (depth > 16) throw new Error("Visual operation regions can nest up to 16 levels.");
    for (const row of rows) {
      const id = this.claimOperation(row.id);
      const start_line = this.lines.length + 3;
      this.emit(`// Pulse Lab: ${id}`);
      try {
        this.operation(row, lanes, scope, depth);
      } catch (reason) {
        throw new Error(`${id} (${String(row.kind)}): ${reason instanceof Error ? reason.message : "Invalid operation."}`);
      }
      this.sourceMap[id] = { start_line, end_line: this.lines.length + 2 };
    }
  }

  private operation(row: Fields, lanes: Map<string, Lane>, scope: Map<string, Result>, depth: number) {
    const kind = row.kind;
    if (row.transition != null && kind !== "calibrated_gate" && !toneOperations.has(String(kind))) {
      throw new Error("This operation uses the channel’s current tone.");
    }
    if (typeof kind === "string" && shapes.has(kind)) this.driveWaveform(row, this.waveform(kind, row), lanes);
    else if (kind === "waveform") this.bind(row.result ?? "envelope", this.waveform(row.shape ?? "gaussian", row), "waveform", scope);
    else if (kind === "waveform_math") this.bind(row.result ?? "combined", this.combine(row, scope), "waveform", scope);
    else if (kind === "drive_waveform") this.driveWaveform(row, this.reference(row.waveform, scope, "waveform"), lanes);
    else if (kind === "calibrated_gate") this.calibratedDrive(row, lanes);
    else if (kind === "gaussian_area") this.driveGaussianArea(row, lanes);
    else if (kind === "sync") this.sync(row.channels, lanes);
    else if (kind === "conditional" || kind === "conditional_logic") this.branch(row, lanes, scope, depth);
    else if (kind === "repeat") this.repeat(row, lanes, scope, depth);
    else if (kind === "schedule_region") this.scheduleRegion(row, lanes, depth);
    else if (kind === "expectation") this.expectation(row, lanes, depth);
    else if (kind === "acquire") this.acquire(row, scope);
    else if (kind === "include") this.include(row, lanes, scope, depth);
    else if (kind === "classical_submit") this.classicalSubmit(row, scope);
    else if (kind === "classical_wait") this.classicalWait(row, scope);
    else if (kind === "classical_compare") this.classicalCompare(row, scope);
    else if (kind === "variable_wait") this.variableWait(row, scope, lanes);
    else if (kind === "move") this.move(row, lanes);
    else if (kind === "sequence" || kind === "parallel") {
      const body = operationList(row.body);
      if (!body.length) throw new Error("Add an operation to the region.");
      const used = kind === "parallel" ? this.touched(body) : [];
      const synchronized = Array.isArray(row.channels) && row.channels.length ? row.channels : used;
      if (kind === "parallel") {
        if (used.some(name => !synchronized.includes(name))) throw new Error("Select every channel used by the parallel region.");
        this.sync(synchronized, lanes);
      }
      this.region(body, lanes, scope, depth + 1);
      if (kind === "parallel") this.sync(synchronized, lanes);
    } else if (kind === "wait") {
      const { id, lane, type } = this.lane(row.channel, lanes);
      const nanoseconds = this.number(row.duration_ns ?? 16, "ns", "Duration");
      const length = this.cycleValue(nanoseconds, "Duration", true);
      const duration = this.value(`pulse.duration_from_int ${length} : (i64) -> !pulse.duration`);
      const flags = typeof nanoseconds === "number" ? "" : " {pulse.variable_wait, pulse.min_cycles = 1 : i64}";
      const line = this.value(`pulse.wait ${lane.line}, ${duration}${flags} : (${type}, !pulse.duration) -> ${type}`);
      lanes.set(id, { ...lane, line });
    } else if (kind === "frequency" || kind === "set_frequency" || kind === "phase" || kind === "set_phase") {
      const { id, lane, channel } = this.lane(row.channel, lanes);
      if (!lane.tone) throw new Error("Choose a channel with a tone.");
      const key = this.alternateTransition(row, channel)?.join(",");
      const phase = kind === "phase" || kind === "set_phase";
      const value = phase ? row.radians ?? 0 : row.hz ?? (kind === "set_frequency" ? 5e9 : 0);
      const amount = this.operand(this.number(value, phase ? "rad" : "Hz", phase ? "Phase" : "Frequency"));
      const input = key === undefined ? lane.tone : lane.alternateTones?.[key];
      const tone = this.value(`pulse.${toneChanges[kind]} ${input}, ${amount} : ${toneType}, f64 -> ${toneType}`);
      lanes.set(id, this.withTone(lane, key, tone));
    } else if (kind === "measure" || kind === "probe") {
      const { id, lane, channel, kind: lineKind, type } = this.lane(row.channel, lanes);
      if (lineKind !== "readout") throw new Error("Choose a readout channel.");
      if (kind === "probe" && !row.waveform) throw new Error("Select an explicit probe envelope for direct Pulse MLIR.");
      const wave = row.waveform ? this.reference(row.waveform, scope, "waveform") : this.calibratedReadout(channel);
      const line = this.fresh(), tone = this.fresh(), output = this.fresh();
      const op = kind === "probe" ? "probe" : "readout";
      const result = kind === "probe" ? "probe" : "measurement";
      this.emit(`${line}, ${tone}, ${output} = pulse.${op} ${lane.line}, ${wave}, ${lane.tone}${kind === "probe" ? "" : ", iq"} : ${type}, ${waveformType}, ${toneType} -> ${type}, ${toneType}, !pulse.${result}`);
      lanes.set(id, { line, tone });
      this.bind(row.result ?? result, output, result, scope);
    } else {
      throw new Error("This operation needs a runtime that supports its visual lowering.");
    }
  }

  generate(entry: string) {
    const operations = this.expandRegion(this.document.operations, blockLibrary(this.document.blocks), 0, new Set());
    const classical = this.usesClassical(operations);
    const motion = [...this.channels.values()].some(channel => channel.kind === "move");
    this.collectMoves(operations);
    if (!this.carriers.size) throw new Error("Add a physical carrier before generating Pulse MLIR.");
    this.physical = this.broadcast !== undefined || classical || motion || this.needsSpecialPlacement(operations)
      || [...this.channels.values()].some(channel => channel.physical !== undefined);
    if (this.physical) {
      // Bind named lines, links and symbolic area lengths on already assigned carriers.
      entry = "main";
      for (const [carrier, name] of this.carriers) this.emit(`${name} = pulse.qudit_alloc {qudit = ${carrier} : i64} : ${quditType}`);
    }
    this.collectTransitions(operations);
    const lanes = new Map([...this.channels].map(([name, channel]) => [name, this.initialize(channel)]));
    this.region(operations, lanes, new Map());
    this.emit("return");
    const parameters = [...this.parameters.values()].filter(parameter => this.used.has(parameter.name));
    if (this.physical && parameters.some(parameter => parameter.type === "integer")) {
      throw new Error("Browser programs with preallocated carriers can sweep floating-point parameters; use an integer literal for a typed integer input.");
    }
    if (classical && this.observations.length) throw new Error("Browser expectation checkpoints cannot be combined with classical callbacks.");
    const broadcastLine = this.broadcast ? `, lines = [#pulse.line<drive, qudits = [${this.broadcast.channel.carriers.join(", ")}]>]` : "";
    const attrs = [`pulse.param_names = ${JSON.stringify(parameters.map(parameter => parameter.name))}`,
      `pulse.control_system = #pulse.control_system<clock_period_fs = ${this.clockPeriod}${broadcastLine}>`];
    if ([...this.channels.values()].some(channel => channel.kind === "coupling")) attrs.push("pulse.coupling_lines");
    if (motion) attrs.push("pulse.moves");
    if (this.physical) {
      const count = Math.max(...this.carriers.keys()) + 1;
      const capture = this.options.qudit_frequency_hz ?? this.options.drive_frequencies_hz;
      const frequencies = Array.from({ length: count }, (_, carrier) =>
        numeric(Array.isArray(capture) ? capture[carrier] ?? 0 : 0, "Qudit frequency").toExponential(17));
      attrs.push(`pulse.qudit_count = ${count} : i64`, `pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [${frequencies.join(", ")}]>`);
    }
    if (this.linkModels.size) attrs.push(this.classicalLinkAttribute());
    const declarations = this.classicalDeclarations();
    for (const span of Object.values(this.sourceMap)) {
      span.start_line += declarations.length;
      span.end_line += declarations.length;
    }
    const args = this.physical ? [] : [...this.carriers.values()].map(name => `${name}: ${quditType}`);
    for (const parameter of parameters) args.push(`%parameter_${parameter.name}: ${parameter.type === "integer" ? "i64" : "f64"}`);
    return { entry, parameters, physical: this.physical, text: [`module attributes {${attrs.join(", ")}} {`, ...declarations, `  func.func @${entry}(${args.join(", ")}) {`,
      ...this.lines, "  }", "}", ""].join("\n") };
  }
}

export function generateBrowserVisual(program: unknown, options: Fields = {}) {
  const document = migrateKinds(object(program, "Visual program"));
  if (document.version !== 2) throw new Error("Choose visual program schema version 2.");
  const entry = identifier(document.name, "visual program name");
  const profile = document.profile ?? "stable";
  if (profile !== "stable" && profile !== "cudaq-pulse-0.35") throw new Error("Choose a supported visual compiler profile.");
  const compiler = new VisualMlir(document, options);
  const emitted = compiler.generate(entry);
  const carriers = [...compiler.carriers.keys()];
  const qudit_count = Math.max(...carriers) + 1;
  const routine_options: Fields = { clock_ghz: compiler.clock, carriers, qudit_count, modes: carriers };
  if (options.target_profile) routine_options.use_target_profile = true;
  routine_options.level_counts = Array.isArray(options.level_counts) ? options.level_counts : Array(qudit_count).fill(2);
  // Bare browser programs use a zero-frequency reference.
  routine_options.drive_frequencies_hz = Array(qudit_count).fill(0);
  for (const field of ["drive_frequencies_hz", "readout_frequencies_hz", "drive_scale_rad_per_ns"] as const) {
    if (Array.isArray(options[field])) routine_options[field] = options[field];
  }
  if (compiler.observations.length) routine_options.visual_observations = compiler.observations;
  if (emitted.physical) {
    routine_options.place_qudits = false;
    const graphHandlers = Object.fromEntries([...compiler.functions.values()].filter(call => call.handler !== "none")
      .map(call => [call.name, { kind: call.handler }]));
    const handlers = { ...graphHandlers, ...object(options.classical_handlers ?? {}, "Classical handler settings") };
    if (Object.keys(handlers).length) routine_options.classical_handlers = handlers;
  }
  return { version: 2 as const, language: "mlir" as const, program: { ...document, profile }, text: emitted.text,
    suggested_path: `routines/${entry}.mlir`, parameters: emitted.parameters, entry: emitted.entry,
    carriers, routine_options, source_map: compiler.sourceMap };
}
