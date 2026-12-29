// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

type Fields = Record<string, unknown>;
type Ratio = [numerator: number, denominator: number];
type Peer = { controller: number; latency_cycles: number };
type Line = { kind: "drive" | "readout"; qudit: number; owner: number; delay_cycles?: number;
  fine_delay_ns?: number; return_delay_ns?: number };
type SharedLine = {
  owner: number;
  qudits: number[];
  max_concurrent_tones: number;
  clock_ghz: number;
  sample_rate_ghz: number;
  samples_num: number;
  samples_den: number;
  max_frequencies_per_line?: number;
  waveform_memory_samples?: number;
};
type Controller = {
  grid_cycles: number;
  clock_ratio_numerator: number;
  clock_ratio_denominator: number;
  feedback_latency_cycles: number;
  acquisition_stop_dead_cycles?: number;
  peer_latency_cycles?: number;
  peers?: Peer[];
  start_uncertainty_cycles: number;
  persistent_frames?: boolean;
  blocks_on_calls?: boolean;
};

export interface CompositionControls {
  clock_ghz: number;
  readout_latency_cycles: number;
  max_drives?: number;
  max_readouts?: number;
  switch_penalty_cycles?: number;
  sample_rate_ghz?: number;
  controller_sample_rates_ghz?: number[];
  shared_drive_lines?: SharedLine[];
  shared_readout_lines?: SharedLine[];
  control_attributes: {
    controllers: Controller[];
    lines: Line[];
    program_limits?: Array<{ controller: number; duration_ns: number; name: string }>;
    unclocked_alignment_tolerances?: number[];
  };
}

const tolerance = 1e-9;
const mostGrid = 1n << 40n;
const maxDenominator = 10_000n;

function object(value: unknown, label: string): Fields {
  if (value === null || typeof value !== "object" || Array.isArray(value)) throw new Error(`${label} must be an object.`);
  return value as Fields;
}

function nonnegative(value: unknown, label: string): number {
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0) {
    throw new Error(`${label} must be a finite nonnegative number.`);
  }
  return value;
}

function positive(value: unknown, label: string): number {
  const number = nonnegative(value, label);
  if (number === 0) throw new Error(`${label} must be positive.`);
  return number;
}

function integer(value: unknown, label: string, min = 0): number {
  const number = nonnegative(value, label);
  if (!Number.isSafeInteger(number) || number < min) throw new Error(`${label} must be a safe integer of at least ${min}.`);
  return number;
}

function rows(value: unknown, label: string): unknown[] {
  if (!Array.isArray(value)) throw new Error(`${label} must be an array.`);
  return value;
}

function gcd(a: bigint, b: bigint): bigint {
  while (b !== 0n) [a, b] = [b, a % b];
  return a;
}

function commonGrid(a: bigint, b: bigint): bigint {
  const common = a / gcd(a, b) * b;
  if (common > mostGrid) throw new Error("The controller timesteps meet beyond the scheduler's supported grid.");
  return common;
}

function doubleFraction(value: number): [bigint, bigint] {
  const view = new DataView(new ArrayBuffer(8));
  view.setFloat64(0, value);
  const bits = view.getBigUint64(0);
  const exponent = Number(bits >> 52n);
  const mantissa = bits & ((1n << 52n) - 1n);
  const significand = mantissa + (exponent === 0 ? 0n : 1n << 52n);
  const power = exponent === 0 ? -1074 : exponent - 1075;
  return power < 0 ? [significand, 1n << BigInt(-power)] : [significand << BigInt(power), 1n];
}

function clockRatio(frequency: number, program: number): Ratio | undefined {
  const value = frequency / program;
  if (!Number.isFinite(value) || value <= 0) return undefined;
  const [exactNumerator, exactDenominator] = doubleFraction(value);
  let [n, d] = [exactNumerator, exactDenominator];
  let [p0, p1, q0, q1] = [0n, 1n, 1n, 0n];
  // Bound the continued fraction as the SDK does, including its last semiconvergent.
  while (d !== 0n) {
    const quotient = n / d;
    if (q0 + quotient * q1 > maxDenominator) break;
    [p0, p1, q0, q1] = [p1, p0 + quotient * p1, q1, q0 + quotient * q1];
    [n, d] = [d, n % d];
  }
  if (d !== 0n) {
    const steps = (maxDenominator - q0) / q1;
    const p = p0 + steps * p1;
    const q = q0 + steps * q1;
    const distance = (numerator: bigint, denominator: bigint) => {
      const error = numerator * exactDenominator - denominator * exactNumerator;
      return error < 0n ? -error : error;
    };
    if (distance(p, q) * q1 < distance(p1, q1) * q) [p1, q1] = [p, q];
  }
  const numerator = Number(p1);
  const denominator = Number(q1);
  if (!Number.isSafeInteger(numerator) || numerator < 1 || denominator < 1 ||
      Math.abs(numerator / denominator * program - frequency) > tolerance * frequency) return undefined;
  return [numerator, denominator];
}

function requireRatio(frequency: number, program: number, label: string): Ratio {
  const ratio = clockRatio(frequency, program);
  if (!ratio) throw new Error(`${label} at ${frequency} GHz has no whole-cycle ratio to the ${program} GHz program clock.`);
  return ratio;
}

function peerLatencies(value: unknown, owner: number, count: number): Pick<Controller, "peer_latency_cycles" | "peers"> {
  if (value === undefined || value === null) return {};
  if (typeof value === "number") return { peer_latency_cycles: integer(value, "Peer latency") };
  const peers = Object.entries(object(value, "Peer latencies")).map(([key, latency]) => {
    const controller = integer(Number(key), "Peer controller index");
    if (String(controller) !== key || controller >= count || controller === owner) {
      throw new Error(`Controller ${owner} has an invalid peer controller index: ${key}.`);
    }
    return { controller, latency_cycles: integer(latency, "Peer latency") };
  }).sort((left, right) => left.controller - right.controller);
  return peers.length ? { peers } : {};
}

function lineDelay(
  ns: number, clock: number, grid: number, own: number, maxFine: number, fineStep: number,
  alignment: number, uncertainty: number, multipleControllers: boolean, label: string,
) {
  const step = grid / clock;
  const count = ns / step;
  const lower = Math.floor(count);
  // Native delay calibration rounds ties to even when no fine stage is present.
  const nearest = count - lower === 0.5 ? lower + lower % 2 : Math.round(count);
  const whole = maxFine > 0 ? Math.floor(count + tolerance) : nearest;
  const cycles = integer(whole * grid, `${label} delay in program cycles`);
  let remaining = ns - whole * step;
  if (Math.abs(remaining) < tolerance) remaining = 0;
  if (maxFine === 0) {
    const rounding = Math.abs(remaining) * own;
    if (rounding > alignment + tolerance) throw new Error(`${label} delay is off the controller timestep and exceeds its alignment tolerance.`);
    if (multipleControllers && rounding && uncertainty + rounding > alignment + tolerance) {
      throw new Error(`${label} needs rounded cross-controller alignment that the browser scheduler cannot represent.`);
    }
    return { cycles, fine: 0 };
  }
  if (fineStep > 0 && remaining !== 0) {
    const top = Math.floor(maxFine / fineStep + tolerance) * fineStep;
    const added = Math.min(top, Math.floor(remaining / fineStep + 0.5 + tolerance) * fineStep);
    if (Math.abs(remaining - added) > fineStep / 2 + tolerance * Math.max(1, Math.abs(remaining), maxFine)) {
      throw new Error(`${label} delay is more than half a step beyond the controller's fine delay range.`);
    }
    remaining = added;
  } else if (remaining > maxFine + tolerance) {
    throw new Error(`${label} delay exceeds the controller's fine delay range.`);
  }
  return { cycles, fine: remaining };
}

function readoutReturnDelays(value: unknown, qudits: number[], label: string) {
  if (value && typeof value === "object") {
    const values = object(value, label);
    if (Object.keys(values).length !== qudits.length || qudits.some(qudit => !Object.prototype.hasOwnProperty.call(values, qudit))) {
      throw new Error(`${label} must give one delay per carrier.`);
    }
    return qudits.map(qudit => nonnegative(values[qudit], `${label} for q${qudit}`));
  }
  return qudits.map(() => nonnegative(value ?? 0, label));
}

function readoutLatency(controllers: Controller[], lines: Line[]) {
  const all = controllers.map((_controller, index) => index);
  const users = [...new Set(lines.map(line => line.owner))];
  const readers = [...new Set(lines.filter(line => line.kind === "readout").map(line => line.owner))];
  const peers = controllers.map(row => new Map(row.peers?.map(peer => [peer.controller, peer.latency_cycles])));
  let longest = 0n;
  for (const reader of readers.length ? readers : all) {
    const from = controllers[reader];
    const num = BigInt(from.clock_ratio_numerator);
    const den = BigInt(from.clock_ratio_denominator);
    const local = BigInt(from.feedback_latency_cycles) * den;
    const localLatency = (local + num - 1n) / num;
    if (localLatency > longest) longest = localLatency;
    for (const user of users.length ? users : all) {
      if (user === reader) continue;
      const to = controllers[user];
      const toNum = BigInt(to.clock_ratio_numerator);
      const toDen = BigInt(to.clock_ratio_denominator);
      const peer = BigInt(peers[reader].get(user) ?? from.peer_latency_cycles ?? 0);
      const numerator = (local + (peer + BigInt(from.start_uncertainty_cycles)) * den) * toNum +
        BigInt(to.start_uncertainty_cycles) * toDen * num;
      const denominator = num * toNum;
      const latency = (numerator + denominator - 1n) / denominator;
      if (latency > longest) longest = latency;
    }
  }
  return integer(Number(longest), "Readout latency in program cycles");
}

export function compositionControls(controlSystem: unknown, fallbackClockGHz?: number): CompositionControls {
  const system = object(controlSystem, "Derived control system");
  const records = rows(system.controllers, "Derived controllers").map((row, index) => object(row, `Controller ${index}`));
  if (!records.length) throw new Error("The rack needs a controller that plays an analog line.");
  if (system.links != null && Object.keys(object(system.links, "Classical links")).length) {
    throw new Error("The browser rack scheduler cannot represent classical call links from a control system.");
  }
  const declared = records.map((row, index) => row.clock_ghz == null ? undefined : positive(row.clock_ghz, `Controller ${index} clock`));
  const fastest = Math.max(0, ...declared.map(clock => clock ?? 0));
  const divides = fastest > 0 && declared.every(clock => clock === undefined || clockRatio(clock, fastest)?.[0] === 1);
  if (!divides && fallbackClockGHz === undefined) {
    throw new Error("The controller clocks require an explicit program clock in the browser target.");
  }
  const clock = divides ? fastest : positive(fallbackClockGHz, "Program clock");
  const reference = system.reference_clock_ghz == null ? undefined : positive(system.reference_clock_ghz, "Reference clock");
  const sampleRates = records.map((row, owner) => {
    const label = `Controller ${owner} sample rate`;
    const rate = row.sample_rate_ghz == null ? declared[owner] ?? clock : positive(row.sample_rate_ghz, label);
    return { rate, ratio: requireRatio(rate, clock, label) };
  });
  const firstRate = sampleRates[0];
  const mixedRates = sampleRates.some(({ ratio }) =>
    ratio[0] !== firstRate.ratio[0] || ratio[1] !== firstRate.ratio[1]);
  const lines: Line[] = [];
  const sharedLines: Record<Line["kind"], SharedLine[]> = { drive: [], readout: [] };
  const seen = new Set<string>();
  const alignments: number[] = [];
  const programLimits: NonNullable<CompositionControls["control_attributes"]["program_limits"]> = [];
  let grid = 1n;
  const controllers = records.map((row, owner): Controller => {
    const label = `Controller ${owner}`;
    const own = declared[owner] ?? clock;
    if (reference !== undefined && requireRatio(own, reference, `${label} clock`)[1] !== 1) {
      throw new Error(`${label} clock must be a whole multiple of the shared reference clock.`);
    }
    const [num, den] = requireRatio(own, clock, `${label} clock`);
    const { ratio: sampleRatio } = sampleRates[owner];
    // The SDK intersects each controller's instruction grid with its whole-sample grid.
    const stride = BigInt(den) * BigInt(integer(row.cycles_per_timestep ?? 1, `${label} timestep`, 1));
    const controllerGrid = commonGrid(stride / gcd(BigInt(num), stride), BigInt(sampleRatio[1]));
    grid = commonGrid(grid, controllerGrid);
    const skew = integer(row.clock_skew_cycles ?? 0, `${label} clock skew`);
    const uncertainty = integer(skew + (reference === undefined ? 1 : 0), `${label} start uncertainty`);
    const alignment = integer(row.alignment_tolerance_cycles ?? 0, `${label} alignment tolerance`);
    alignments.push(alignment);
    if (records.length > 1 && reference !== undefined && uncertainty > alignment) {
      throw new Error(`${label} needs shared-reference skew validation beyond its alignment tolerance.`);
    }
    const maxFine = nonnegative(row.max_fine_delay_ns ?? 0, `${label} fine delay range`);
    const fineStep = nonnegative(row.fine_delay_step_ns ?? 0, `${label} fine delay step`);
    if (fineStep > maxFine) throw new Error(`${label} fine delay step exceeds its range.`);
    for (const kind of ["drive", "readout"] as const) {
      for (const raw of rows(row[kind + "_lines"] ?? [], `${label} ${kind} lines`)) {
        const line = typeof raw === "number" ? { qudit: raw } : object(raw, `${label} ${kind} line`);
        if (line.broadcast === true || line.frequency_hz != null) {
          throw new Error(`${label} has a broadcast ${kind} line. Broadcast routing is not supported in a composed rack.`);
        }
        const delayNs = nonnegative(line.delay_ns ?? 0, `${label} ${kind} delay`);
        let qudits: number[];
        if (line.qudits !== undefined) {
          const sharedLabel = `${label} shared ${kind} line`;
          if (line.qudit !== undefined) throw new Error(`${sharedLabel} has ambiguous carrier fields.`);
          qudits = rows(line.qudits, `${sharedLabel} carriers`).map(carrier => integer(carrier, `${label} ${kind} qudit`));
          if (qudits.length < 2 || new Set(qudits).size !== qudits.length) {
            throw new Error(`${sharedLabel} needs at least two distinct carriers.`);
          }
          const capacity = integer(line.max_concurrent_tones ?? 1, `${sharedLabel} tone capacity`, 1);
          if (capacity > qudits.length) throw new Error(`${sharedLabel} tone capacity exceeds its member carriers.`);
          if (line.transition != null || line.calibrations != null || line.amplitude_scale_rad_per_ns != null) {
            throw new Error(`${sharedLabel} overrides are not supported in a composed rack.`);
          }
          if (row.waveform_memory != null && row.waveform_memory !== "per_line") {
            throw new Error(`${label} shares waveform memory across physical lines. A composed shared output needs memory per physical line.`);
          }
          sharedLines[kind].push({
            owner, qudits, max_concurrent_tones: capacity, clock_ghz: own, sample_rate_ghz: sampleRates[owner].rate,
            samples_num: sampleRatio[0], samples_den: sampleRatio[1],
            ...(row.max_frequencies_per_line == null ? {} : {
              max_frequencies_per_line: integer(row.max_frequencies_per_line, `${label} tone frequencies per physical line`, 1),
            }),
            ...(row.waveform_memory_samples == null ? {} : {
              waveform_memory_samples: integer(row.waveform_memory_samples, `${label} waveform memory per physical line`, 1),
            }),
          });
        } else {
          if (line.max_concurrent_tones != null && line.max_concurrent_tones !== 1) {
            throw new Error(`${label} dedicated ${kind} line can play one tone.`);
          }
          qudits = [integer(line.qudit, `${label} ${kind} qudit`)];
        }
        const returns = kind === "readout" ? readoutReturnDelays(line.return_delay_ns, qudits, `${label} readout return delay`) : [];
        for (const [index, qudit] of qudits.entries()) {
          const key = `${kind}:${qudit}`;
          if (seen.has(key)) throw new Error(`Qudit ${qudit} has more than one ${kind} line in the rack.`);
          seen.add(key);
          const delay = lineDelay(delayNs, clock, Number(controllerGrid),
            own, maxFine, fineStep, alignment, uncertainty, records.length > 1, `${label} ${kind} line of qudit ${qudit}`);
          const returnDelay = returns[index] ?? 0;
          lines.push({ kind, qudit, owner, ...(delay.cycles ? { delay_cycles: delay.cycles } : {}),
            ...(delay.fine > 0 && (kind === "readout" || qudits.length > 1) ? { fine_delay_ns: delay.fine } : {}),
            ...(kind === "readout" && (returnDelay > 0 || delay.fine > 0) ? { return_delay_ns: returnDelay } : {}) });
        }
      }
    }
    if (row.max_program_duration != null) {
      const name = typeof row.model === "string" && row.model ? `controllers[${owner}] (${row.model})` : `controllers[${owner}]`;
      programLimits.push({ controller: owner, duration_ns: nonnegative(row.max_program_duration, `${label} program duration`), name });
    }
    if (row.supports != null && !rows(row.supports, `${label} capabilities`).includes("forward_outcome")) {
      throw new Error(`${label} restricts outcome forwarding, which the browser rack scheduler cannot represent.`);
    }
    const stopDeadCycles = integer(row.acquisition_stop_dead_cycles ?? 0, `${label} acquisition stop dead cycles`);
    return {
      grid_cycles: Number(controllerGrid),
      clock_ratio_numerator: num, clock_ratio_denominator: den,
      feedback_latency_cycles: integer(row.feedback_latency_cycles ?? 0, `${label} feedback latency`),
      ...(stopDeadCycles ? { acquisition_stop_dead_cycles: stopDeadCycles } : {}),
      ...peerLatencies(row.peer_latency_cycles, owner, records.length),
      start_uncertainty_cycles: uncertainty,
      ...(row.persistent_frames === true ? { persistent_frames: true } : {}),
      ...(row.blocks_on_calls === true ? { blocks_on_calls: true } : {}),
    };
  });

  return {
    clock_ghz: clock,
    readout_latency_cycles: readoutLatency(controllers, lines),
    ...(system.max_concurrent_drives == null ? {} : { max_drives: integer(system.max_concurrent_drives, "Maximum concurrent drives", 1) }),
    ...(system.max_concurrent_readouts == null ? {} : { max_readouts: integer(system.max_concurrent_readouts, "Maximum concurrent readouts", 1) }),
    ...(system.line_switch_penalty_cycles == null ? {} : { switch_penalty_cycles: integer(system.line_switch_penalty_cycles, "Line switch penalty") }),
    ...(mixedRates ? { controller_sample_rates_ghz: sampleRates.map(({ rate }) => rate) }
      : { sample_rate_ghz: firstRate.rate }),
    ...(sharedLines.drive.length ? { shared_drive_lines: sharedLines.drive } : {}),
    ...(sharedLines.readout.length ? { shared_readout_lines: sharedLines.readout } : {}),
    control_attributes: {
      controllers, lines,
      ...(programLimits.length ? { program_limits: programLimits } : {}),
      ...(records.length > 1 && reference === undefined ? { unclocked_alignment_tolerances: alignments } : {}),
    },
  };
}
