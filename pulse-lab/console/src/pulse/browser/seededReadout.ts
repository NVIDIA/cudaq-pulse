// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { IqSample } from "../recordedIq";
import type { EnginePoint, EngineRequest } from "./engine";

type Complex = [number, number];
interface Measurement {
  readout: number;
  iteration: number[];
  qudit: number;
  start_ns: number;
  end_ns: number;
}
interface Calibration {
  frequency_hz: number | null;
  dispersive_shift_hz: number;
  linewidth_hz: number;
  photons_at_unit_amplitude: number;
  efficiency: number;
  phase_rad: number;
  delay_ns: number;
  loss_db: number;
  integration_cycles: number | null;
}
interface Signal {
  frequency_hz: number | null;
  initial_frequency_hz: number | null;
  envelope: Complex[];
  weights: Complex[];
  offset_cycles: number;
  window_cycles: number;
  levels: number;
  acquisition: boolean;
  calibration: Calibration;
}

const maxCells = 32_768;
const maxCycles = 100_000;
const tau = 2 * Math.PI;
const seedStep = 0x9e3779b97f4a7c15n;
const wrapSeed = (value: bigint) => BigInt.asUintN(64, value);
const finite = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value);
const index = (value: unknown): value is number => typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
const positive = (value: unknown): value is number => finite(value) && value > 0;
const frequency = (value: unknown) => value === null || (finite(value) && value >= 0);
const pair = (value: unknown) => Array.isArray(value) && value.length === 2 && value.every(finite);
const cycleCount = (value: unknown) => index(value) && value > 0 && value <= maxCycles;

function measurement(value: unknown): value is Measurement {
  if (!value || typeof value !== "object") return false;
  const row = value as Partial<Measurement>;
  return index(row.readout) && index(row.qudit) && Array.isArray(row.iteration) && row.iteration.every(index) &&
    finite(row.start_ns) && finite(row.end_ns) && row.end_ns >= row.start_ns;
}

function signal(value: unknown): value is Signal {
  if (!value || typeof value !== "object") return false;
  const row = value as Partial<Signal>;
  const model = row.calibration;
  return Boolean(model && frequency(model.frequency_hz) && finite(model.dispersive_shift_hz) &&
    positive(model.linewidth_hz) && positive(model.photons_at_unit_amplitude) &&
    finite(model.efficiency) && model.efficiency >= 0 && model.efficiency <= 1 && finite(model.phase_rad) &&
    finite(model.delay_ns) && model.delay_ns >= 0 && finite(model.loss_db) && model.loss_db >= 0 && model.loss_db <= 1000 &&
    (model.integration_cycles === null || cycleCount(model.integration_cycles)) &&
    frequency(row.frequency_hz) && frequency(row.initial_frequency_hz) &&
    ((model.frequency_hz ?? row.initial_frequency_hz) === null || row.frequency_hz !== null) &&
    cycleCount(row.window_cycles) && index(row.offset_cycles) && positive(row.levels) && index(row.levels) && row.levels <= 81 &&
    Array.isArray(row.envelope) && cycleCount(row.envelope.length) && row.envelope.every(pair) &&
    Array.isArray(row.weights) && row.weights.every(pair) &&
    (row.acquisition === true ? row.weights.length === row.window_cycles && model.integration_cycles === null
      : row.acquisition === false && row.weights.length === 0));
}

function add([ar, ai]: Complex, [br, bi]: Complex): Complex { return [ar + br, ai + bi]; }
function subtract([ar, ai]: Complex, [br, bi]: Complex): Complex { return [ar - br, ai - bi]; }
function scale([r, i]: Complex, factor: number): Complex { return [r * factor, i * factor]; }
function multiply([ar, ai]: Complex, [br, bi]: Complex): Complex { return [ar * br - ai * bi, ar * bi + ai * br]; }
function divide(a: Complex, [br, bi]: Complex): Complex { return scale(multiply(a, [br, -bi]), 1 / (br * br + bi * bi)); }

function freeDecay(damping: number, detuning: number, duration: number): Complex {
  return scale([Math.cos(-detuning * duration), Math.sin(-detuning * duration)], Math.exp(-damping * duration));
}

function uniform(seed: bigint) {
  let mixed = wrapSeed(seed + seedStep);
  mixed = wrapSeed((mixed ^ (mixed >> 30n)) * 0xbf58476d1ce4e5b9n);
  mixed = wrapSeed((mixed ^ (mixed >> 27n)) * 0x94d049bb133111ebn);
  return Number((mixed ^ (mixed >> 31n)) >> 11n) / 2 ** 53;
}

// Fixed-history dispersive response and vacuum noise from the pinned Rust SDK.
function fixedResponses(signal: Signal, dt: number) {
  const calibration = signal.calibration;
  const length = signal.acquisition ? signal.window_cycles : calibration.integration_cycles ?? signal.window_cycles;
  const frequency = calibration.frequency_hz ?? signal.initial_frequency_hz;
  const detuning = frequency === null ? 0 : tau * ((signal.frequency_hz ?? frequency) - frequency) * 1e-9;
  const delay = calibration.delay_ns / dt;
  if (!Number.isSafeInteger(Math.floor(delay))) throw new Error("The calibrated I/Q receiver delay exceeds the supported range.");
  const roundedDelay = delay % 1 === 0.5 ? 2 * Math.round((delay - 0.5) / 2) : Math.round(delay);
  const first = signal.offset_cycles - roundedDelay;
  const end = Math.max(first + length, 0);
  if (end > maxCycles) throw new Error("The calibrated I/Q acquisition exceeds the browser cycle limit.");
  const linewidth = tau * calibration.linewidth_hz * 1e-9;
  const chi = tau * calibration.dispersive_shift_hz * 1e-9;
  const damping = linewidth / 2;
  const drive = Math.sqrt(calibration.photons_at_unit_amplitude) * Math.hypot(damping, chi);
  const phase = calibration.phase_rad + detuning * calibration.delay_ns;
  const gain = Math.sqrt(calibration.efficiency * 10 ** (-calibration.loss_db / 10) * linewidth);
  const receiver = scale([Math.cos(phase), Math.sin(phase)], gain);
  const means: Complex[] = [];
  for (let level = 0; level < signal.levels; ++level) {
    const delta = (2 * level - 1) * chi - detuning;
    const cavityDrive = divide([drive, 0], [damping, delta]);
    const x = -damping * dt;
    const angle = delta * dt;
    const carry = divide([-Math.expm1(x) + 2 * Math.exp(x) * Math.sin(angle / 2) ** 2,
      Math.exp(x) * Math.sin(angle)], [-x, angle]);
    const decay = freeDecay(damping, delta, dt);
    let field: Complex = [0, 0];
    let sum: Complex = [0, 0];
    function integrate(cycle: number, value: Complex) {
      const [wr, wi] = signal.weights[cycle - first] ?? [1, 0];
      sum = add(sum, multiply(multiply(receiver, value), [wr, -wi]));
    }
    const driven = Math.min(end, signal.envelope.length);
    for (let cycle = 0; cycle < driven; ++cycle) {
      const steady = multiply(cavityDrive, signal.envelope[cycle]);
      const unsettled = subtract(field, steady);
      if (cycle >= first) integrate(cycle, add(steady, multiply(unsettled, carry)));
      field = add(steady, multiply(unsettled, decay));
    }
    const ringdown = Math.min(Math.max(first, driven), end);
    field = multiply(field, freeDecay(damping, delta, (ringdown - driven) * dt));
    for (let cycle = ringdown; cycle < end; ++cycle) {
      integrate(cycle, multiply(field, carry));
      field = multiply(field, decay);
    }
    means.push(scale(sum, Math.sqrt(dt / length)));
  }
  const weightPower = signal.acquisition ? signal.weights.reduce((sum, [r, i]) => sum + r * r + i * i, 0) : length;
  const noise = Math.sqrt(weightPower / length);
  if (!finite(noise) || means.some(point => !point.every(finite))) throw new Error("The calibrated I/Q response is outside the finite range.");
  return { means, noise };
}

function sameWindow(a: Measurement, b: Measurement) {
  return a.readout === b.readout && a.qudit === b.qudit && a.start_ns === b.start_ns && a.end_ns === b.end_ns &&
    a.iteration.length === b.iteration.length && a.iteration.every((iteration, axis) => iteration === b.iteration[axis]);
}

export async function prepareIqReplay(request: EngineRequest) {
  const model = request.options.iq_replay as {
    format?: string; source_revision?: unknown; clock_ghz?: unknown; measurements?: unknown; windows?: unknown;
  } | null;
  const seed = request.options.seed;
  const levels = request.options.level_counts;
  const modes = request.options.modes;
  const count = request.shots;
  if (!model || model.format !== "pulse-lab.iq-replay/1" || !positive(model.clock_ghz) ||
      model.clock_ghz !== request.options.clock_ghz || request.options.concrete !== true || request.entry !== "main" ||
      !index(seed) || !index(count) || count < 2 ||
      request.points.length !== 1 || Object.keys(request.points[0]).length > 0 ||
      !Array.isArray(model.measurements) || !model.measurements.length || !model.measurements.every(measurement) ||
      !Array.isArray(model.windows) || model.windows.length !== model.measurements.length || !model.windows.every(signal) ||
      !Array.isArray(modes) || !Array.isArray(levels) || model.measurements.some((window, column) =>
        !modes.includes(window.qudit) || levels[window.qudit] !== (model.windows as Signal[])[column].levels) ||
      count * model.measurements.length > maxCells) {
    throw new Error("I/Q replay needs a captured concrete Rust readout, a seed and a matching ideal simulation register.");
  }
  const hash = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(request.source));
  const revision = Array.from(new Uint8Array(hash), byte => byte.toString(16).padStart(2, "0")).join("");
  if (model.source_revision !== revision) throw new Error("The captured I/Q model belongs to a different Pulse MLIR revision.");

  const measurements: Measurement[] = model.measurements;
  const clock = model.clock_ghz;
  const responses = model.windows.map(window => fixedResponses(window, 1 / clock));
  return (point: EnginePoint) => {
    const records = JSON.parse(point.artifacts?.shot_records ?? "{}") as { measurements?: unknown; records?: unknown };
    if (!Array.isArray(records.measurements) || records.measurements.length !== measurements.length ||
        !records.measurements.every((window, column) => measurement(window) && sameWindow(window, measurements[column])) ||
        !Array.isArray(records.records) || records.records.length !== count) {
      throw new Error("The browser shot records do not match the captured I/Q measurement schedule.");
    }
    const shots = records.records.map((levels: unknown, shot): Array<IqSample | null> => {
      if (!Array.isArray(levels) || levels.length !== measurements.length) {
        throw new Error("The browser returned an incomplete I/Q shot.");
      }
      return levels.map((level: unknown, column) => {
        if (level === -1) return null;
        const { means, noise } = responses[column];
        if (!index(level) || level >= means.length) throw new Error("The browser returned an invalid I/Q measurement level.");
        const draw = BigInt(seed) ^ wrapSeed(BigInt(shot) * seedStep) ^
          wrapSeed(BigInt(column) * 0xd1b54a32d192ed03n) ^ 0x461cc51e6aa2e8a5n;
        const radius = Math.sqrt(-Math.log1p(-uniform(draw)));
        const angle = tau * uniform(wrapSeed(draw + seedStep));
        const [i, q] = add(means[level], scale([radius * Math.cos(angle), radius * Math.sin(angle)], noise));
        return [i, q, level];
      });
    });
    point.artifacts = { ...point.artifacts, iq_samples: JSON.stringify({ format: "pulse-lab.readout-iq/1", measurements, shots }) };
  };
}
