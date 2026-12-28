// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { RustRecorderCapture } from "./rustRecorder";
import { buildPackedMlir } from "./buildPackedMlir";

const legacyFormat = "cudaq-pulse.lab.rust-recorder/1";
const format = "cudaq-pulse.lab.rust-recorder/2";
const decoder = new TextDecoder("utf-8", { fatal: true });
const maxWords = 16_384;
const maxWasmBytes = 1024 * 1024;
const maxRecordingBytes = 512 * 1024;
const maxId = 2n ** 63n;
const maxDimension = 81;

interface Carrier {
  frequency: number;
  readout: number;
  scale: number;
  levels: number;
}

interface Parameter {
  name: string;
  type: "f64" | "i64";
  value: number;
}

interface Recording {
  words: bigint[];
  parameters: Parameter[];
  legacy: boolean;
  clock: number;
  carriers: Carrier[];
  quditCount: number;
  slotCount: number;
  populationIndex: number;
}

function verifyRecorderLimits(wasm: ArrayBuffer) {
  const bytes = new Uint8Array(wasm);
  if (bytes.length < 8 || bytes.length > maxWasmBytes) throw new Error("Choose a precompiled Rust Wasm recorder under 1 MiB.");
  let cursor = 8;
  function integer(end: number) {
    let value = 0;
    for (let shift = 0; shift <= 28 && cursor < end; shift += 7) {
      const byte = bytes[cursor++];
      value += (byte & 127) * 2 ** shift;
      if (byte < 128 && value <= 0xffffffff) return value;
    }
    throw new Error("The Rust recorder has an invalid WebAssembly section.");
  }
  let boundedMemory = false;
  while (cursor < bytes.length) {
    const id = bytes[cursor++];
    const length = integer(bytes.length);
    const end = cursor + length;
    if (end > bytes.length) throw new Error("The Rust recorder has an invalid WebAssembly section.");
    if (id === 4 || id === 5) {
      const count = integer(end);
      if (count > 1 || (id === 5 && count !== 1)) throw new Error("The Rust recorder needs one bounded Wasm memory and at most one table.");
      if (count) {
        if (id === 4 && bytes[cursor++] !== 0x70) throw new Error("The Rust recorder must use a funcref table.");
        const flags = integer(end);
        const initial = integer(end);
        const maximum = flags === 1 ? integer(end) : Infinity;
        if (cursor !== end || flags !== 1 || maximum < initial || maximum > (id === 5 ? 1024 : 4096)) {
          throw new Error("Build the Rust recorder with bounded tables and at most 64 MiB of Wasm memory.");
        }
        boundedMemory ||= id === 5;
      }
    }
    cursor = end;
  }
  if (!boundedMemory) throw new Error("The Rust recorder needs a local Wasm memory with an explicit maximum.");
}

function number(value: unknown, label: string, minimum: number, maximum: number) {
  if (typeof value !== "number" || !Number.isFinite(value) || value < minimum || value > maximum) {
    throw new Error(`The Rust recorder returned an invalid ${label}.`);
  }
  return value;
}

function integer(value: unknown, label: string, minimum: number, maximum: number) {
  const parsed = number(value, label, minimum, maximum);
  if (!Number.isSafeInteger(parsed)) throw new Error(`The Rust recorder returned an invalid ${label}.`);
  return parsed;
}

function readCarrier(value: unknown, index: number, legacy: boolean): Carrier {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error(`Rust recorder carrier ${index} needs a settings object.`);
  const data = value as Record<string, unknown>;
  const frequency = number(data.frequency_hz, `carrier ${index} frequency`, -1e18, 1e18);
  return {
    frequency,
    readout: number(data.readout_frequency_hz ?? frequency, `carrier ${index} readout frequency`, -1e18, 1e18),
    scale: number(data.drive_scale_rad_per_ns, `carrier ${index} drive scale`, -1e18, 1e18),
    levels: legacy ? 2 : integer(data.level_count, `carrier ${index} level count`, 2, maxDimension),
  };
}

function readRecording(response: unknown): Recording {
  if (!response || typeof response !== "object") throw new Error("The Rust recorder returned no recording.");
  const { result, error } = response as { result?: Record<string, unknown>; error?: unknown };
  if (typeof error === "string") throw new Error(error.slice(0, 512));
  if (!result || (result.format !== legacyFormat && result.format !== format) || result.schema_major !== 1 || result.schema_minor !== 1) {
    throw new Error("Choose a version 1 or 2 Rust recorder with packed schema 1.1.");
  }
  const legacy = result.format === legacyFormat;
  const carrierData = legacy ? [result] : result.carriers;
  if (!Array.isArray(carrierData) || !carrierData.length || carrierData.length > 6) {
    throw new Error("Choose between one and six Rust recorder carriers.");
  }
  const carriers = carrierData.map((value, index) => readCarrier(value, index, legacy));
  const dimension = carriers.reduce((product, carrier) => product * carrier.levels, 1);
  if (dimension > maxDimension) throw new Error(`The Rust recorder's combined simulation dimension exceeds ${maxDimension}.`);
  const slotCount = legacy ? 0 : integer(result.slot_count, "runtime slot count", 0, carriers.length);
  const quditCount = integer(result.qudit_count, "physical qudit count", 0, carriers.length);
  if (slotCount ? slotCount !== carriers.length || quditCount !== 0 : quditCount !== carriers.length) {
    throw new Error("Provide one carrier row per physical carrier or runtime slot. Choose one placement mode for the recording.");
  }
  const populationIndex = legacy ? 1 : integer(result.population_index ?? 1, "population index", 0, dimension - 1);
  const { words, parameter_names: names, parameter_types: types, parameter_defaults: defaults } = result;
  if (!Array.isArray(words) || !words.length || words.length > maxWords ||
      !Array.isArray(names) || names.length > 32 || !names.every(name => typeof name === "string" && /^[A-Za-z_]\w{0,79}$/.test(name)) ||
      new Set(names).size !== names.length || !Array.isArray(types) || types.length !== names.length ||
      !Array.isArray(defaults) || defaults.length !== names.length) {
    throw new Error("The Rust recorder needs valid packed words and up to 32 distinct parameters with types and defaults.");
  }
  const parameters = names.map((name, index): Parameter => {
    const type = types[index];
    if (type === "f64") return { name, type, value: number(defaults[index], `default for ${name}`, -1e18, 1e18) };
    if (type === "i64" && slotCount) {
      const bound = Number.MAX_SAFE_INTEGER;
      return { name, type, value: integer(defaults[index], `integer default for ${name}`, -bound, bound) };
    }
    throw new Error(type === "i64" ? "Choose runtime qudit slots for i64 parameters." : `Rust recorder parameter ${name} needs type f64 or i64.`);
  });
  const packed = words.map(word => {
    if (typeof word !== "string" || !/^-?(0|[1-9]\d{0,18})$/.test(word)) throw new Error("Packed words must be decimal i64 strings.");
    const value = BigInt(word);
    if (value < -maxId || value >= maxId) throw new Error("A packed word is outside the signed i64 range.");
    return value;
  });
  return { words: packed, parameters, legacy, clock: number(result.clock_ghz, "program clock", 0.001, 1000),
    carriers, quditCount, slotCount, populationIndex };
}

async function record(wasm: ArrayBuffer, cycles: number) {
  verifyRecorderLimits(wasm);
  const module = await WebAssembly.compile(wasm);
  if (WebAssembly.Module.imports(module).length) throw new Error("The Rust recorder must have no Wasm imports.");
  const { exports } = await WebAssembly.instantiate(module);
  const { memory, record_pulse: call } = exports;
  if (!(memory instanceof WebAssembly.Memory) || typeof call !== "function") {
    throw new Error("The Rust recorder must export memory and record_pulse.");
  }
  const response: unknown = call(cycles);
  if (typeof response !== "bigint") throw new Error("record_pulse must return a packed Wasm address and byte count.");
  const address = Number(response >> 32n) >>> 0;
  const length = Number(response & 0xffffffffn);
  if (!address || !length || length > maxRecordingBytes || address + length > memory.buffer.byteLength) {
    throw new Error("The Rust recorder returned an invalid result buffer.");
  }
  return readRecording(JSON.parse(decoder.decode(new Uint8Array(memory.buffer, address, length))));
}

self.onmessage = async ({ data }: MessageEvent<{ wasm: ArrayBuffer; cycles: number; base: string }>) => {
  try {
    const recording = await record(data.wasm, data.cycles);
    const source = await buildPackedMlir(data.base, recording);
    const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", data.wasm));
    const digest = Array.from(hash, byte => byte.toString(16).padStart(2, "0")).join("");
    const modes = recording.carriers.map((_, index) => index);
    const frequencies = recording.carriers.map(carrier => carrier.frequency);
    const result: RustRecorderCapture = {
      source: `// Rust Wasm recorder SHA-256 ${digest}\n// Recording argument ${data.cycles} cycles, packed schema 1.1\n${source}`,
      parameters: Object.fromEntries(recording.parameters.map(({ name, value }) => [name, value])),
      target: recording.legacy ? "Single-carrier Rust recorder" : "Rust recorder",
      options: { clock_ghz: recording.clock, schedule: "asap", carriers: modes, modes,
        level_counts: recording.carriers.map(carrier => carrier.levels), place_qudits: recording.slotCount > 0,
        qudit_frequency_hz: frequencies, drive_frequencies_hz: frequencies,
        readout_frequencies_hz: recording.carriers.map(carrier => carrier.readout),
        drive_scale_rad_per_ns: recording.carriers.map(carrier => carrier.scale),
        ...(!recording.legacy && { population_level: recording.populationIndex }) },
    };
    self.postMessage({ result });
  } catch (error) {
    self.postMessage({ error: error instanceof Error ? error.message : String(error) });
  }
};
