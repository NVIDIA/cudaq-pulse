// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

interface PackedMlirInput {
  words: bigint[];
  clock: number;
  quditCount: number;
  slotCount: number;
  carriers: { frequency: number; readout: number }[];
  parameters: { name: string; type: "f64" | "i64" }[];
}

const encoder = new TextEncoder();
const decoder = new TextDecoder("utf-8", { fatal: true });

type Cabi = {
  _malloc: (size: number) => number;
  _free: (address: number) => void;
  _cqp_abi_version: () => number;
  _cqp_context_acquire: (output: number) => number;
  _cqp_context_release: (context: number) => void;
  _cqp_module_build_packed: (context: number, words: number, count: number, inputs: number, output: number) => number;
  _cqp_module_print: (module: number, level: number, output: number) => number;
  _cqp_module_free: (module: number) => void;
  _cqp_buffer_free: (buffer: number) => void;
  _cqp_last_error: () => number;
  UTF8ToString: (address: number) => string;
};

async function pulseCabi(base: string) {
  const loader = new URL("engine/pulse_engine.mjs", base);
  const response = await fetch(new URL("pulse_engine.wasm", loader));
  if (!response.ok) throw new Error("This browser build is missing the Pulse C ABI.");
  const compiled = await WebAssembly.compile(await response.arrayBuffer());
  const { default: create } = await import(/* @vite-ignore */ loader.href);
  let memory: WebAssembly.Memory | undefined;
  const cabi: Cabi = await create({
    instantiateWasm(imports: WebAssembly.Imports, ready: (instance: WebAssembly.Instance, module: WebAssembly.Module) => void) {
      const instance = new WebAssembly.Instance(compiled, imports);
      memory = Object.values(instance.exports).find(value => value instanceof WebAssembly.Memory);
      ready(instance, compiled);
      return instance.exports;
    },
  });
  const abi = cabi._cqp_abi_version();
  if (!memory || (abi !== 57 && abi !== 58)) throw new Error("This compiler requires browser Pulse C ABI 0.57 or 0.58.");
  return { cabi, memory };
}

function lower(cabi: Cabi, memory: WebAssembly.Memory, recording: PackedMlirInput) {
  const owned: number[] = [];
  const view = () => new DataView(memory.buffer);
  function allocate(size: number) {
    const pointer = cabi._malloc(size);
    if (!pointer) throw new Error("The browser C ABI could not allocate the recorder input.");
    owned.push(pointer);
    new Uint8Array(memory.buffer, pointer, size).fill(0);
    return pointer;
  }
  function string(value: string) {
    const bytes = encoder.encode(value);
    const pointer = allocate(bytes.length + 1);
    new Uint8Array(memory.buffer, pointer, bytes.length).set(bytes);
    return pointer;
  }
  const u32 = (at: number, value: number) => view().setUint32(at, value, true);
  const i64 = (at: number, value: bigint) => view().setBigInt64(at, value, true);
  const f64 = (at: number, value: number) => view().setFloat64(at, value, true);
  function check(code: number) {
    if (code) {
      const message = view().getUint32(cabi._cqp_last_error() + 24, true);
      throw new Error(message ? cabi.UTF8ToString(message) : "The browser C ABI rejected the packed program.");
    }
  }
  let context = 0, module = 0, printed = 0;
  try {
    const contextOut = allocate(4);
    check(cabi._cqp_context_acquire(contextOut));
    context = view().getUint32(contextOut, true);
    const tape = allocate(recording.words.length * 8);
    recording.words.forEach((word, index) => i64(tape + 8 * index, word));
    const count = recording.carriers.length;
    const drives = allocate(count * 8), readouts = allocate(count * 8);
    recording.carriers.forEach((carrier, index) => {
      f64(drives + 8 * index, carrier.frequency);
      f64(readouts + 8 * index, carrier.readout);
    });
    const parameterCount = recording.parameters.length;
    const names = parameterCount ? allocate(parameterCount * 4) : 0;
    const types = parameterCount ? allocate(parameterCount * 4) : 0;
    recording.parameters.forEach(({ name, type }, index) => {
      u32(names + 4 * index, string(name));
      u32(types + 4 * index, string(type));
    });
    // The wasm32 layout of cqp_build_inputs is identical in ABI 0.57 and 0.58.
    const packed = allocate(88);
    u32(packed, 88);
    u32(packed + 4, 1);
    u32(packed + 8, 1);
    f64(packed + 16, recording.clock);
    i64(packed + 24, BigInt(recording.quditCount));
    u32(packed + 32, drives);
    u32(packed + 36, count);
    u32(packed + 40, readouts);
    u32(packed + 44, count);
    u32(packed + 48, names);
    u32(packed + 52, types);
    u32(packed + 56, parameterCount);
    u32(packed + 60, string("main"));
    i64(packed + 64, BigInt(recording.slotCount));
    const moduleOut = allocate(4);
    check(cabi._cqp_module_build_packed(context, tape, recording.words.length, packed, moduleOut));
    module = view().getUint32(moduleOut, true);
    const buffer = allocate(8);
    check(cabi._cqp_module_print(module, 0, buffer));
    printed = buffer;
    const address = view().getUint32(buffer, true);
    const length = view().getUint32(buffer + 4, true);
    if (!address || !length || length > 2 * 1024 * 1024) throw new Error("The packed program produced oversized Pulse MLIR.");
    return decoder.decode(new Uint8Array(memory.buffer, address, length));
  } finally {
    if (printed) cabi._cqp_buffer_free(printed);
    if (module) cabi._cqp_module_free(module);
    if (context) cabi._cqp_context_release(context);
    for (const pointer of owned.reverse()) cabi._free(pointer);
  }
}

export async function buildPackedMlir(base: string, recording: PackedMlirInput) {
  const { cabi, memory } = await pulseCabi(base);
  return lower(cabi, memory, recording);
}
