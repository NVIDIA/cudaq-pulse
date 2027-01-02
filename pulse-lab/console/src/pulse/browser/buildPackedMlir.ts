// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

export interface PackedMlirInput {
  words: bigint[];
  clock: number;
  quditCount: number;
  slotCount: number;
  carriers: { frequency: number; readout: number }[];
  parameters: { name: string; type: "f64" | "i64" }[];
}

const encoder = new TextEncoder();
const decoder = new TextDecoder("utf-8", { fatal: true });

type PulseRuntime = {
  ccall: (name: string, result: "number" | null, argumentTypes: string[], args: Array<string | number>) => number;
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

export async function openPulseRuntime(base: string) {
  const loader = new URL("engine/pulse_engine.mjs", base);
  const wasm = fetch(new URL("pulse_engine.wasm", loader)).then(async response => {
    if (!response.ok) throw new Error("This browser build is missing the Pulse C ABI.");
    if (typeof WebAssembly.compileStreaming === "function" && response.headers.get("content-type") === "application/wasm") {
      return WebAssembly.compileStreaming(response);
    }
    return WebAssembly.compile(await response.arrayBuffer());
  });
  const [{ default: create }, compiled] = await Promise.all([
    import(/* @vite-ignore */ loader.href),
    wasm,
  ]);
  let memory: WebAssembly.Memory | undefined;
  const runtime: PulseRuntime = await create({
    locateFile: (filename: string) => new URL(filename, loader).href,
    instantiateWasm(imports: WebAssembly.Imports, ready: (instance: WebAssembly.Instance, module: WebAssembly.Module) => void) {
      const instance = new WebAssembly.Instance(compiled, imports);
      memory = Object.values(instance.exports).find(value => value instanceof WebAssembly.Memory);
      ready(instance, compiled);
      return instance.exports;
    },
  });
  return { runtime, memory };
}

// The encoded C ABI version is (major << 16) | minor. This file writes the
// cqp_build_inputs, cqp_error and cqp_buffer layouts of the ABIs listed here
// by hand, and nothing else checks them: raise lastPackedAbiMinor only in the
// commit that moves the engine pin, after reading those layouts again.
const firstPackedAbiMinor = 57;
const lastPackedAbiMinor = 58;

export function supportedPackedAbi(encoded: number) {
  const minor = encoded & 0xffff;
  return encoded >>> 16 === 0 && minor >= firstPackedAbiMinor && minor <= lastPackedAbiMinor;
}

export function buildPackedMlir(cabi: PulseRuntime, wasmMemory: WebAssembly.Memory | undefined, recording: PackedMlirInput) {
  if (!wasmMemory) throw new Error("The browser Pulse runtime did not provide its Wasm memory.");
  const memory = wasmMemory;
  const abi = cabi._cqp_abi_version();
  if (!supportedPackedAbi(abi)) {
    throw new Error(`This compiler requires browser Pulse C ABI 0.${firstPackedAbiMinor} to 0.${lastPackedAbiMinor}, not ${abi >>> 16}.${abi & 0xffff}.`);
  }
  const owned: number[] = [];
  let cachedView = new DataView(memory.buffer);
  const view = () => {
    if (cachedView.buffer !== memory.buffer) cachedView = new DataView(memory.buffer);
    return cachedView;
  };
  function allocate(size: number, zero = true) {
    const pointer = cabi._malloc(size);
    if (!pointer) throw new Error("The browser C ABI could not allocate the recorder input.");
    owned.push(pointer);
    if (zero && size > 0) new Uint8Array(memory.buffer, pointer, size).fill(0);
    return pointer;
  }
  function string(value: string) {
    const bytes = encoder.encode(value);
    const pointer = allocate(bytes.length + 1, false);
    const target = new Uint8Array(memory.buffer, pointer, bytes.length + 1);
    target.set(bytes);
    target[bytes.length] = 0;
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
    const wordCount = recording.words.length;
    const tape = allocate(wordCount * 8, false);
    const tapeView = view();
    for (let i = 0; i < wordCount; i++) tapeView.setBigInt64(tape + 8 * i, recording.words[i], true);
    const count = recording.carriers.length;
    const drives = allocate(count * 8, false), readouts = allocate(count * 8, false);
    const carrierView = view();
    for (let i = 0; i < count; i++) {
      carrierView.setFloat64(drives + 8 * i, recording.carriers[i].frequency, true);
      carrierView.setFloat64(readouts + 8 * i, recording.carriers[i].readout, true);
    }
    const parameterCount = recording.parameters.length;
    const names = parameterCount ? allocate(parameterCount * 4, false) : 0;
    const types = parameterCount ? allocate(parameterCount * 4, false) : 0;
    for (let i = 0; i < parameterCount; i++) {
      const param = recording.parameters[i];
      u32(names + 4 * i, string(param.name));
      u32(types + 4 * i, string(param.type));
    }
    // The wasm32 layout of cqp_build_inputs, unchanged from ABI 0.57 on.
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
    check(cabi._cqp_module_build_packed(context, tape, wordCount, packed, moduleOut));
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
    for (let i = owned.length - 1; i >= 0; i--) cabi._free(owned[i]);
  }
}
