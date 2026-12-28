// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";

assert(process.argv[2], "Usage: node check-electronics-wasm.mjs <pulse_electronics.wasm>");
const module = await WebAssembly.compile(await readFile(process.argv[2]));
assert.deepEqual(WebAssembly.Module.imports(module), []);
const { exports } = await WebAssembly.instantiate(module);
const { memory, pulse_electronics_prepare: prepare, pulse_electronics_derive: derive,
  pulse_electronics_prepare_controller: prepareController,
  pulse_electronics_decorate_shared_drives: decorate } = exports;
assert(memory instanceof WebAssembly.Memory);
assert.equal(prepare(0), 0);
assert.equal(prepare((2 << 20) + 1), 0);
assert.equal(prepareController(0), 0);
assert.equal(prepareController((16 << 20) + 1), 0);

function invoke(writer, operation, source) {
  const input = new TextEncoder().encode(source);
  const address = writer(input.length) >>> 0;
  assert(address);
  new Uint8Array(memory.buffer, address, input.length).set(input);
  const output = operation();
  const offset = Number(output >> 32n) >>> 0;
  const length = Number(output & 0xffffffffn);
  return JSON.parse(new TextDecoder().decode(new Uint8Array(memory.buffer, offset, length)));
}

assert.equal(typeof invoke(prepare, derive, "{").error, "string");
const line = { qudits: [1, 0], max_concurrent_tones: 2 };
const program = { format: "cudaq-pulse.controller/1", controller: 1,
  lines: [{ line: 3, role: "drive", qudit: 0 }, { line: 5, role: "drive", qudit: 1 }],
  events: [{ index: 0, kind: "drive", line: 3, start_cycles: 0, duration_cycles: 8 },
    { index: 1, kind: "drive", line: 5, start_cycles: 0, duration_cycles: 6 }] };
const decorated = invoke(prepareController, decorate, JSON.stringify({ program, drive_lines: [line] }));
assert.deepEqual(decorated.result, { ...program,
  lines: program.lines.map(row => ({ ...row, ...line })),
  events: program.events.map((row, tone_slot) => ({ ...row, tone_slot })) });
const ambiguous = invoke(prepareController, decorate, JSON.stringify({ program, drive_lines: [line, line] }));
assert.match(ambiguous.error, /only one shared drive line/);
const probe = { ...program,
  lines: program.lines.map(row => ({ ...row, role: "readout" })),
  events: program.events.map(row => ({ ...row, kind: "readout" })) };
const multiplexed = invoke(prepareController, decorate, JSON.stringify({ program: probe, readout_lines: [line] }));
assert.deepEqual(multiplexed.result, { ...probe,
  lines: probe.lines.map(row => ({ ...row, ...line })),
  events: probe.events.map((row, tone_slot) => ({ ...row, tone_slot })) });
assert.match(invoke(prepareController, decorate,
  JSON.stringify({ program: probe, readout_lines: [line, line] })).error, /only one shared readout line/);
console.log("Control electronics WebAssembly ABI smoke passed.");
