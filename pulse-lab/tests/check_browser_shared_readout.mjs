// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import esbuild from "../console/node_modules/esbuild/lib/main.js";

const [, , engine, electronics, fixture] = process.argv;
assert(engine && electronics && fixture, "Pass the Pulse engine loader, electronics Wasm, and native oracle JSON.");
const { default: create } = await import(pathToFileURL(resolve(engine)));
const runtime = await create();
const { instance } = await WebAssembly.instantiate(await readFile(electronics));
const addon = instance.exports;
const { outputFiles } = await esbuild.build({
  entryPoints: [fileURLToPath(new URL("../console/src/pulse/browser/compositionControls.ts", import.meta.url))],
  bundle: true, write: false, platform: "node", format: "esm",
});
const { compositionControls } = await import("data:text/javascript;base64," + Buffer.from(outputFiles[0].contents).toString("base64"));
const expected = JSON.parse(await readFile(fixture, "utf8"));

function exchange(prepare, execute, document) {
  const input = new TextEncoder().encode(JSON.stringify(document));
  const address = prepare(input.length) >>> 0;
  assert(address);
  new Uint8Array(addon.memory.buffer, address, input.length).set(input);
  const packed = execute();
  const length = Number(packed & 0xffffffffn);
  const offset = Number(packed >> 32n) >>> 0;
  const result = JSON.parse(new TextDecoder().decode(new Uint8Array(addon.memory.buffer, offset, length)));
  assert(result.result, result.error);
  return result.result;
}

function run(input, edit = system => system) {
  const frequencies = input.target.qudits.map(qudit => qudit.frequency_hz);
  const readout = input.target.qudits.map(qudit => qudit.readout.frequency_hz);
  const options = {
    carriers: [0, 1], modes: [0, 1], level_counts: [2, 2], dt_ns: .05,
    schedule: "asap", place_qudits: false,
    drive_frequencies_hz: frequencies, qudit_frequency_hz: frequencies, readout_frequencies_hz: readout,
    drive_scale_rad_per_ns: [1, 1], anharmonicity_hz: [-2e8, -2e8],
    ...compositionControls(edit(structuredClone(input.control))),
  };
  const source = "module {\n" + input.mlir.split("\n").slice(1).join("\n")
    .replace(/ attributes \{pulse\.schedule_state = #[^}]+}/g, "")
    .replace(/ <\{duration_cycles = \d+ : i64, start_cycles = \d+ : i64}>/g, "");
  const request = { action: "run", source, entry: "main", target: "shared-readout-pair", points: [{}], options };
  const address = runtime.ccall("pulse_engine_run_json", "number", ["string"], [JSON.stringify(request)]);
  assert(address);
  try { return JSON.parse(runtime.UTF8ToString(address)); }
  finally { runtime._pulse_engine_free_json(address); }
}

const projection = program => ({
  lines: program.lines.map(({ line, qudit, qudits, role, max_concurrent_tones }) =>
    [line, qudit, qudits, role, max_concurrent_tones]),
  events: program.events.filter(event => event.kind === "drive" || event.kind === "readout")
    .map(({ kind, line, qudit, start_cycles, duration_cycles, frequency_hz, tone_slot, samples }) =>
      [kind, line, qudit, start_cycles, duration_cycles, frequency_hz, tone_slot, samples]),
});

function checkPopulation(actual, reference) {
  assert.equal(actual.populations.length, reference.population.length);
  const error = Math.max(...actual.populations.map((value, index) => Math.abs(value - reference.population[index])));
  assert(error < 1e-8, String(error));
  return error;
}

for (const [name, input] of Object.entries(expected.runs)) {
  const derived = exchange(addon.pulse_electronics_prepare, addon.pulse_electronics_derive, input.rack);
  assert.deepEqual(derived.control_system.controllers[0].readout_lines[0], input.control.controllers[0].readout_lines[0]);
  const response = run(input);
  assert(response.ok, response.error);
  const [point] = response.results;
  const program = JSON.parse(point.artifacts.controller);
  const decorated = exchange(addon.pulse_electronics_prepare_controller, addon.pulse_electronics_decorate_shared_drives, {
    program, readout_lines: input.control.controllers[0].readout_lines.map(({ qudits, max_concurrent_tones }) => ({ qudits, max_concurrent_tones })),
  });
  assert.deepEqual(projection(decorated), projection(input.controller), name);
  console.log(name, "matches pinned SDK controller samples and tone slots. Population error", checkPopulation(point, input));
}

const setLimit = (input, field, value) => run(input, system => {
  system.controllers[0][field] = value;
  return system;
});
const overlap = expected.runs.overlap;
const narrow = input => run(input, system => {
  system.controllers[0].readout_lines[0].max_concurrent_tones = 1;
  return system;
});
for (const [result, pattern] of [
  [narrow(overlap), /plays 2 tones at once.*max_concurrent_tones/],
  [narrow(expected.raw), /plays 2 tones at once.*max_concurrent_tones/],
  [setLimit(overlap, "max_frequencies_per_line", 1), /2 tone frequencies; the controller holds 1/],
  [setLimit(overlap, "waveform_memory_samples", 143), /memory/],
  [setLimit(expected.raw, "waveform_memory_samples", 143), /memory/],
]) {
  assert.equal(result.ok, false, JSON.stringify(result));
  assert.match(result.error, pattern);
}
assert.equal(setLimit(overlap, "waveform_memory_samples", 144).ok, true);
assert.equal(setLimit(expected.raw, "waveform_memory_samples", 144).ok, true);

const raw = run(expected.raw);
assert(raw.ok, raw.error);
const [sample] = raw.results;
assert.equal(sample.artifacts.controller, undefined);
const acquisition = JSON.parse(sample.artifacts.acquisition_windows);
assert.deepEqual(acquisition.windows.map(window => [window.qudit, window.end_cycles, window.input_end_cycles]), [
  [0, 43, 50], [1, 43, 55],
]);
console.log("Raw shared probes match native population and individual input acquisition timing. Population error", checkPopulation(sample, expected.raw));
