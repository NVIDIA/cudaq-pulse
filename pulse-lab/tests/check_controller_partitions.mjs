// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { pathToFileURL } from "node:url";

const [enginePath, fixturePath] = process.argv.slice(2);
const { default: createEngine } = await import(pathToFileURL(enginePath));
const { source, target, expected } = JSON.parse(await readFile(fixturePath, "utf8"));
const engine = await createEngine();
const request = { action: "compile", entry: "main", source, points: [{}], options: {
  concrete: true, clock_ghz: target.clock_ghz, carriers: [0, 1],
  drive_frequencies_hz: target.qudit_frequencies_hz, readout_frequencies_hz: target.readout_frequencies_hz,
  controller: { controller: 0 },
} };
const address = engine.ccall("pulse_engine_run_json", "number", ["string"], [JSON.stringify(request)]);
assert(address);
try {
  const result = JSON.parse(engine.UTF8ToString(address));
  assert(result.ok, result.error);
  const point = result.results?.[0] ?? result;
  assert.deepEqual(JSON.parse(point.artifacts.acquisition_windows), expected);
  assert.equal(point.artifacts.controller, undefined);
  assert(point.diagnostics.some(item => item.message.includes("acquisition windows")));
  console.log("PASS browser Wasm matches the pristine native acquisition-window sidecar");
} finally {
  engine._pulse_engine_free_json(address);
}
