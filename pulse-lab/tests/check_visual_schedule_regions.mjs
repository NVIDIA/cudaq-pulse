// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { pathToFileURL } from "node:url";

const [enginePath, emitterPath, fixturePath] = process.argv.slice(2);
const { default: createEngine } = await import(pathToFileURL(enginePath));
const { browserVisualOperations, generateBrowserVisual } = await import(pathToFileURL(emitterPath));
const { cases, options } = JSON.parse(await readFile(fixturePath, "utf8"));
const engine = await createEngine();
assert(browserVisualOperations.has("schedule_region"));

function compile(request) {
  const address = engine.ccall("pulse_engine_run_json", "number", ["string"], [JSON.stringify(request)]);
  assert(address);
  try {
    return JSON.parse(engine.UTF8ToString(address));
  } finally {
    engine._pulse_engine_free_json(address);
  }
}

for (const expected of cases) {
  const emitted = generateBrowserVisual(expected.graph);
  const parent = emitted.source_map.local, child = emitted.source_map.local_drive;
  assert(parent.start_line < child.start_line && child.end_line < parent.end_line);
  const request = {
    action: "compile", entry: emitted.entry, source: emitted.text, target: expected.graph.name, points: [{}],
    options: { ...emitted.routine_options, ...options },
  };
  const result = compile(request);
  if (expected.error) {
    assert.equal(result.ok, false);
    assert(result.error.includes(expected.error), result.error);
  } else {
    assert(result.ok, result.error);
    const point = result.results?.[0] ?? result;
    const events = point.schedule.events.map(event => [event.operation, event.qudit, event.start_cycles, event.duration_cycles]);
    assert.deepEqual(events, expected.events);
    assert.equal(point.schedule.duration_cycles, expected.duration);
    const controller = JSON.parse(point.artifacts.controller);
    const drives = controller.events.filter(event => event.kind === "drive").map(event => [event.start_cycles, event.phase_rad]);
    assert.deepEqual(drives, expected.drives);
  }
  console.log(`PASS ${expected.graph.name} on native and Wasm`);
}
