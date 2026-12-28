// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { pathToFileURL } from "node:url";

const [enginePath, emitterPath, fixturePath, baselinePath] = process.argv.slice(2);
const { default: createEngine } = await import(pathToFileURL(enginePath));
const { generateBrowserVisual } = await import(pathToFileURL(emitterPath));
const { target, cases } = JSON.parse(await readFile(fixturePath, "utf8"));
const engine = await createEngine();
const baseline = baselinePath && await (await import(pathToFileURL(baselinePath))).default();

function execute(runtime, request) {
  const address = runtime.ccall("pulse_engine_run_json", "number", ["string"], [JSON.stringify(request)]);
  assert(address);
  try {
    return JSON.parse(runtime.UTF8ToString(address));
  } finally {
    runtime._pulse_engine_free_json(address);
  }
}

function equalPulseData(actual, expected, label) {
  if (typeof expected === "number") {
    assert(Math.abs(actual - expected) <= Math.max(1e-10, Math.abs(expected) * 1e-14),
      `${label} differs (${actual}, ${expected})`);
  } else if (Array.isArray(expected)) {
    assert.equal(actual.length, expected.length, label);
    expected.forEach((value, index) => equalPulseData(actual[index], value, `${label}[${index}]`));
  } else if (expected && typeof expected === "object") {
    for (const [key, value] of Object.entries(expected)) equalPulseData(actual?.[key], value, `${label}.${key}`);
  } else {
    assert.equal(actual, expected, label);
  }
}

const pulses = document => document.events.filter(({ kind }) => kind === "drive" || kind === "readout");
const fields = ["kind", "line", "qudit", "start_cycles", "duration_cycles", "frequency_hz", "phase_rad", "waveform", "samples"];
for (const { graph, references } of cases) {
  const emitted = generateBrowserVisual(graph, {
    ...target, level_counts: [3], drive_frequencies_hz: target.qudit_frequencies_hz.slice(0, 1),
    readout_frequencies_hz: target.readout_frequencies_hz.slice(0, 1),
  });
  const request = { action: "compile", target: target.name ?? graph.name, entry: emitted.entry,
    points: [{}], source: emitted.text, options: { ...emitted.routine_options, sample_rate_ghz: 2, schedule: "alap" } };
  const result = execute(engine, request);
  assert(result.ok, result.error);
  const point = result.results?.[0] ?? result;
  assert(point.artifacts.controller, JSON.stringify(point.diagnostics));
  if (baseline) {
    const prior = execute(baseline, request);
    assert(prior.ok, prior.error);
    assert.equal(point.artifacts.controller, (prior.results?.[0] ?? prior).artifacts.controller,
      `${graph.name}: pinned export bytes`);
  }
  const controller = JSON.parse(point.artifacts.controller);
  assert(controller.lines.every(line => !Object.hasOwn(line, "line_place")));
  for (const [adapter, reference] of Object.entries(references)) {
    const expected = pulses(reference).map(row => Object.fromEntries(fields.map(field => [field, row[field]])));
    equalPulseData(pulses(controller), expected, `${graph.name}.${adapter}.pulses`);
    const expectedPlaces = reference.lines.map(line => line.line_place ?? 0);
    if (expectedPlaces.some(place => place > 0)) assert.deepEqual(point.schedule.line_places, expectedPlaces);
    equalPulseData(controller.lines, reference.lines.map(({ line_place, ...line }) => line), `${graph.name}.${adapter}.lines`);
  }
  console.log(`PASS ${graph.name} (${pulses(controller).length} calibrated pulses match Python and Rust)`);
}
