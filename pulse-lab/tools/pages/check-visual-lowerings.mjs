// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import esbuild from "../../console/node_modules/esbuild/lib/main.js";

const app = fileURLToPath(new URL("../../", import.meta.url));
assert(process.argv[2], "Pass the path to the installed pulse_engine.mjs.");
const { default: createEngine } = await import(pathToFileURL(resolve(process.argv[2])));
const engine = await createEngine();
const directory = await mkdtemp(join(tmpdir(), "pulse-lowerings-"));

function execute(source, entry, options, point, action = "compile") {
  const request = JSON.stringify({ action, source, entry, options, points: [point] });
  const address = engine.ccall("pulse_engine_run_json", "number", ["string"], [request]);
  assert(address, "The Pulse engine returned no result");
  try {
    const result = JSON.parse(engine.UTF8ToString(address));
    assert.equal(result.ok, true, result.error);
    return action === "run" ? result.results[0] : result;
  } finally {
    engine._pulse_engine_free_json(address);
  }
}

const scenarioCode = `
import json
from pathlib import Path
from pulselab.visual_execution import calibrated_options
from pulselab.visual_program import generate_visual
from tests.visual_cases import CASES
from tests.check_visual_broadcast import graph as broadcast_graph
from tests.check_visual_transitions import graph as transition_graph
from tests.test_measured_gaussian_area import MODEL as measured_area_model, measured_area_graph

starter = Path("browser-starter")
cases = [(name, CASES[name](), {}, None, []) for name in
         ("timeline", "waveforms", "frames", "variable_timing", "repeat", "acquire", "scalar_expression", "scheduled_region")]
reset = json.loads((starter / "routines/visual_active_reset.pulse.json").read_text())
reset_options = json.loads((starter / "experiments/browser-visual-reset.lab.json").read_text())["routine"]["options"]
cases.append(("calibrated reset", reset, reset_options, (starter / "devices/chevron-target.json").read_bytes(), []))
cases.append(("retained measurement", CASES["retained_measurement"](), reset_options,
              (starter / "devices/chevron-target.json").read_bytes(), []))
cases.append(("alternate drive tone", transition_graph(), {
    "drive_frequencies_hz": [5e9],
    "line_tones": [{"qudit": 0, "is_readout": False, "default_transition": [0, 1],
                    "tones": [{"transition": [1, 2], "frequency_hz": 4.7e9}]}],
}, None, []))
cases.append(("visual motion", CASES["motion"](), {"clock_ghz": 1.0}, None, []))
cases.append(("broadcast drive", broadcast_graph(), {
    "clock_ghz": 1.0, "sample_rate_ghz": 1.0, "qudit_frequency_hz": [5e9, 5.1e9],
    "control_system": {"controllers": [{"limits": {"drive_lines": [
        {"qudits": [0, 1], "broadcast": True, "name": "rydberg", "frequency_hz": 5e9},
    ]}}]},
}, None, []))
area = CASES["area_calibration"]()
area["operations"][1]["area_rad"] = "theta"
cases.append(("Gaussian area", area, {"area_drives": {"0": {"rate_rad_per_ns": 0.17, "anharmonicity_hz": -330000000}}},
              None, [{"theta": -1.57}, {"theta": 0.4}]))
cases.append(("measured Gaussian area", measured_area_graph(), {"area_drives": {"0": measured_area_model}}, None, []))

result = []
for name, graph, settings, profile, points in cases:
    options = calibrated_options({"schedule": "alap", "sample_rate_ghz": 2.0, **settings}, profile)
    options.setdefault("drive_frequencies_hz", [5e9, 5.1e9])
    options.setdefault("readout_frequencies_hz", [6.75e9, 6.85e9])
    native = generate_visual("mlir", graph, target_options=options)
    result.append({"name": name, "graph": graph, "options": options, "native": native,
                   "points": points or [{parameter["name"]: parameter["default"] for parameter in native["parameters"]}]})
print(json.dumps(result, allow_nan=False))
`;

try {
  const compiled = join(directory, "visual-lowering.mjs");
  await esbuild.build({ entryPoints: [join(app, "console", "src", "pulse", "browser", "visualMlir.ts")],
    outfile: compiled, bundle: true, format: "esm", platform: "node", logLevel: "silent" });
  const { generateBrowserVisual } = await import(pathToFileURL(compiled));
  const cases = JSON.parse(execFileSync(process.env.PYTHON ?? "python3", ["-B", "-c", scenarioCode], { cwd: app, encoding: "utf8" }));
  for (const { name, graph, options, native, points } of cases) {
    const browser = generateBrowserVisual(graph, options);
    assert.deepEqual(browser.parameters, native.parameters, `${name} parameter schema`);
    for (const point of points) {
      // The source emitters use different SSA names. Verify their scheduled
      // program and controller behavior through the same runtime.
      const nativeOptions = { ...native.routine_options, ...options };
      const browserOptions = { ...browser.routine_options, ...options };
      const nativePoint = execute(native.text, native.entry, nativeOptions, point);
      const browserPoint = execute(browser.text, browser.entry, browserOptions, point);
      assert.deepEqual(browserPoint.schedule, nativePoint.schedule, `${name} schedule at ${JSON.stringify(point)}`);
      assert.deepEqual(browserPoint.diagnostics, nativePoint.diagnostics, `${name} export diagnostics`);
      if (name === "acquire") {
        assert.match(nativePoint.diagnostics?.[0]?.message ?? "", /does not carry acquisition windows/);
        assert.equal(browserPoint.artifacts.scheduled_mlir, nativePoint.artifacts.scheduled_mlir, `${name} scheduled MLIR`);
        const acquisition = JSON.parse(nativePoint.artifacts.acquisition_windows);
        assert.deepEqual(JSON.parse(browserPoint.artifacts.acquisition_windows), acquisition, `${name} ABI acquisition windows`);
        assert.deepEqual(acquisition.windows, [{ qudit: 0, end_cycles: 384, rounds: [] }]);
      } else if (name === "retained measurement") {
        assert.match(nativePoint.diagnostics?.[0]?.message ?? "", /cannot export a value the program computes at run time/);
        const nativeRun = execute(native.text, native.entry, nativeOptions, point, "run");
        const browserRun = execute(browser.text, browser.entry, browserOptions, point, "run");
        assert.equal(nativeRun.measurements.length, 3);
        assert.deepEqual(browserRun.measurements, nativeRun.measurements, `${name} measurement windows`);
        assert.deepEqual(browserRun.branches, nativeRun.branches, `${name} branch probabilities`);
        assert.deepEqual(browserRun.metrics, nativeRun.metrics, `${name} metrics`);
      } else if (name === "visual motion") {
        assert.equal(nativePoint.schedule.duration_ns, 40000);
        assert.deepEqual(nativePoint.schedule.motion_events.map(event => event.moves), [[{ carrier: 0, from: 0, to: 4 }]]);
        assert.equal(nativePoint.artifacts.controller, undefined);
        assert.equal(browserPoint.artifacts.controller, undefined);
      } else {
        assert(nativePoint.artifacts.controller, `${name}: ${JSON.stringify(nativePoint.diagnostics)}`);
        const left = JSON.parse(nativePoint.artifacts.controller);
        const right = JSON.parse(browserPoint.artifacts.controller);
        assert.deepEqual(right, left, `${name} emitted controller program`);
        if (name === "broadcast drive") {
          const lines = left.lines.filter(line => line.role === "drive");
          assert.deepEqual(lines.map(line => line.qudits), [[0, 1]]);
          const drives = left.events.filter(event => event.kind === "drive");
          assert.deepEqual(drives.map(event => [event.line, event.start_cycles, event.duration_cycles]),
            [[lines[0].line, 0, 120], [lines[0].line, 140, 80]]);
        }
      }
    }
    console.log(`PASS ${name} across both visual lowerers`);
  }
} finally {
  await rm(directory, { recursive: true, force: true });
}
