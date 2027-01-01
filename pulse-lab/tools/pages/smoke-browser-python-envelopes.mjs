// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";

export async function smokePythonEnvelopes({ url, navigate, until, rpc, editPythonValue, capturePython }) {
  const native = JSON.parse(await readFile(new URL("./native-python-envelopes.json", import.meta.url)));
  const build = await readFile(new URL("./build-browser-engine.sh", import.meta.url), "utf8");
  assert.equal(native.format, "cudaq-pulse.lab.native-python-envelopes/1");
  assert.equal(native.core_revision, build.match(/^pulse_revision=([0-9a-f]{40})$/m)[1]);

  const path = "routines/browser-python-waveform-suite.py";
  const workbench = new URL(url);
  workbench.hash = "/?" + new URLSearchParams({ source: path });
  await navigate(workbench.href);
  const draft = await editPythonValue(path, /\bbeta\s*:\s*float\s*=\s*(?<value>0\.25)(?=\s*[,)]\s*)/, String(native.beta));
  const { recipe, mlir } = await capturePython(draft);
  for (const op of ["drag", "cosine", "gaussian_square", "tanh_ramp", "custom_samples", "derivative", "scale", "add"]) {
    assert(mlir.includes(`pulse.${op} `), `The SDK capture retains pulse.${op}`);
  }
  assert.match(mlir, /complex\.create .*%arg1/);
  assert.equal(recipe.routine.options.sample_rate_ghz, native.sample_rate_ghz);
  assert.equal(recipe.parameters.beta, native.beta);

  const sweepPath = "experiments/browser-python-waveform-suite.lab.json";
  const saved = await rpc("create_recipe", { path: sweepPath, recipe: {
    ...recipe, parameters: { beta: native.beta }, axes: [
      { name: "amplitude", spacing: "values", values: native.points.map(point => point.amplitude) },
    ],
  } });
  const { id } = await rpc("submit", { path: sweepPath, revision: saved.revision, action: "run" });
  await until(async () => {
    const run = await rpc("get_run", { id });
    if (run.status === "failed") throw new Error(run.error);
    return run.status === "succeeded" && run;
  }, "the Python envelope sweep", 45_000);

  let sampleError = 0;
  for (const [index, expected] of native.points.entries()) {
    const point = await rpc("get_point", { id, index });
    assert.equal(point.schedule.duration_cycles, expected.cycles);
    const text = (await rpc("read_artifact", { id, index, name: "controller" })).text;
    const controller = JSON.parse(text);
    assert.equal(controller.sample_rate_ghz, native.sample_rate_ghz);
    assert.equal(controller.events.length, expected.events.length);
    for (const [eventIndex, event] of controller.events.entries()) {
      const nativeEvent = expected.events[eventIndex];
      assert.deepEqual([event.start_cycles, event.duration_cycles],
        [nativeEvent.start_cycles, nativeEvent.duration_cycles]);
      for (const component of ["re", "im"]) {
        assert.equal(event.samples[component].length, nativeEvent.samples[component].length);
        event.samples[component].forEach((sample, offset) => {
          sampleError = Math.max(sampleError, Math.abs(sample - nativeEvent.samples[component][offset]));
        });
      }
    }
  }
  assert(sampleError < 1e-12, `Maximum waveform sample error was ${sampleError}.`);
  console.log(`Chrome traced six Python waveform envelopes and matched native schedules and I/Q samples at two sweep points (max error ${sampleError}).`);
}
