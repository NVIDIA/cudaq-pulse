// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";

export async function smokePythonFeedback({ url, navigate, until, rpc, editPythonValue, capturePython }) {
  const path = "routines/browser-python-two-arm-feedback.py";
  const compiler = new URL(url);
  compiler.hash = "/?" + new URLSearchParams({ source: path });
  await navigate(compiler.href);
  const draft = await editPythonValue(path, /\bcorrection\s*:\s*float\s*=\s*(?<value>0\.25)(?=\s*[,)]\s*)/, "0.3");
  const { recipe, mlir } = await capturePython(draft);
  assert.match(mlir, /scf\.if/);
  assert.match(mlir, /\} else \{/);
  assert.equal(recipe.parameters.correction, 0.3);

  const experiment = "experiments/browser-python-two-arm-sweep.lab.json";
  const saved = await rpc("create_recipe", { path: experiment, recipe: {
    ...recipe, parameters: { correction: recipe.parameters.correction },
    axes: [{ name: "amplitude", spacing: "values", values: [0.125, 0.2] }],
  } });
  const { id } = await rpc("submit", { path: experiment, revision: saved.revision, action: "run" });
  await until(async () => {
    const run = await rpc("get_run", { id });
    if (run.status === "failed") throw new Error(run.error);
    return run.status === "succeeded" && run;
  }, "both Python feedback branches to simulate");

  // Pinned native Python SDK, ideal readout, exact branches, and 0.025 ns steps.
  const reference = [
    { probabilities: [0.7701511529340695, 0.22984884706593017], population: 0.13349993934849183 },
    { probabilities: [0.48540023884935546, 0.5145997611506443], population: 0.13268770919686074 },
  ];
  for (const [index, expected] of reference.entries()) {
    const point = await rpc("get_point", { id, index });
    assert.equal(point.schedule.duration_cycles, 64);
    const readArtifact = async name => JSON.parse((await rpc("read_artifact", { id, index, name })).text);
    const controller = await readArtifact("controller");
    const condition = arm => [{ branch: 0, arm, readouts: [2], answers: [], test: "is_set" }];
    assert.deepEqual(controller.events.map(event => [event.kind, event.start_cycles, event.duration_cycles, event.conditions]), [
      ["drive", 0, 16, []], ["sync", 16, 0, []], ["readout", 16, 32, []], ["sync", 48, 0, []],
      ["drive", 48, 16, condition(true)], ["drive", 48, 12, condition(false)],
    ]);
    const readout = await readArtifact("measurement_branches");
    assert.deepEqual(readout.measurements, [{ readout: 0, qudit: 0, iteration: [], start_ns: 8, end_ns: 24 }]);
    const sorted = [...readout.branches].sort((left, right) => left.levels[0] - right.levels[0]);
    assert.deepEqual(sorted.map(branch => branch.levels), [[0], [1]]);
    sorted.forEach((branch, level) => assert(Math.abs(branch.probability - expected.probabilities[level]) < 1e-12));
    assert(Math.abs(point.metrics.population - expected.population) < 1e-12);
  }
  console.log("Chrome captured both arms of a Python readout branch and matched native timing, probabilities, and final population.");
}
