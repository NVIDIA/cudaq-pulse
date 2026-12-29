// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";

export async function smokePythonFlux({ url, navigate, until, rpc, editPythonValue, capturePython }) {
  const sourcePath = "routines/browser-python-flux-pair.py";
  const workbench = new URL(url);
  workbench.hash = "/?" + new URLSearchParams({ source: sourcePath });
  await navigate(workbench.href);

  const draft = await editPythonValue(sourcePath, /\bflux_cycles\s*:\s*float\s*=\s*(?<value>24)(?=\s*[,)]\s*)/, "26");
  const { recipe, mlir } = await capturePython(draft);
  assert.match(mlir, /pulse\.get_coupling_line .*delay_cycles = 4 : i64, grid_cycles = 2 : i64/);
  assert.match(mlir, /pulse\.drive_baseband/);
  assert.match(mlir, /arith\.fptosi/);
  assert.deepEqual(recipe.routine.options.exchange_couplings, [{ carriers: [0, 1], strength_hz: 5e6 }]);
  assert.equal(recipe.routine.options.flux_tunings[0].carrier, 1);
  assert.equal(recipe.parameters.flux_cycles, 26);
  const { flux_cycles: _width, ...parameters } = recipe.parameters;
  const sweep = { ...recipe, parameters, axes: [{ name: "flux_cycles", spacing: "values", values: [24, 40] }] };
  await assert.rejects(() => rpc("validate", { recipe: { ...sweep, axes: [{ ...sweep.axes[0], values: [0, 40] }] } }),
    /Set waveform duration flux_cycles from 1 to 4,096 cycles/);
  const path = "experiments/browser-python-flux-sweep.lab.json";
  const saved = await rpc("create_recipe", { path, recipe: sweep });
  const { id } = await rpc("submit", { path, revision: saved.revision, action: "run" });
  await until(async () => {
    const run = await rpc("get_run", { id });
    if (run.status === "failed") throw new Error(run.error);
    return run.status === "succeeded" && run;
  }, "the Python flux duration sweep", 40_000);

  // Pinned native C ABI on the same profile, Pulse MLIR, and bound points.
  const expected = [
    [0.7712754255365716, 0.06152992673227252, 0.16709101006208987, 0.00010363766906613611],
    [0.7712754255365716, 0.1011814495547651, 0.1274394872395973, 0.00010363766906613611],
  ];
  for (const [index, width] of [24, 40].entries()) {
    const point = await rpc("get_point", { id, index });
    assert.equal(point.schedule.duration_cycles, 20 + width);
    assert.deepEqual(point.schedule.events.map(event => [event.start_cycles, event.duration_cycles]), [[0, 16], [20, width]]);
    const artifact = await rpc("read_artifact", { id, index, name: "density_matrix" });
    const density = JSON.parse(artifact.text);
    assert.equal(density.dimension, 4);
    for (const [level, value] of expected[index].entries()) {
      assert(Math.abs(density.row_major[level * 5][0] - value) < 1e-12);
    }
    assert(point.diagnostics.some(item => item.message.includes("not exported")));
  }
  console.log("Chrome captured an SDK flux line on physical carrier 1 and matched native timing and populations at two duration points.");
}
