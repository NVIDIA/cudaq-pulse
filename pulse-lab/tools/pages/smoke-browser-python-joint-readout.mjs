// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";

const sha256 = text => createHash("sha256").update(text).digest("hex");

export async function smokePythonJointReadout({ url, navigate, rpc, until, evaluate, page, editPythonValue, capturePython, revision }) {
  const fixture = JSON.parse(await readFile(new URL("./native-python-readout.json", import.meta.url), "utf8"));
  assert.equal(fixture.core_revision, revision);
  const source = "routines/browser-python-joint-readout-feedback.py";
  const profile = "devices/browser-python-joint-readout.json";
  assert.equal(sha256((await rpc("read_file", { path: source })).text), fixture.source_sha256);
  assert.equal(sha256((await rpc("read_file", { path: profile })).text), fixture.profile_sha256);
  const editor = new URL(url);
  editor.hash = "/?" + new URLSearchParams({ source });
  await navigate(editor.href);
  const draft = await editPythonValue(source, /\bcorrection\s*:\s*float\s*=\s*(?<value>0\.25)(?=\s*[,)]\s*)/, "0.3");
  const { recipe, mlir } = await capturePython(draft);
  assert.equal((mlir.match(/\bpulse\.readout\b/g) ?? []).length, 2);
  assert.match(mlir, /scf\.if/);
  assert.deepEqual(recipe.routine.options.readout_frequencies_hz, [6.67e9, 6.83e9]);
  // Schedule rows name each line's qudit and role instead of its line number.
  const rows = await until(() => evaluate(`(() => {
    const names = [...document.querySelectorAll('#compiler-output .pl-gantt__lane-name')].map(name => name.textContent);
    return names.length ? names : false;
  })()`), "the named schedule rows of the joint readout");
  assert.deepEqual([...rows].sort(), ["q0 · drive", "q0 · readout", "q1 · drive", "q1 · readout"], rows.join(", "));
  if (process.env.PULSE_LAB_SCREENSHOTS) {
    await evaluate(`document.querySelector('#compiler-output .pl-gantt')?.scrollIntoView({ block: "center" })`);
    const { data } = await page("Page.captureScreenshot", { format: "png" });
    await mkdir(process.env.PULSE_LAB_SCREENSHOTS, { recursive: true });
    await writeFile(join(process.env.PULSE_LAB_SCREENSHOTS, "joint-readout-schedule-rows.png"), Buffer.from(data, "base64"));
  }
  console.log(`Chrome named the joint readout's schedule rows: ${rows.join(", ")}.`);

  const path = "experiments/browser-python-joint-readout.lab.json";
  const saved = await rpc("create_recipe", { path, recipe: {
    ...recipe, parameters: { correction: 0.3 }, shots: 32,
    axes: [{ name: "amplitude", spacing: "values", values: fixture.points.map(point => point.parameters.amplitude) }],
    routine: { ...recipe.routine, options: { ...recipe.routine.options, seed: 391 } },
  } });
  const { id } = await rpc("submit", { path, revision: saved.revision, action: "run" });
  await until(async () => {
    const run = await rpc("get_run", { id });
    if (run.status === "failed") throw new Error(run.error);
    return run.status === "succeeded" && run;
  }, "the joint Python readout sweep", 45_000);

  let populationError = 0;
  for (const [index, expected] of fixture.points.entries()) {
    const point = await rpc("get_point", { id, index });
    assert.deepEqual(point.point, expected.parameters);
    const artifact = async name => JSON.parse((await rpc("read_artifact", { id, index, name })).text);
    const controller = await artifact("controller");
    assert.deepEqual(controller.events.map(({ kind, qudit, start_cycles, duration_cycles, frequency_hz, conditions }) =>
      [kind, qudit ?? null, start_cycles, duration_cycles, frequency_hz ?? null, conditions]), expected.events);

    const record = await artifact("measurement_branches");
    assert.deepEqual(record.measurements, [
      { readout: 0, qudit: 1, iteration: [], start_ns: 8, end_ns: 16 },
      { readout: 1, qudit: 0, iteration: [], start_ns: 8, end_ns: 20 },
    ]);
    assert.equal(record.branches.length, expected.branches.length);
    for (const [levels, probability] of expected.branches) {
      const found = record.branches.find(branch => branch.levels.join() === levels.join());
      assert(Math.abs(found?.probability - probability) < 1e-12, `Native branch ${levels} at point ${index}`);
    }
    const shots = await artifact("shot_records");
    assert.deepEqual(shots.measurements, record.measurements);
    assert.equal(shots.records.length, 32);
    assert(shots.records.every(row => record.branches.some(branch => branch.levels.join() === row.join())));
    assert.equal(point.populations.length, expected.populations.length);
    for (const [basis, value] of point.populations.entries()) {
      populationError = Math.max(populationError, Math.abs(value - expected.populations[basis]));
    }
  }
  assert(populationError < 1e-12);
  console.log(`Chrome captured two physical Python readout windows, cross-carrier feedback, and both joint distributions (max population error ${populationError}).`);
}
