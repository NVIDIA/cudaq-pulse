// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { createHash } from "node:crypto";

const results = '[aria-label="Python script results"]';
const scriptPath = "routines/browser-smoke-python-mlir.py";
const script = `import json

from pulse_lab import compile_mlir, read_artifact, read_text, simulate_mlir

source = await read_text("routines/chevron.mlir")
options = {
    "clock_ghz": 2,
    "carriers": [0],
    "modes": [0],
    "level_counts": [2],
    "qudit_frequency_hz": [3884968867.2938495],
    "drive_frequencies_hz": [3884968867.2938495],
    "controller": {"version": 2, "sample_rate_ghz": 4},
    "simulation": {"record_density_matrix": True},
}
compile_run = await compile_mlir(
    source,
    entry="chevron",
    options=options,
    parameters={"amplitude": 0.115, "detuning_hz": 3.5e6},
)
controller = json.loads(await read_artifact(compile_run["id"], "controller"))
print(controller["format"], controller["sample_rate_ghz"], "GSa/s")

run = await simulate_mlir(
    source,
    entry="chevron",
    options=options,
    parameters={"detuning_hz": 3.5e6},
    axes=[{"name": "amplitude", "spacing": "values", "values": [0.08, 0.115, 0.16]}],
)
for result in run["results"]:
    print(result["display_point"], result["metrics"]["population"])
`;

export async function smokePythonScript({ url, navigate, clickButton, evaluate, until, rpc, editPythonValue }) {
  const sourceRoute = path => {
    const route = new URL(url);
    route.hash = "/?" + new URLSearchParams({ source: path });
    return route.href;
  };

  await navigate(sourceRoute("routines/chevron.mlir"));
  await until(() => evaluate(`document.querySelector('.pulse-compiler-source button[aria-pressed=true][title]')?.title === "routines/chevron.mlir"`),
    "the transmon Pulse MLIR source used by the Python script");
  await rpc("create_file", { path: scriptPath, text: script });
  await navigate(sourceRoute(scriptPath));
  const draft = await editPythonValue(scriptPath, /["']GSa\/(?<value>s)["']/, "s from draft");
  await clickButton("Run Python script");
  await until(async () => {
    const error = await evaluate(`document.querySelector(${JSON.stringify(results + " [role=alert]")})?.innerText`);
    if (error) throw new Error(error);
    return evaluate(`document.querySelector(${JSON.stringify(results + " pre")})?.innerText.includes("GSa/s from draft")`);
  }, "output from the unsaved Python script", 45_000);

  const mlirPath = "routines/chevron.mlir";
  const original = (await rpc("read_file", { path: mlirPath })).text;
  const revision = createHash("sha256").update(draft).digest("hex");
  const pythonRuns = (await rpc("list_runs")).filter(job => job.files?.[scriptPath]?.revision === revision);
  assert.equal(pythonRuns.length, 2, "The Python compile and sweep each retained the draft bytes");
  const compile = await rpc("get_run", { id: pythonRuns.find(run => run.action === "compile").id });
  const simulation = await rpc("get_run", { id: pythonRuns.find(run => run.action === "run").id });

  for (const job of [compile, simulation]) {
    assert.equal(job.status, "succeeded");
    const snapshot = await rpc("read_snapshot_file", { id: job.id, path: scriptPath });
    assert.equal(snapshot.text, draft);
    assert.equal(snapshot.revision, revision);
    assert.equal((await rpc("read_snapshot_file", { id: job.id, path: job.recipe.routine.source })).text, original);
  }
  assert.equal(compile.point_count, 1);
  assert.equal(simulation.point_count, 3);
  assert.equal(compile.schedule.duration_cycles, 64);
  const artifact = (job, name, index) => rpc("read_artifact", { id: job.id, name, index });
  assert.equal((await artifact(compile, "scheduled_mlir", 0)).text, (await artifact(simulation, "scheduled_mlir", 1)).text);
  const controller = JSON.parse((await artifact(compile, "controller", 0)).text);
  assert.equal(controller.format, "cudaq-pulse.controller/2");
  assert.equal(controller.sample_rate_ghz, 4);
  const density = JSON.parse((await artifact(simulation, "density_matrix", 1)).text);
  assert.equal(density.format, "cudaq-pulse.lab.density-matrix/1");
  assert.equal(density.dimension, 2);
  // The native C ABI for the pinned core gives this excited-state population at amplitude 0.115.
  assert(Math.abs(density.row_major[3][0] - 0.774648273884702) < 1e-12);
  await clickButton("Inspect Python simulation");
  await until(() => evaluate(`new URLSearchParams(location.hash.split("?")[1]?.split("#")[0]).get("run") ===
    ${JSON.stringify(simulation.id)} && Boolean(document.getElementById("recorded-run"))`), "the recorded Python simulation");

  const visual = (await rpc("read_recipe", { path: "experiments/browser-visual-chevron.lab.json" })).recipe;
  const visualPath = "experiments/browser-python-saved-sweep.lab.json";
  const saved = await rpc("create_recipe", { path: visualPath, recipe: {
    ...visual, name: "Python-driven visual calibration", parameters: { detuning: 0 }, shots: 0,
    axes: [{ name: "amplitude", spacing: "values", values: [0.04, 0.115, 0.2] }],
  } });
  const visualScript = "routines/browser-python-saved-sweep.py";
  const visualText = `from pulse_lab import compile_experiment, read_point, simulate_experiment

path = ${JSON.stringify(visualPath)}
try:
    await simulate_experiment(path, revision="stale revision")
except Exception as diagnostic:
    assert "experiment changed" in str(diagnostic).lower()
else:
    raise AssertionError("A stale recipe revision must not run")

try:
    await read_point(${JSON.stringify(simulation.id)})
except Exception as diagnostic:
    assert "unavailable" in str(diagnostic)
else:
    raise AssertionError("This script did not create that run")

compiled = await compile_experiment(path, point=1, revision=${JSON.stringify(saved.revision)})
simulated = await simulate_experiment(path)
point = await read_point(simulated["id"], point=1)
assert point["point"] == {"detuning": 0, "amplitude": 0.115}
assert point["metrics"]["population"] == simulated["results"][1]["metrics"]["population"]
print("Saved visual calibration complete")
`;
  await rpc("create_file", { path: visualScript, text: visualText });
  await navigate(sourceRoute(visualScript));
  await until(() => evaluate(`new URLSearchParams(location.hash.split("?")[1]).get("source") === ${JSON.stringify(visualScript)} &&
    [...document.querySelectorAll("button")].some(button => button.textContent === "Run Python script" && !button.disabled)`),
  "the Python script linked to a saved visual experiment");
  await clickButton("Run Python script");
  await until(async () => {
    const error = await evaluate(`document.querySelector(${JSON.stringify(results + " [role=alert]")})?.innerText`);
    if (error) throw new Error(error);
    return evaluate(`document.querySelector(${JSON.stringify(results + " pre")})?.innerText.includes("Saved visual calibration complete")`);
  }, "the Python-driven visual sweep", 45_000);
  const visualRuns = (await rpc("list_runs")).filter(job => job.recipe_path === visualPath);
  assert.equal(visualRuns.length, 2);
  const compiledGraph = visualRuns.find(job => job.action === "compile");
  const simulatedGraph = visualRuns.find(job => job.action === "run");
  assert.equal(compiledGraph.point_index, 1);
  assert.equal(simulatedGraph.point_count, 3);
  assert.equal((await artifact(compiledGraph, "scheduled_mlir", 1)).text,
    (await artifact(simulatedGraph, "scheduled_mlir", 1)).text);
  const graph = await rpc("read_file", { path: visual.routine.source });
  for (const job of visualRuns) {
    assert.equal(job.recipe_revision, saved.revision);
    assert.equal((await rpc("read_snapshot_file", { id: job.id, path: graph.path })).revision, graph.revision);
    assert.equal((await rpc("read_snapshot_file", { id: job.id, path: visualScript })).text, visualText);
  }
  assert.equal((await rpc("read_recipe", { path: visualPath })).revision, saved.revision);
  const { id: directId } = await rpc("submit", { path: visualPath, revision: saved.revision, action: "run" });
  const direct = await until(async () => {
    const run = await rpc("get_run", { id: directId });
    if (run.status === "failed") throw new Error(run.error);
    return run.status === "succeeded" && run;
  }, "the same saved visual sweep submitted directly");
  const scripted = await rpc("get_run", { id: simulatedGraph.id });
  assert.deepEqual(scripted.results, direct.results);
  await clickButton("Inspect Python compile");
  await until(() => evaluate(`(() => {
    const query = new URLSearchParams(location.hash.split("?")[1]?.split("#")[0]);
    return query.get("run") === ${JSON.stringify(compiledGraph.id)} && query.get("point") === "1";
  })()`), "the compiled point selected by Python in Run");

  const errorPath = "routines/browser-python-script-diagnostic.py";
  await rpc("create_file", { path: errorPath, text: 'print("Python output before failure")\nraise ValueError("Python diagnostic probe")\n' });
  await navigate(sourceRoute(errorPath));
  await until(() => evaluate(`new URLSearchParams(location.hash.split("?")[1]).get("source") === ${JSON.stringify(errorPath)} &&
    [...document.querySelectorAll("button")].some(button => button.textContent === "Run Python script" && !button.disabled)`),
  "the Python diagnostic script");
  await clickButton("Run Python script");
  await until(() => evaluate(`(() => {
    const result = document.querySelector(${JSON.stringify(results)});
    const alert = result?.querySelector('[role="alert"]');
    return result?.querySelector("pre")?.innerText.includes("Python output before failure") &&
      alert?.innerText.includes("Python diagnostic probe") && alert?.innerText.includes(${JSON.stringify(errorPath)});
  })()`), "Python stdout and a source-path traceback");
  await clickButton("Jump to line 2");
  await until(() => evaluate(`Boolean(document.activeElement?.closest(".pulse-compiler-source") ||
    document.querySelector('button[aria-controls="compiler-left-pane"][aria-pressed="true"]'))`),
  "the user error returning focus to the Python source");

  const typoPath = "routines/browser-python-operation-typo.py";
  const correct = (await rpc("read_file", { path: "routines/browser-python-drive.py" })).text;
  const typo = correct.replace(/\bdrive(?=\()/, "drvie");
  assert.notEqual(typo, correct, "The diagnostic fixture misspells a kernel drive call");
  const typoLine = typo.slice(0, typo.indexOf("drvie")).split("\n").length;
  await rpc("create_file", { path: typoPath, text: typo });
  await navigate(sourceRoute(typoPath));
  await until(() => evaluate(`document.querySelector('.pulse-compiler-source button[aria-pressed=true]')?.title ===
    ${JSON.stringify(typoPath)} && Boolean(document.querySelector('button[data-command="compile"]:enabled'))`),
  "the kernel with a misspelled browser Pulse operation");
  await clickButton("Compile");
  await until(() => evaluate(`Array.from(document.querySelectorAll('#compiler-output [role=alert]')).some(alert =>
    alert.textContent.includes(${JSON.stringify(`Line ${typoLine}.`)}) && alert.textContent.includes("'drvie'") &&
    alert.textContent.includes("Did you mean 'drive'?"))`), "a compiler diagnostic naming the mistyped operation and its source line");

  const loopPath = "routines/browser-python-script-cancel.py";
  await rpc("create_file", { path: loopPath, text: "while True:\n    pass\n" });
  await navigate(sourceRoute(loopPath));
  await until(() => evaluate(`new URLSearchParams(location.hash.split("?")[1]).get("source") === ${JSON.stringify(loopPath)} &&
    [...document.querySelectorAll("button")].some(button => button.textContent === "Run Python script" && !button.disabled)`),
  "the Python cancellation script");
  await clickButton("Run Python script");
  await clickButton("Cancel Python script");
  await until(() => evaluate(`[...document.querySelectorAll("button")].some(button =>
    button.textContent === "Run Python script" && !button.disabled)`), "the Python worker to terminate");
  console.log("Chrome ran Python with workspace MLIR and a saved visual calibration, verified artifacts, and checked source-line tracebacks, typo suggestions, and cancellation.");
}
