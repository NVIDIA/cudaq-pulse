// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { join } from "node:path";

const digest = text => createHash("sha256").update(text).digest("hex");

async function smokeWiringDrag({ clickButton, evaluate, page, until }) {
  await clickButton("New blank composition");
  const canvas = '[aria-label="Wiring canvas"]';
  for (const kind of ["DAC", "Output"]) {
    await until(() => evaluate(`(() => {
      const field = document.querySelector(".control-inventory select");
      if (!field) return false;
      Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, "value").set.call(field, ${JSON.stringify(kind)});
      field.dispatchEvent(new Event("change", { bubbles: true }));
      return true;
    })()`), `the ${kind} constructor`);
    await until(() => evaluate(`(() => {
      const button = [...document.querySelectorAll(".control-inventory button")]
        .find(item => item.textContent.includes("Add control unit") && !item.disabled);
      if (!button) return false;
      button.click();
      return true;
    })()`), `adding the ${kind} to the canvas`);
  }

  const source = `${canvas} [data-id="part:dac"] [data-handleid="reference-out"]`;
  const target = `${canvas} [data-id="part:output"] [data-handleid="reference-in"]`;
  await until(() => evaluate(`Boolean(document.querySelector(${JSON.stringify(source)}) &&
    document.querySelector(${JSON.stringify(target)}))`), "both drawable component ports");
  await evaluate(`document.querySelector(${JSON.stringify(canvas)}).scrollIntoView({ block: "center" })`);
  const positions = await until(() => evaluate(`(() => {
    const points = ${JSON.stringify([source, target])}.map(selector => {
      const handle = document.querySelector(selector);
      const box = handle?.getBoundingClientRect();
      if (!box?.width || !box.height) return;
      const x = box.left + box.width / 2;
      const y = box.top + box.height / 2;
      if (document.elementFromPoint(x, y)?.closest(".react-flow__handle") === handle) return { x, y };
    });
    return points.every(Boolean) && points;
  })()`), "the fitted ports are reachable by the pointer");
  const [from, to] = positions;
  await page("Input.dispatchMouseEvent", { type: "mouseMoved", ...from });
  await page("Input.dispatchMouseEvent", { type: "mousePressed", button: "left", buttons: 1, clickCount: 1, ...from });
  for (let step = 1; step <= 12; step++) {
    const fraction = step / 12;
    await page("Input.dispatchMouseEvent", { type: "mouseMoved", button: "left", buttons: 1,
      x: from.x + fraction * (to.x - from.x), y: from.y + fraction * (to.y - from.y) });
  }
  await page("Input.dispatchMouseEvent", { type: "mouseReleased", button: "left", clickCount: 1, ...to });
  const edge = `${canvas} [data-testid="rf__edge-reference:output:dacs:0"]`;
  await until(() => evaluate(`Boolean(document.querySelector(${JSON.stringify(edge)}))`),
    "the real pointer drag created the DAC reference");
  console.log("Chrome dragged a DAC to a compatible output port on the fitted wiring canvas.");
}

export async function smokeCompilerLayout({ url, openWorkspace, navigate, rpc, evaluate, until, clickButton, page, python }) {
  const starters = [
    ["transmon-rabi", "experiments/surface17-chevron.lab.json", "routines/chevron.mlir", "experiments/surface17-rabi.lab.json"],
    ["neutral-atoms", "experiments/rydberg-chevron.lab.json", "routines/rydberg-chevron.mlir", "experiments/rydberg-chain-rabi.lab.json"],
    ["cat-qubits", "experiments/cat-displacement-interference.lab.json", "routines/cat-displacement-interference.mlir", "experiments/cat-register-displacement.lab.json"],
  ];
  const selectedSource = "document.querySelector('.pulse-compiler-source button[aria-pressed=true][title]')?.title";
  const starterCompositionPath = "devices/starter.electronics.json";
  const starterWiringRevisions = new Set();
  const clickTab = name => until(() => evaluate(`(() => {
    const link = [...document.querySelectorAll('nav[aria-label="Main navigation"] a')]
      .find(item => item.textContent.trim() === ${JSON.stringify(name)});
    if (!link) return false;
    link.click();
    return true;
  })()`), `the main ${name} link`);
  for (const [id, recipe, program, calibration] of starters) {
    const route = new URL(url);
    route.searchParams.set("workspace", id);
    route.hash = "/run";
    await openWorkspace(route.href);
    await until(() => evaluate(`document.querySelector("#run")?.dataset.recipe === ${JSON.stringify(recipe)}`),
      `the selected Run experiment in ${id}`);
    assert(!await evaluate(`[...document.querySelectorAll('#run label')].some(label => label.firstElementChild?.textContent === "Experiment")`),
      "Run uses the experiment selected in Compiler");
    assert.deepEqual(await evaluate(`[...document.querySelectorAll('nav[aria-label="Main navigation"] a')]
      .map(link => link.textContent.trim())`), ["Device", "Calibration", "Compiler", "Run"],
    "Workspace navigation follows the four primary tabs in order");
    await clickTab("Compiler");
    await until(() => evaluate(`${selectedSource} === ${JSON.stringify(program)}`),
      `the default experiment opens its editable MLIR source in ${id}`);
    assert(await evaluate('location.hash === "#/"'), "Compiler navigation should open without implicit recipe context");
    const heading = ".compiler-heading";
    const pythonSource = python && await evaluate(`(${selectedSource})?.endsWith(".py")`);
    if (pythonSource) {
      await until(() => evaluate(`Boolean(document.querySelector('${heading} button'))`),
        "the Python script action in the Compiler heading");
    }
    assert.deepEqual(await evaluate(`[...document.querySelectorAll('${heading} :is(button, input, select, summary, a)')]
      .map(element => element.textContent.trim())`), pythonSource ? ["Open in Run", "Run Python script"] : ["Open in Run"]);
    assert.equal(await evaluate(`new URLSearchParams(document.querySelector('${heading} a').hash.split("?")[1]).get("recipe")`), recipe,
      "Open in Run uses the experiment in the compiler heading");
    assert(await evaluate(`document.querySelector('${heading}').nextElementSibling.matches('.compiler-workbench') &&
      Boolean(document.querySelector('#compiler-output [data-command="compile"]')) &&
      Boolean(document.querySelector('#compiler-output [aria-label="Auto compile"]'))`),
    "The heading leads straight to the workbench, with compile controls in Output");
    assert.equal(await evaluate(`Boolean(document.querySelector('#compiler-workspace-files section[aria-label="Experiments"]'))`), false);

    for (const [label, pathname] of [["Device", "/device"], ["Calibration", "/calibration"], ["Run", "/run"]]) {
      await clickTab(label);
      await until(() => evaluate(`location.hash.startsWith(${JSON.stringify("#" + pathname + "?")})`),
        `${label} in ${id}`);
      assert.equal(await evaluate('new URLSearchParams(location.hash.split("?")[1]).get("recipe")'), recipe,
        `Compiler must preserve the selected experiment in ${label}`);
      if (pathname === "/calibration") {
        await until(() => evaluate(`document.querySelector("#builder")?.dataset.recipe === ${JSON.stringify(calibration)}`),
          `the isolated calibration default in ${id}`);
        const { recipe: calibrationRecipe } = await rpc("read_recipe", { path: calibration });
        assert.equal(calibrationRecipe.axes.length, 1, `${id} opens Calibration on its one-dimensional routine`);
      }
      if (pathname === "/device") {
        const saved = await rpc("read_file", { path: starterCompositionPath });
        const wiring = JSON.parse(saved.text);
        assert(wiring.parts.length >= 8 && wiring.lines.length >= 3 &&
          new Set(wiring.lines.map(line => line.carrier)).size >= 2, `${id} ships a multi-carrier rack`);
        starterWiringRevisions.add(digest(saved.text));
        await until(() => evaluate(`[...document.querySelectorAll("#control-composition label")]
          .find(label => label.firstElementChild?.textContent === "Saved composition")
          ?.querySelector("select")?.value === ${JSON.stringify(starterCompositionPath)} &&
          document.querySelectorAll('#control-composition [aria-label="Wiring canvas"] .react-flow__edge').length >= 3`),
        `${id} opens with its saved signal paths visible`);
        if (python) {
          await clickButton("Derive control system");
          await until(async () => {
            const error = await evaluate('document.querySelector("#control-composition [role=alert]")?.textContent');
            if (error) throw new Error(error);
            return evaluate('document.querySelector(\'#control-composition pre[aria-label="Pulse MLIR"]\')?.textContent.includes("pulse.control_system")');
          }, `the default ${id} rack derives against its physical inventory`, 45_000);
        }
        if (id === starters[0][0]) await smokeWiringDrag({ clickButton, evaluate, page, until });
      }
    }
    await clickTab("Compiler");
    await until(() => evaluate(`${selectedSource} === ${JSON.stringify(program)}`),
      `Compiler source remains selected after a tab round trip in ${id}`);
    if (id !== starters[0][0]) continue;

    const transmonFiles = await rpc("list_files");
    assert(!transmonFiles.some(({ path }) => path === "routines/browser-python-mlir.py"),
      "Transmons omits the retired Python MLIR example");
    const examples = [
      "routines/browser-python-drive.py", "routines/browser-python-independent-pair.py",
      "routines/browser-python-waveform-suite.py", "routines/browser-python-flux-pair.py",
      "routines/browser-python-readout.py",
    ];
    const exampleSelector = path => `#compiler-workspace-files [data-import-folder="examples"] button[title="${path}"]`;
    for (const path of examples) {
      assert(await evaluate(`Boolean(document.querySelector(${JSON.stringify(exampleSelector(path))})?.getClientRects().length)`),
        `${path} should be visible in the Examples folder`);
    }
    await evaluate(`document.querySelector(${JSON.stringify(exampleSelector(examples[0]))}).click()`);
    await until(() => evaluate(`${selectedSource} === ${JSON.stringify(examples[0])}`), "open the Python tutorial from Examples");

    await clickButton("Assistant");
    await until(() => evaluate(`document.querySelector("#pulse-assistant[open] h3")?.textContent === "Under construction"`),
      "the browser Assistant placeholder");
    await until(() => evaluate(`(() => {
      const close = document.querySelector('button[aria-label="Close experiment assistant"]');
      if (!close) return false;
      close.click();
      return true;
    })()`), "close the browser Assistant");

    assert(!await evaluate('document.querySelector(".pl-topbar button[aria-label^=Current]")'));
    async function openPalette() {
      await until(() => evaluate(`(() => {
        const trigger = document.querySelector('button[aria-label^="Search workspace"]');
        if (!trigger) return false;
        trigger.click();
        return true;
      })()`), "the workspace search trigger");
      await until(() => evaluate(`Boolean(document.querySelector('dialog[aria-label="Command palette"][open]'))`),
        "the workspace search opened");
    }
    async function searchPalette(query, expected) {
      await openPalette();
      await until(() => evaluate(`(() => {
        const search = document.querySelector('dialog[aria-label="Command palette"][open] input');
        if (!search) return false;
        Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set.call(search, ${JSON.stringify(query)});
        search.dispatchEvent(new Event("input", { bubbles: true }));
        return true;
      })()`), "the workspace search input");
      await until(() => evaluate(`document.querySelector('dialog[aria-label="Command palette"][open] [role="option"] .pl-palette__label')
        ?.firstChild?.textContent === ${JSON.stringify(expected)}`), `the best result for ${query}`);
      await evaluate(`document.querySelector('dialog[aria-label="Command palette"][open] input')
        .dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }))`);
    }

    await openPalette();
    const paletteLabels = await evaluate(`[...document.querySelectorAll(
      'dialog[aria-label="Command palette"][open] [role="option"] .pl-palette__label')]
      .map(label => label.firstChild?.textContent)`);
    const sectionName = label => label.split(" › ").at(-1);
    assert(["Device", "Calibration", "Compiler", "Run"].every(label => paletteLabels.includes(label)),
      "Workspace search includes all four primary views");
    assert(!paletteLabels.some(label => /^QEC\b/i.test(label) ||
      ["Decoder health", "Memory simulation", "Detector examples", "Telemetry"].includes(sectionName(label))),
    "Workspace search omits QEC navigation and section commands");
    await evaluate(`document.querySelector('dialog[aria-label="Command palette"][open]')
      .dispatchEvent(new Event("cancel", { cancelable: true }))`);
    await until(() => evaluate(`!document.querySelector('dialog[aria-label="Command palette"][open]')`),
      "the workspace search closed");
    await searchPalette("routines chevron mlir", "Rabi chevron · .mlir");
    await until(() => evaluate(`${selectedSource} === "routines/chevron.mlir"`), "open a source file by path from workspace search");
    const visualRecipe = "experiments/browser-visual-rabi.lab.json";
    const { recipe: visual } = await rpc("read_recipe", { path: visualRecipe });
    route.hash = "/?" + new URLSearchParams({ recipe: visualRecipe });
    await navigate(route.href);
    const rightTimeline = `Boolean(document.querySelector('#compiler-right-pane #compiler-timeline [aria-label="Pulse timeline editor"]')?.getClientRects().length)`;
    const jsonOutput = `document.querySelector('#compiler-right-pane #compiler-json [aria-label="JSON content"]')`;
    const leftPane = `document.querySelector(".pulse-compiler-left")`;
    await until(() => evaluate(`Boolean(${leftPane}?.querySelector("iframe")?.contentDocument?.querySelector(".visual-wire-grid"))`),
      "the visual Builder in the left pane");
    await until(() => evaluate('Boolean(document.querySelector("#compiler-output")?.getClientRects().length)'),
      "compiler Output as the default right pane");
    assert.equal(await evaluate(rightTimeline), false);
    assert.equal(await evaluate(`Boolean(${leftPane}.querySelector('[aria-label="Pulse source editor"]'))`), false);
    assert.equal(await evaluate(`Boolean(${leftPane}.querySelector("iframe").contentDocument.querySelector('.visual-board-modes, .visual-native-schedule'))`), false);
    await clickButton("Timeline");
    await until(() => evaluate(rightTimeline), "the optional timeline in the right pane");
    assert.equal(await evaluate(`Boolean(${leftPane}.querySelector('[aria-label="Pulse timeline editor"]'))`), false);
    assert.equal(await evaluate('Boolean(document.querySelector("#compiler-output")?.getClientRects().length)'), false);
    const graph = await rpc("read_file", { path: visual.routine.source });
    const durationInput = `document.querySelector('#compiler-timeline [aria-label="Selected pulse timing"] label:nth-child(2) input')`;
    await until(() => evaluate(`(() => {
      const handle = document.querySelector("#compiler-timeline .pl-tl__resize");
      if (!handle) return false;
      handle.closest('[role="button"]').focus();
      return true;
    })()`), "a resizable pulse in the Timeline");
    await until(() => evaluate(`Boolean(${durationInput})`), "the exact duration input");
    await evaluate(`(() => {
      const duration = ${durationInput};
      duration.focus();
      duration.value = String(duration.valueAsNumber + 5);
      duration.blur();
    })()`);
    await clickButton("JSON");
    await until(() => evaluate(`Boolean(${jsonOutput}?.textContent && ${jsonOutput}.textContent !== ${JSON.stringify(graph.text)})`),
      "the Timeline edit in the read-only JSON output");
    await evaluate('window.dispatchEvent(new KeyboardEvent("keydown", { key: "z", ctrlKey: true, bubbles: true }))');
    await until(() => evaluate(`${jsonOutput}?.textContent === ${JSON.stringify(graph.text)}`), "global undo restored the exact graph JSON");
    assert.equal(await evaluate(`Boolean(${leftPane}.querySelector('[aria-label="Pulse source editor"], [aria-label="JSON content"]'))`), false);
    await clickButton("Output");
    await until(() => evaluate('Boolean(document.querySelector("#compiler-output")?.getClientRects().length)'),
      "return to compiler Output");
    assert.equal(await evaluate(rightTimeline), false);

    // A link can ask for every schedule row: the pane then grows to fit them, with no inner scroll.
    route.hash = "/?" + new URLSearchParams({ recipe: visualRecipe, gantt: "fit" });
    await navigate(route.href);
    const ganttBody = `document.querySelector('#compiler-output [aria-label="Scheduled instructions"]')`;
    await until(() => evaluate(`Boolean(${ganttBody}?.querySelector("[data-gantt-index]"))`), "the schedule of the visual Rabi program");
    assert.equal(await evaluate(`${ganttBody}.style.maxHeight`), "none");
    assert(await evaluate(`${ganttBody}.scrollHeight <= ${ganttBody}.clientHeight + 1`), "A fitted schedule has no inner scroll");
    assert.equal(await evaluate(`document.querySelector('#compiler-output [role="separator"][aria-label="Resize the schedule"]')?.getAttribute("aria-valuetext")`),
      "All rows");

    route.hash = "/?" + new URLSearchParams({ source: visualRecipe });
    await navigate(route.href);
    await until(() => evaluate(`Boolean(${jsonOutput}?.getClientRects().length)`), "recipe JSON routed straight to Output");
    assert.equal(await evaluate(`Boolean(${leftPane}.querySelector('[aria-label="Pulse source editor"], [aria-label="JSON content"]'))`), false);

    const blank = "routines/browser-smoke-blank.py";
    const recipesBefore = await rpc("list_recipes");
    await clickButton("New file");
    await until(() => evaluate(`(() => {
      const field = document.querySelector('dialog[open] input[placeholder="routines/my_pulse.py"]');
      if (!field) return false;
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set.call(field, ${JSON.stringify(blank)});
      field.dispatchEvent(new Event("input", { bubbles: true }));
      return true;
    })()`), "the plain source path in the New file dialog");
    await clickButton("Create file");
    await until(() => evaluate(`${selectedSource} === ${JSON.stringify(blank)} &&
      Boolean(document.querySelector('.pulse-compiler-source [aria-label="Pulse source editor"]'))`),
    "the blank Python source opened in the editor");
    assert.equal((await rpc("read_file", { path: blank })).text, "", "New file writes an empty source");
    assert.deepEqual(await rpc("list_recipes"), recipesBefore, "New source creation leaves experiment registration separate");
  }
  assert.equal(starterWiringRevisions.size, 3, "The starter families ship distinct wiring racks");
  console.log("Chrome verified four-tab navigation, distinct preloaded racks and editable Compiler workspaces for all three families, with the Builder on the left and Timeline and JSON in Output.");
}

export async function smokeSourceInputs({ url, navigate, rpc, evaluate, until, page, clickButton }) {
  const workspace = new URL(url);
  workspace.searchParams.set("workspace", "transmon-rabi");
  workspace.hash = "/run?recipe=experiments/browser-rabi.lab.json";
  await navigate(workspace.href);
  await until(() => evaluate('location.search === "?workspace=transmon-rabi" && Boolean(document.querySelector("#run"))'),
    "the source-input test workspace");

  const saved = await rpc("read_recipe", { path: "experiments/browser-rabi.lab.json" });
  const source = await rpc("read_file", { path: saved.recipe.routine.source });
  const target = await rpc("read_file", { path: saved.recipe.routine.options.target_profile });
  const inputs = [
    { path: "routines/captured-rabi.py", text: "CAPTURED_GAIN = 0.125\n" },
    { path: "calibration/captured-rabi.py", text: "CALIBRATION_OFFSET = 0.03125\n" },
    { path: target.path, text: target.text },
  ];
  const payload = JSON.stringify({ format: "cudaq-pulse.lab.experiment/1", recipe: { ...saved.recipe, name: "Rabi with source inputs" },
    source: source.text, target: target.text });
  await assert.rejects(rpc("import_browser_experiment", { payload, captured_sources: [inputs[0], inputs[0]] }), /Duplicate captured source/);
  await assert.rejects(rpc("import_browser_experiment", { payload, captured_sources: [{ path: "../outside.py", text: "x" }] }), /project-relative/);

  const working = await rpc("create_file", inputs[0]);
  const { path } = await rpc("import_browser_experiment", { payload, captured_sources: inputs });
  assert.equal((await rpc("import_browser_experiment", { payload, captured_sources: inputs })).path, path);
  const distinct = await rpc("import_browser_experiment", { payload, captured_sources: [{ ...inputs[0], text: "CAPTURED_GAIN = 0.25\n" }] });
  assert.notEqual(distinct.path, path);
  assert(!(await rpc("list_files")).some(file => file.path === inputs[1].path));
  const portable = await rpc("export_browser_experiment", { path });
  assert.equal(portable.source, source.text);
  assert(!JSON.stringify(portable).includes("CAPTURED_GAIN"));

  const { id } = await rpc("submit", { path, action: "run" });
  async function completed(id) {
    return until(async () => {
      const run = await rpc("get_run", { id });
      if (run.status === "failed") throw new Error(run.error);
      return run.status === "succeeded" && run;
    }, "recorded source-input simulation", 35_000);
  }
  const run = await completed(id);
  const expected = inputs.map(({ path, text }) => ({ path, revision: digest(text), size: Buffer.byteLength(text) }));
  assert.deepEqual(run.source_inputs, expected);
  for (const input of inputs) {
    const captured = await rpc("read_snapshot_file", { id, path: input.path, source_input: true });
    assert.equal(captured.text, input.text);
    assert.equal(captured.revision, digest(input.text));
  }

  const updated = { ...inputs[0], text: "CAPTURED_GAIN = 0.5\n" };
  await rpc("write_file", { ...updated, revision: working.revision });
  const replacement = await rpc("reproduce_run", { id, input_revision: run.input_revision });
  const replay = await completed(replacement.id);
  assert.deepEqual(replay.source_inputs, expected);
  assert.deepEqual(replay.results[0].metrics, run.results[0].metrics);

  const imported = await rpc("read_recipe", { path });
  const mlir = await rpc("read_file", { path: imported.recipe.routine.source });
  const draft = await rpc("compile_source", { path, source: mlir.path, source_revision: mlir.revision,
    text: mlir.text + "\n// Edited generated Pulse MLIR\n" });
  const compiled = await completed(draft.id);
  assert.equal(compiled.source_inputs, undefined, "Edited MLIR must not acquire the original authoring files as active inputs");
  const changedMlir = mlir.text + "\n// Saved change to generated Pulse MLIR\n";
  await rpc("write_file", { path: mlir.path, revision: mlir.revision, text: changedMlir });
  const recaptured = await rpc("import_browser_experiment", { payload, captured_sources: inputs });
  assert.notEqual(recaptured.path, path);
  const fresh = await rpc("read_recipe", { path: recaptured.path });
  assert.equal((await rpc("read_file", { path: fresh.recipe.routine.source })).text, mlir.text);
  assert.equal((await rpc("read_file", { path: mlir.path })).text, changedMlir);

  workspace.hash = "/run?" + new URLSearchParams({ run: id, recipe: path, point: "0" }) + "#program";
  await navigate(workspace.href);
  const capture = 'details:has(ul[aria-label="Captured source inputs"])';
  await until(() => evaluate(`Boolean(document.querySelector(${JSON.stringify(capture)}))`), "captured source input list");
  await evaluate(`document.querySelector(${JSON.stringify(capture)}).open = true`);
  await evaluate(`document.querySelector(${JSON.stringify(capture + " a")}).click()`);
  const editorShows = value => evaluate(`(() => {
    const editor = document.querySelector(".pulse-compiler-source");
    return editor?.textContent.replace(/\\s/g, "").includes(${JSON.stringify(value)});
  })()`);
  await until(() => editorShows("CAPTURED_GAIN=0.125"), "read-only captured source in Compiler Explorer");
  assert(await evaluate(`location.hash.includes("source_input=1") &&
    document.querySelector(".pulse-compiler-source").textContent.includes("Working file")`));
  const capturedUrl = await evaluate("location.href");
  const captureOpen = `location.href === ${JSON.stringify(capturedUrl)} &&
    Boolean([...document.querySelectorAll(".pulse-compiler-source button")]
      .find(button => button.textContent.trim() === "Use captured text as draft" && button.getClientRects().length))`;
  await evaluate("window.pulseSourceInputsBeforeReload = true");
  await page("Page.reload");
  await until(async () => await evaluate(`!window.pulseSourceInputsBeforeReload && ${captureOpen}`) &&
    await editorShows("CAPTURED_GAIN=0.125"), "captured source after browser reload");
  await clickButton("Working file");
  await until(async () => !await evaluate('location.hash.includes("source_input=1")') &&
    await editorShows("CAPTURED_GAIN=0.5"), "working source after browsing its captured revision");
  await navigate(capturedUrl);
  await until(async () => await evaluate(captureOpen) && await editorShows("CAPTURED_GAIN=0.125"),
    "the captured source available for reuse");
  await clickButton("Use captured text as draft");
  await until(async () => await editorShows("CAPTURED_GAIN=0.125") &&
    await evaluate('document.querySelector(".pulse-compiler-source")?.textContent.includes("Draft")'),
  "the captured source restored as an editor draft");
  assert.equal((await rpc("read_file", { path: inputs[0].path })).text, updated.text);
  await clickButton("Save");
  await until(async () => (await rpc("read_file", { path: inputs[0].path })).text === inputs[0].text &&
    await evaluate('!document.querySelector(".pulse-compiler-source")?.textContent.includes("Draft")'),
  "the restored draft saved to the working source");
  console.log("Chrome reopened and restored recorded source inputs as drafts, replayed the capture, and kept source text out of portable downloads.");
}

async function smokeWorkspaceSwitches({ url, navigate, rpc, evaluate, until }, imported, saved) {
  const active = `document.querySelector('nav[aria-label="Main navigation"] a[aria-current="page"]')?.textContent.trim()`;
  const selectedSource = "document.querySelector('.pulse-compiler-source button[aria-pressed=true][title]')?.title";
  const switcher = 'dialog[aria-labelledby="workspace-dialog-title"][open]';
  const commands = 'dialog[aria-label="Command palette"][open]';
  const pageQuery = 'new URL(location.hash.slice(1), location.origin).searchParams';
  const waitView = (id, tab, ready = "true") => until(() => evaluate(`
    new URLSearchParams(location.search).get("workspace") === ${JSON.stringify(id)} &&
    ${active} === ${JSON.stringify(tab)} && (${ready})`), `${tab} in the selected workspace ${id}`);
  const go = async (id, route, tab, ready) => {
    const target = new URL(url);
    target.searchParams.set("workspace", id);
    target.hash = route;
    await navigate(target.href);
    await waitView(id, tab, ready);
  };
  const click = (selector, label) => until(() => evaluate(`(() => {
    const option = document.querySelector(${JSON.stringify(selector)});
    if (!option || option.disabled || !option.getClientRects().length) return false;
    option.click();
    return true;
  })()`), label);
  const openSwitcher = () => click('button[aria-label$=". Switch workspace"]', "open the workspace switcher");
  const selectStarter = name => click(`${switcher} button[aria-label="Open workspace: ${name}"]`, `switch to ${name} from the picker`);
  const hasNoPriorSelection = `["recipe", "source", "point", "share"].every(key => !${pageQuery}.has(key))`;

  await go(imported, "/?source=routines%2Fexample.mlir", "Compiler", `${selectedSource} === "routines/example.mlir"`);
  await openSwitcher();
  await selectStarter("Neutral Atoms");
  await waitView("neutral-atoms", "Compiler", `${selectedSource} === "routines/rydberg-chevron.mlir" && ${hasNoPriorSelection}`);

  const atomRecipe = "experiments/rydberg-chevron.lab.json";
  const catRecipe = "experiments/cat-displacement-interference.lab.json";
  const device = new URLSearchParams({ recipe: atomRecipe, category: "control-system" });
  await go("neutral-atoms", `/device?${device}#resources`, "Device",
    `document.querySelector('nav[aria-label="Device categories"] a[aria-current="page"]')?.textContent.trim() === "Control System"`);
  await openSwitcher();
  await selectStarter("Cat Qubits");
  await waitView("cat-qubits", "Device", `${hasNoPriorSelection} && ${pageQuery}.get("category") === "control-system" &&
    [...document.querySelectorAll("main a")].some(link => link.textContent.trim() === "Open in Run" &&
      new URLSearchParams(link.hash.split("?")[1]).get("recipe") === ${JSON.stringify(catRecipe)})`);

  await go("cat-qubits", "/calibration?" + new URLSearchParams({ recipe: catRecipe }), "Calibration",
    `document.querySelector("#builder")?.dataset.recipe === ${JSON.stringify(catRecipe)}`);
  await click('button[aria-label^="Search workspace"]', "open workspace search on Calibration");
  await until(() => evaluate(`(() => {
    const input = document.querySelector(${JSON.stringify(commands + " input")});
    if (!input) return false;
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set.call(input, "Open Transmons");
    input.dispatchEvent(new Event("input", { bubbles: true }));
    return true;
  })()`), "search for the Transmons workspace");
  await until(() => evaluate(`document.querySelector(${JSON.stringify(commands + ' [role="option"] .pl-palette__label')})
    ?.firstChild?.textContent === "Open Transmons"`), "the Transmons workspace command");
  await evaluate(`document.querySelector(${JSON.stringify(commands + " input")})
    .dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }))`);
  await waitView("transmon-rabi", "Calibration",
    `${hasNoPriorSelection} && document.querySelector("#builder")?.dataset.recipe === "experiments/surface17-rabi.lab.json"`);

  const transmonRecipe = "experiments/surface17-chevron.lab.json";
  const recorded = (await rpc("list_runs")).find(run => run.recipe_path === transmonRecipe && run.action === "run");
  assert(recorded, "The Transmons showcase is available as a recorded run");
  await go("transmon-rabi", "/run?" + new URLSearchParams({ recipe: transmonRecipe, run: recorded.id, point: "0" }), "Run",
    `document.querySelector("#run")?.dataset.recipe === ${JSON.stringify(transmonRecipe)}`);
  await openSwitcher();
  await selectStarter("Neutral Atoms");
  await waitView("neutral-atoms", "Run", `${hasNoPriorSelection} && ${pageQuery}.get("run") !== ${JSON.stringify(recorded.id)} &&
    document.querySelector("#run")?.dataset.recipe === ${JSON.stringify(atomRecipe)}`);

  await go("neutral-atoms", "/device?" + new URLSearchParams({ recipe: atomRecipe }), "Device");
  await openSwitcher();
  await until(() => evaluate(`(() => {
    const option = [...document.querySelectorAll(${JSON.stringify(switcher + " a")})]
      .find(link => new URL(link.href).searchParams.get("workspace") === ${JSON.stringify(saved)});
    if (!option?.getClientRects().length) return false;
    option.click();
    return true;
  })()`), "switch to the saved browser project from Device");
  await waitView(saved, "Device", hasNoPriorSelection);
  console.log("Chrome retained Compiler, Device, Calibration, and Run across workspace switches and loaded the selected workspace's own defaults.");
}

export async function smokeBrowserWorkspaceEntry({ url, openWorkspace, navigate, rpc, evaluate, until, clickButton, downloadDirectory }) {
  const name = "Workspace roundtrip";
  const file = { path: "routines/example.mlir", text: "module {}\n" };
  const project = await rpc("create_browser_workspace", { mode: "folder", name, files: [file] });
  const picker = new URL(url);
  picker.searchParams.set("workspace", "");
  picker.hash = "/";
  await openWorkspace(picker.href);
  await until(() => evaluate('Boolean(document.querySelector(\'button[aria-label="Open workspace: Transmons"]\'))'),
    "starter workspaces in the browser picker");
  const before = await rpc("list_workspaces");
  await clickButton("Create workspace");
  await until(() => evaluate(`[...document.querySelectorAll("h3")]
    .some(heading => heading.textContent === "Under construction" && heading.getClientRects().length)`),
  "the browser project construction notice");
  assert.deepEqual(await rpc("list_workspaces"), before, "The construction notice must leave saved projects alone");

  const savedLink = `[...document.querySelectorAll("a")].find(link => link.textContent === ${JSON.stringify(name)})`;
  const href = await evaluate(`${savedLink}?.href`);
  assert.equal(new URL(href).searchParams.get("workspace"), project.id);
  assert.equal(new URL(href).hash, "#/", "The launcher opens a saved workspace in Compiler");
  await openWorkspace(href);
  await until(async () => (await rpc("workspace")).name === name, "the saved browser project");
  assert.equal((await rpc("read_file", { path: file.path })).text, file.text);

  await openWorkspace(picker.href);
  await clickButton("Download workspace");
  const filename = "workspace-roundtrip.pulse-workspace.json";
  const download = await until(async () => {
    try { return await readFile(join(downloadDirectory, filename), "utf8"); }
    catch (error) {
      if (error.code === "ENOENT") return false;
      throw error;
    }
  }, "the downloaded workspace bundle");
  const bundle = JSON.parse(download);
  assert.equal(bundle.name, name);
  assert.deepEqual(bundle.files, [{ ...file, revision: digest(file.text) }]);

  await until(() => evaluate(`(() => {
    const disclosure = [...document.querySelectorAll("summary")]
      .find(summary => summary.textContent === "Import an existing workspace");
    if (!disclosure) return false;
    disclosure.click();
    const input = disclosure.parentElement.querySelector("input[type=file]");
    const transfer = new DataTransfer();
    transfer.items.add(new File([${JSON.stringify(download)}], ${JSON.stringify(filename)}, { type: "application/json" }));
    input.files = transfer.files;
    input.dispatchEvent(new Event("change", { bubbles: true }));
    return true;
  })()`), "the workspace import disclosure");
  await clickButton("Import workspace");
  const imported = await until(() => evaluate(`(() => {
    const id = new URLSearchParams(location.search).get("workspace");
    return id?.startsWith("project-") && id;
  })()`), "the imported browser project");
  assert.notEqual(imported, project.id);
  assert.equal((await rpc("read_file", { path: file.path })).text, file.text);
  await smokeWorkspaceSwitches({ url, navigate, rpc, evaluate, until }, imported, project.id);
  console.log("Chrome verified the browser project construction notice, starter access, and saved project open, download, and import.");
}
