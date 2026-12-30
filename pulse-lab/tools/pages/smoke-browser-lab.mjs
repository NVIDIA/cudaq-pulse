// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { once } from "node:events";
import { createServer } from "node:http";
import { createReadStream } from "node:fs";
import { mkdtemp, readdir, readFile, rm, stat } from "node:fs/promises";
import { tmpdir } from "node:os";
import { extname, join, resolve, sep } from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import { smokeBrowserWorkspaceEntry, smokeCompilerLayout, smokeSourceInputs } from "./smoke-browser-source-inputs.mjs";
import { smokePhoneLayout } from "./smoke-browser-phone.mjs";
import { smokeBrowserTour } from "./smoke-browser-tour.mjs";
import { smokePythonScript } from "./smoke-browser-python-script.mjs";
import { smokePythonFlux } from "./smoke-browser-python-flux.mjs";
import { smokePythonEnvelopes } from "./smoke-browser-python-envelopes.mjs";
import { smokePythonFeedback } from "./smoke-browser-python-feedback.mjs";
import { smokePythonJointReadout } from "./smoke-browser-python-joint-readout.mjs";

const options = ["--require-provenance", "--require-python"];
assert(process.argv[2] && process.argv.slice(3).every(arg => options.includes(arg)),
  `Usage: node smoke-browser-lab.mjs <packaged lab directory> ${options.map(arg => `[${arg}]`).join(" ")}`);
const requireProvenance = process.argv.includes("--require-provenance");
const root = resolve(process.argv[2]);
const release = JSON.parse(await readFile(join(root, "release.json"), "utf8"));
const { base } = release;
assert.equal(release.format, "cudaq-pulse.lab.browser/1");
assert.match(base, /^\/(?:[A-Za-z0-9_-]+\/)*$/);
const sha256 = value => createHash("sha256").update(value).digest("hex");
const fixture = JSON.parse(await readFile(new URL("./native-edited-chevron.json", import.meta.url), "utf8"));
assert.equal(fixture.format, "cudaq-pulse.lab.native-chevron/1");
const buildScript = await readFile(new URL("./build-browser-engine.sh", import.meta.url), "utf8");
const revision = buildScript.match(/^pulse_revision=([0-9a-f]{40})$/m)[1];
assert.equal(fixture.provenance.cudaq_pulse_revision, revision);
if (requireProvenance || release.engine_source) {
  assert(release.engine_source, "The packaged engine is missing its source provenance");
  const { engine, ...provenance } = JSON.parse(await readFile(join(root, "engine", "engine-source.json"), "utf8"));
  assert.equal(provenance.format, "cudaq-pulse.lab.browser-engine/2");
  assert.equal(provenance.core_revision, revision);
  assert.equal(provenance.sdk_build_sha256, buildScript.match(/^sdk_build_sha256=([0-9a-f]{64})$/m)[1]);
  assert.equal(provenance.abi, Number(buildScript.match(/^pulse_abi=(\d+)$/m)[1]));
  assert.deepEqual(provenance, release.engine_source);
  assert.deepEqual(engine, release.engine);
}
for (const name of ["pulse_engine.mjs", "pulse_engine.wasm"]) {
  const contents = await readFile(join(root, "engine", name));
  assert.equal(sha256(contents), release.engine[name], name);
}
for (const name of ["LICENSE", "NOTICE", "THIRD_PARTY_NOTICES"]) {
  assert((await readFile(join(root, "licenses", "cudaq-pulse-c", name))).length > 0, name);
}
const pythonAssets = ["pulse-frontend.tar.gz", "pyodide-lock.json", "pyodide.asm.js", "pyodide.asm.wasm", "pyodide.mjs", "python_stdlib.zip"];
const python = release.python;
if (process.argv.includes("--require-python")) assert(python, "The packaged Lab is missing its optional Python runtime");
if (python) {
  assert.equal(python.format, "cudaq-pulse.lab.browser-python/1");
  assert.equal(python.core_revision, revision);
  assert.deepEqual(Object.keys(python.assets).sort(), pythonAssets);
  for (const name of pythonAssets) {
    assert.equal(sha256(await readFile(join(root, "engine", "python", name))), python.assets[name], name);
  }
  for (const name of ["PYODIDE-LICENSE", "CPYTHON-LICENSE", "EMSCRIPTEN-LICENSE", "cudaq-pulse/LICENSE", "cudaq-pulse/NOTICE"]) {
    assert.equal(sha256(await readFile(join(root, "licenses", "browser-python", name))), python.notices[name].sha256, name);
  }
} else {
  assert(!(await readdir(join(root, "engine"))).includes("python"), "Default packaging includes browser Python assets");
  assert(!(await readdir(join(root, "assets"))).some(name => /BrowserPythonCompile|pythonCapture\.worker|pythonRun\.worker/.test(name)),
    "Default packaging includes the browser Python capture code");
}

const served = new Set();
const requests = [];
const mime = new Map([
  [".html", "text/html"], [".mjs", "text/javascript"], [".js", "text/javascript"],
  [".wasm", "application/wasm"], [".css", "text/css"], [".json", "application/json"],
  [".svg", "image/svg+xml"], [".woff2", "font/woff2"],
]);
const server = createServer(async (request, response) => {
  try {
    const path = new URL(request.url, "http://127.0.0.1").pathname;
    requests.push({ method: request.method, path });
    if (request.method !== "GET" || !path.startsWith(base)) throw new Error("No resource");
    const file = resolve(root, decodeURIComponent(path.slice(base.length)) || "index.html");
    if (!file.startsWith(root + sep)) throw new Error("No resource");
    const info = await stat(file);
    if (!info.isFile()) throw new Error("No resource");
    served.add(path);
    response.writeHead(200, { "Content-Type": mime.get(extname(file)) ?? "application/octet-stream", "Content-Length": info.size });
    const stream = createReadStream(file);
    response.on("close", () => stream.destroy());
    stream.on("error", error => response.destroy(error)).pipe(response);
  } catch {
    response.writeHead(404).end();
  }
});
server.listen(0, "127.0.0.1");
await once(server, "listening");
const url = `http://127.0.0.1:${server.address().port}${base}#/run?recipe=experiments%2Fbrowser-chevron.lab.json`;

const profile = await mkdtemp(join(tmpdir(), "pulse-pages-chrome-"));
const chromePath = process.env.CHROME_BIN ?? (process.platform === "darwin"
  ? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" : "google-chrome");
const chrome = spawn(chromePath, [
  "--headless", "--disable-background-networking", "--disable-dev-shm-usage", "--disable-gpu",
  "--no-first-run", "--no-default-browser-check", "--remote-debugging-pipe",
  "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1",
  ...(process.platform === "linux" && process.env.CI ? ["--no-sandbox"] : []),
  `--user-data-dir=${profile}`, "about:blank",
], { stdio: ["ignore", "ignore", "pipe", "pipe", "pipe"] });

const pending = new Map();
const exceptions = new Map();
let failure;
let stderr = "";
let fragments = "";
let sequence = 0;
chrome.stderr.setEncoding("utf8").on("data", data => { stderr = (stderr + data).slice(-3000); });
chrome.on("error", error => {
  failure = error;
  for (const handler of pending.values()) handler({ error });
});
chrome.stdio[4].setEncoding("utf8").on("data", data => {
  fragments += data;
  const messages = fragments.split("\0");
  fragments = messages.pop();
  for (const line of messages) {
    const message = JSON.parse(line);
    if (message.method === "Runtime.exceptionThrown") {
      const { exceptionId, exception, text } = message.params.exceptionDetails;
      exceptions.set(`${message.sessionId}:${exceptionId}`, exception?.description ?? text);
    } else if (message.method === "Runtime.exceptionRevoked") {
      // Chrome revokes a reported rejection when the application handles it asynchronously.
      exceptions.delete(`${message.sessionId}:${message.params.exceptionId}`);
    }
    pending.get(message.id)?.(message);
  }
});

function cdp(method, params = {}, sessionId) {
  const id = ++sequence;
  const timeout = method === "Target.createTarget" ? 45_000 : 10_000;
  return new Promise((resolve, reject) => {
    if (failure) return reject(failure);
    const timer = setTimeout(() => {
      pending.delete(id);
      reject(new Error(`${method} timed out`));
    }, timeout);
    pending.set(id, message => {
      clearTimeout(timer);
      pending.delete(id);
      if (message.error) reject(new Error(`${method}: ${message.error.message}`));
      else resolve(message.result);
    });
    chrome.stdio[3].write(JSON.stringify({ id, method, params, sessionId }) + "\0");
  });
}

async function until(callback, label, timeout = 18_000) {
  const deadline = Date.now() + timeout;
  while (Date.now() < deadline) {
    try {
      const value = await callback();
      if (value) return value;
    } catch (error) {
      // Navigation can retire the previous document between CDP calls.
      if (!/^Runtime\.evaluate: (Inspected target navigated or closed|Cannot find context with specified id|Execution context was destroyed)/.test(error.message)) {
        throw new Error(`While waiting for ${label}: ${error.message}`, { cause: error });
      }
    }
    await delay(80);
  }
  throw new Error(`Timed out waiting for ${label}`);
}

const recentJob = (recipe, workspace = "", index = 0, action = "run", allPoints = false, revision = "") => `new Promise((resolve, reject) => {
  const request = indexedDB.open("cudaq-pulse-lab", 1);
  request.onerror = () => reject(request.error);
  request.onsuccess = () => {
    const db = request.result;
    const prefix = location.pathname + ${JSON.stringify("\0" + (workspace ? workspace + "\0" : "") + "job/")};
    const jobs = db.transaction("documents").objectStore("documents").getAll(IDBKeyRange.bound(prefix, prefix + "\\uffff"));
    jobs.onerror = () => { db.close(); reject(jobs.error); };
    jobs.onsuccess = () => {
      db.close();
      const job = jobs.result.find(item => item.status.recipe_path === ${JSON.stringify(recipe)} &&
        item.status.action === ${JSON.stringify(action)} &&
        (!${JSON.stringify(revision)} || item.source.revision === ${JSON.stringify(revision)}));
      const midpoint = job?.results[${index}];
      resolve(job && { status: job.status, points: job.results.length,
        parity: ${allPoints} ? job.results.map(row => ({
          point: row.point, population: row.metrics?.population, scheduled_mlir: row.artifacts.scheduled_mlir,
        })) : undefined,
        midpoint: midpoint && { point: midpoint.point, population: midpoint.metrics?.population,
          duration_ns: midpoint.schedule.duration_ns, motion_events: midpoint.schedule.motion_events,
          pulse_mlir: midpoint.artifacts.scheduled_mlir,
          metrics: midpoint.metrics, branch_count: midpoint.branch_count,
          records: midpoint.artifacts.shot_records && JSON.parse(midpoint.artifacts.shot_records).records.length },
        realizedDurations: job.results.map(row => row.metrics?.simulated_duration_ns) });
    };
  };
})`;

async function openPage() {
  const { targetId } = await cdp("Target.createTarget", { url: "about:blank" });
  const { sessionId } = await cdp("Target.attachToTarget", { targetId, flatten: true });
  await cdp("Runtime.enable", {}, sessionId);
  await cdp("Page.enable", {}, sessionId);
  await cdp("Emulation.setDeviceMetricsOverride", {
    width: 1440, height: 960, deviceScaleFactor: 1, mobile: false,
  }, sessionId);
  return { targetId, sessionId };
}

try {
  let tab = await openPage();
  const page = (method, params) => cdp(method, params, tab.sessionId);
  const evaluate = async expression => {
    const { result, exceptionDetails } = await page("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true });
    if (exceptionDetails) throw new Error(exceptionDetails.exception?.description ?? exceptionDetails.text);
    return result.value;
  };
  // Each caller waits for its own readiness condition. Schedule navigation
  // after the CDP reply so the old document cannot retire the command mid-call.
  const navigate = target => evaluate(`setTimeout(() => location.assign(${JSON.stringify(target)}), 0)`);
  const openWorkspace = async (target, initialize) => {
    const { success } = await cdp("Target.closeTarget", { targetId: tab.targetId });
    assert(success, "Chrome could not close the previous workspace");
    tab = await openPage();
    if (initialize) await page("Page.addScriptToEvaluateOnNewDocument", { source: initialize });
    const result = await page("Page.navigate", { url: target });
    assert(!result.errorText, result.errorText);
  };
  const clickButton = label => until(() => evaluate(`(() => {
    const button = [...document.querySelectorAll("button")].find(el => el.textContent.trim() === ${JSON.stringify(label)} && !el.disabled && el.getClientRects().length);
    if (!button) return false;
    button.click();
    return true;
  })()`), `the ${label} button`);
  const showWorkspaceFiles = () => until(() => evaluate(`(() => {
    if (document.querySelector("#compiler-workspace-files")?.getClientRects().length) return true;
    const buttons = [...document.querySelectorAll(".pulse-compiler button")];
    buttons.find(button => button.getClientRects().length && (button.textContent.trim() === "Show workspace files" ||
      button.getAttribute("aria-controls") === "compiler-workspace-files"))?.click();
    return false;
  })()`), "the workspace files pane");
  const startRun = () => clickButton("Run experiment");
  const noProgramPanels = `!document.querySelector('#recorded-run :is(#pulse-timeline, #program, #board, #registers, #instructions)') &&
    ![...document.querySelectorAll('#recorded-run h2, #recorded-run h3')].some(node => node.textContent.trim() === "Recorded runs")`;

  const waitRun = (query, label) => until(async () => {
    const latest = await evaluate(query);
    if (latest?.status.status === "failed") throw new Error(latest.status.error);
    return latest?.status.status === "succeeded" && latest;
  }, label, 65_000);

  const rawRecipe = await readFile(join(root, "starter", "experiments", "browser-chevron.lab.json"), "utf8");
  const sharedRecipe = JSON.parse(rawRecipe);
  assert.equal(sha256(rawRecipe), fixture.provenance.starter_recipe_sha256);
  const sharedSource = await readFile(join(root, "starter", sharedRecipe.routine.source), "utf8");
  assert.equal(sha256(sharedSource), fixture.provenance.starter_source_sha256);
  // The Rabi recipe declares its numeric simulator settings. Its large optional
  // target document is unnecessary for a portable MLIR share link.
  delete sharedRecipe.routine.options.target_profile;
  const payload = JSON.stringify({ format: "cudaq-pulse.lab.experiment/1", recipe: sharedRecipe, source: sharedSource });
  assert(Buffer.byteLength(payload) <= 6000, "The Rabi fixture fits in a share link");
  const sharedId = sha256(payload).slice(0, 16);
  const recipePath = `experiments/shared-${sharedId}.lab.json`;
  const sourcePath = `routines/shared-${sharedId}.mlir`;
  const shared = new URL(url);
  shared.hash = "/run?" + new URLSearchParams({ share: Buffer.from(payload).toString("base64url") });
  // This is the first navigation in the fresh Chrome profile.
  await page("Page.navigate", { url: shared.href });
  await until(() => evaluate(`document.querySelector("#run")?.dataset.recipe === ${JSON.stringify(recipePath)}`),
    "the shared Rabi experiment imported by URL");
  const editor = new URL(url);
  editor.hash = "/?" + new URLSearchParams({ recipe: recipePath, source: sourcePath });
  await navigate(editor.href);
  const sourceEditor = '.pulse-compiler-source [aria-label="Pulse source editor"]';
  await until(() => evaluate(`Boolean(document.querySelector(${JSON.stringify(sourceEditor)}))`), "the shared Pulse source editor");
  const autoCompile = 'input[aria-label="Auto compile"]';
  assert.equal(await evaluate(`document.querySelector(${JSON.stringify(autoCompile)})?.checked`), true,
    "Auto compile starts enabled in a fresh browser");
  await until(() => evaluate(`[...document.querySelectorAll('#compiler-output [role="status"]')].some(status => status.textContent === "Compiled")`),
    "the initial automatic compilation");
  const sourcePane = ".pulse-compiler-source";
  const outputPane = "#compiler-output";
  function compilerEditor(pane) {
    const root = document.querySelector(`${pane} .monaco-editor`);
    for (let node = root; node; node = node.parentElement) {
      const key = Object.keys(node).find(name => name.startsWith("__reactFiber$"));
      for (let fiber = key && node[key]; fiber; fiber = fiber.return) {
        for (let hook = fiber.memoizedState; hook && typeof hook === "object"; hook = hook.next) {
          const editor = hook.memoizedState?.current;
          if (editor?.getDomNode?.() === root) return editor;
        }
      }
    }
  }
  const withCodeLine = (pane, pattern, check) => evaluate(`(() => {
    const editor = (${compilerEditor})(${JSON.stringify(pane)});
    const model = editor?.getModel();
    if (!model) return false;
    const pattern = new RegExp(${JSON.stringify(pattern.source)}, ${JSON.stringify(pattern.flags)});
    const lines = model.getLinesContent();
    const index = lines.findIndex(text => pattern.test(text));
    if (index < 0) return false;
    return (${check})(editor, model, index + 1);
  })()`);
  const codePointer = (pane, pattern) => until(() => withCodeLine(pane, pattern, (editor, model, lineNumber) => {
    const column = model.getLineFirstNonWhitespaceColumn(lineNumber) || 1;
    const pos = editor.getScrolledVisiblePosition({ lineNumber, column });
    if (!pos) return false;
    const bounds = editor.getDomNode().getBoundingClientRect();
    const x = bounds.left + pos.left + 1, y = bounds.top + pos.top + pos.height / 2;
    if (editor.getTargetAtClientPoint(x, y)?.position?.lineNumber === lineNumber) return { x, y };
    editor.revealLineInCenterIfOutsideViewport(lineNumber);
    return false;
  }), `the ${pattern} line in ${pane}`);
  const pointer = (target, label) => until(() => evaluate(`(() => {
    const node = ${target};
    if (!node) return false;
    const rect = node.getBoundingClientRect();
    const x = rect.left + Math.min(40, rect.width / 2), y = rect.top + rect.height / 2;
    return node.contains(document.elementFromPoint(x, y)) && { x, y };
  })()`), label);
  const movePointer = point => page("Input.dispatchMouseEvent", { type: "mouseMoved", ...point });
  const leavePanes = () => movePointer({ x: 5, y: 5 });
  async function clickPointer(point) {
    await movePointer(point);
    await page("Input.dispatchMouseEvent", { type: "mousePressed", button: "left", buttons: 1, clickCount: 1, ...point });
    await page("Input.dispatchMouseEvent", { type: "mouseReleased", button: "left", buttons: 0, clickCount: 1, ...point });
  }
  const linkedCodeLine = (pane, pattern, decoration = "pulse-code-link") => until(() => withCodeLine(pane, pattern,
    `(editor, model, lineNumber) => {
      const decoration = ${JSON.stringify(decoration)};
      const markers = model.getAllDecorations().filter(marker => marker.options.className === decoration);
      return Boolean(editor.getDomNode().querySelector("." + decoration)) && markers.length > 0 &&
        markers.every(marker => marker.range.startLineNumber === lineNumber && marker.range.endLineNumber === lineNumber);
    }`), `the matching ${pattern} line in ${pane}`);
  async function hoverCodeLink(source, output) {
    for (const [from, fromLine, to, toLine] of [[sourcePane, source, outputPane, output], [outputPane, output, sourcePane, source]]) {
      const origin = await codePointer(from, fromLine);
      await movePointer(origin);
      await linkedCodeLine(to, toLine);
      await leavePanes();
    }
  }
  await hoverCodeLink(/\bpulse\.drive\b/, /\bpulse\.drive\b/);
  assert.deepEqual(await evaluate(`(${JSON.stringify([sourcePane, outputPane])}).map(pane => {
    const { wordWrap, wordWrapColumn, wrappingIndent } = (${compilerEditor})(pane).getRawOptions();
    return [wordWrap, wordWrapColumn, wrappingIndent];
  })`), [["bounded", 81, "same"], ["bounded", 81, "same"]]);
  assert.equal(await evaluate(`Boolean(document.querySelector('#compiler-output select option[value="schedule"]'))`), false);
  await clickButton("Code links");
  await movePointer(await codePointer(sourcePane, /\bpulse\.drive\b/));
  assert.equal(await evaluate(`document.querySelector('#compiler-output button.compiler-code-links').getAttribute('aria-pressed')`), "false");
  assert.equal(await evaluate(`Boolean(document.querySelector('.pulse-compiler :is(.pulse-code-link, .pulse-source-mapped-line)'))`), false);
  await leavePanes();
  await clickButton("Code links");
  await hoverCodeLink(/\bpulse\.drive\b/, /\bpulse\.drive\b/);
  console.log("Chrome verified automatic compilation, 81-column soft wrapping, and code highlighting in both directions.");
  await evaluate(`document.querySelector(${JSON.stringify(autoCompile)}).click()`);
  const sidebarGrip = '[aria-label="Resize workspace files"]';
  const sidebarWidth = () => evaluate('document.querySelector("#compiler-workspace-files")?.getBoundingClientRect().width');
  const initialSidebarWidth = await sidebarWidth();
  const grip = await evaluate(`(() => {
    const handle = document.querySelector(${JSON.stringify(sidebarGrip)});
    const rect = handle.getBoundingClientRect();
    return { x: rect.left + rect.width / 2, y: rect.top + 10 };
  })()`);
  await page("Input.dispatchMouseEvent", { type: "mousePressed", button: "left", buttons: 1, clickCount: 1, ...grip });
  await page("Input.dispatchMouseEvent", { type: "mouseMoved", button: "left", buttons: 1, x: grip.x + 64, y: grip.y });
  await page("Input.dispatchMouseEvent", { type: "mouseReleased", button: "left", buttons: 0, clickCount: 1, x: grip.x + 64, y: grip.y });
  await until(async () => await sidebarWidth() === initialSidebarWidth + 64, "the workspace sidebar responds to dragging");
  await evaluate("window.pulseSidebarBeforeReload = true");
  await page("Page.reload");
  await until(() => evaluate(`!window.pulseSidebarBeforeReload &&
    document.querySelector("#compiler-workspace-files")?.getBoundingClientRect().width === ${initialSidebarWidth + 64}`),
  "the workspace sidebar width survives reload");
  await evaluate(`document.querySelector(${JSON.stringify(sidebarGrip)}).dispatchEvent(
    new KeyboardEvent("keydown", { key: "Home", bubbles: true }))`);
  await until(async () => await sidebarWidth() === 160, "the workspace sidebar keyboard resize");
  await page("Emulation.setDeviceMetricsOverride", { width: 390, height: 840, deviceScaleFactor: 1, mobile: false });
  await until(() => evaluate(`(() => {
    const files = document.querySelector('[aria-label="Compiler workspace view"] [aria-controls="compiler-workspace-files"]');
    if (!files) return false;
    files.click();
    return true;
  })()`), "the compact workspace file picker");
  await until(() => evaluate(`innerWidth === 390 && document.documentElement.scrollWidth <= document.documentElement.clientWidth &&
    !document.querySelector(${JSON.stringify(sidebarGrip)})?.getClientRects().length &&
    document.querySelector("#compiler-workspace-files")?.getBoundingClientRect().width > 300`),
  "the workspace files use a full-width pane on a narrow screen");
  await page("Emulation.setDeviceMetricsOverride", { width: 1440, height: 960, deviceScaleFactor: 1, mobile: false });
  await until(() => evaluate(`Boolean(document.querySelector(${JSON.stringify(sidebarGrip)})?.getClientRects().length)`),
    "the workspace resize handle after restoring the desktop viewport");
  await evaluate(`document.querySelector(${JSON.stringify(sidebarGrip)}).dispatchEvent(
    new MouseEvent("dblclick", { bubbles: true }))`);
  await until(async () => await sidebarWidth() === initialSidebarWidth, "the workspace sidebar restores its default width");
  await until(() => evaluate(`Boolean(document.querySelector(${JSON.stringify(sourceEditor)}))`), "the restored Pulse source editor");
  assert.equal(await evaluate(`document.querySelector(${JSON.stringify(autoCompile)})?.checked`), false,
    "the explicit Auto compile preference survives reload");
  let edited = sharedSource;
  for (const edit of fixture.edits) {
    assert(edited.includes(edit.from), `Missing edited source input ${edit.from}`);
    edited = edited.replace(edit.from, edit.to);
  }
  assert.notEqual(edited, sharedSource);
  await evaluate(`document.querySelector(${JSON.stringify(sourceEditor)}).focus()`);
  const modifiers = await evaluate('navigator.platform.startsWith("Mac") ? 4 : 2');
  for (const type of ["keyDown", "keyUp"]) {
    await page("Input.dispatchKeyEvent", { type, key: "a", code: "KeyA", modifiers, windowsVirtualKeyCode: 65 });
  }
  await page("Input.insertText", { text: edited });
  await clickButton("Save");
  const workspaceModule = (await readdir(join(root, "assets"))).find(name => /^workspace-.*\.js$/.test(name));
  assert(workspaceModule, "Missing browser workspace module");
  const workspaceImport = JSON.stringify(base + "assets/" + workspaceModule);
  const rpc = (method, params = {}) => evaluate(`(async () => {
    const { browserRpc } = await import(${workspaceImport});
    return browserRpc(${JSON.stringify(method)}, ${JSON.stringify(params)});
  })()`);
  const normalizedSource = text => text.replace(/\s+/g, " ").trim();
  const editedSource = await until(async () => {
    const saved = await evaluate(`(async () => {
      const { browserRpc } = await import(${workspaceImport});
      return browserRpc("read_file", { path: ${JSON.stringify(sourcePath)} });
    })()`);
    return normalizedSource(saved.text) === normalizedSource(edited) && saved;
  }, "the edited Rabi source saved by the editor");

  await clickButton("Compile");
  const editedCompile = await waitRun(recentJob(recipePath, "", 0, "compile", false, editedSource.revision), "the edited Rabi compilation");
  assert.equal(editedCompile.points, 1);
  assert.deepEqual(editedCompile.midpoint.point, fixture.points[0].point);
  assert.equal(sha256(editedCompile.midpoint.pulse_mlir.trim()), fixture.points[0].scheduled_mlir_sha256,
    "the complete edited compile differs from native Pulse MLIR at point 0");

  const editedRun = new URL(url);
  editedRun.hash = "/run?" + new URLSearchParams({ recipe: recipePath });
  await navigate(editedRun.href);
  await until(() => evaluate(`document.querySelector("#run")?.dataset.recipe === ${JSON.stringify(recipePath)}`), "the edited Rabi run recipe");
  await startRun();
  const parity = await waitRun(recentJob(recipePath, "", 0, "run", true), "the edited shared Rabi sweep");
  assert.equal(parity.parity.length, fixture.points.length);
  let maxPopulationError = 0;
  for (const [index, expected] of fixture.points.entries()) {
    const actual = parity.parity[index];
    assert.deepEqual(actual.point, expected.point, `point ${index} coordinates`);
    assert.equal(sha256(actual.scheduled_mlir.trim()), expected.scheduled_mlir_sha256,
      `point ${index} complete scheduled Pulse MLIR`);
    const error = Math.abs(actual.population - expected.population);
    assert(error < 1e-8, `point ${index} native population error ${error}`);
    maxPopulationError = Math.max(maxPopulationError, error);
  }
  console.log(`Chrome edited and compiled a shared Rabi and matched all ${parity.parity.length} native scheduled Pulse MLIR artifacts and populations (max error ${maxPopulationError}).`);

  await navigate(url);
  await until(() => evaluate(`document.querySelector("#run")?.dataset.recipe === "experiments/browser-chevron.lab.json"`),
    "the Browser CPU chevron recipe");
  const chevron = recentJob("experiments/browser-chevron.lab.json", "", 76);
  await startRun();
  const job = await waitRun(chevron, "the WebAssembly sweep");
  assert.equal(job.points, 153);
  assert.deepEqual(job.midpoint.point, { amplitude: 0.16, detuning_hz: 0 });
  assert.equal(job.midpoint.duration_ns, 32);
  assert(Math.abs(job.midpoint.population - 0.9728894835546423) < 1e-8, "chevron midpoint disagrees with the native reference");
  assert.match(job.midpoint.pulse_mlir, /schedule_state<timed>/);

  await page("Page.reload");
  await until(async () => (await evaluate(chevron))?.status?.id === job.status.id, "persisted run after reload");

  const cat = new URL(url);
  cat.searchParams.set("workspace", "cat-qubits");
  cat.hash = "/run?recipe=experiments%2Fstorage-checkpoints.lab.json";
  await navigate(cat.href);
  await until(() => evaluate(`document.querySelector("#run")?.dataset.recipe === "experiments/storage-checkpoints.lab.json"`),
    "the storage oscillator checkpoints");
  await startRun();
  const checkpoints = await waitRun(recentJob("experiments/storage-checkpoints.lab.json", "cat-qubits"), "WebAssembly Number and Parity");
  assert.equal(checkpoints.points, 1);
  const { metrics } = checkpoints.midpoint;
  for (const [name, value] of Object.entries({ vacuum_number: 0, vacuum_parity: 1,
    driven_number: 0.0625, driven_parity: Math.exp(-0.125), restored_number: 0, restored_parity: 1 })) {
    assert(Math.abs(metrics[name] - value) < 1e-8, `${name} (${metrics[name]}) disagrees with the oscillator reference (${value})`);
  }

  async function runTransmon(recipe, label) {
    const route = new URL(url);
    const path = `experiments/${recipe}.lab.json`;
    route.hash = "/run?" + new URLSearchParams({ recipe: path });
    await navigate(route.href);
    await until(() => evaluate(`document.querySelector("#run")?.dataset.recipe === ${JSON.stringify(path)}`), label);
    await startRun();
    return waitRun(recentJob(path), label);
  }

  const feedback = await runTransmon("browser-classical-reset", "seeded classical feedback");
  assert.equal(feedback.midpoint.branch_count, 9);
  assert.equal(feedback.midpoint.records, 64);
  assert(Math.abs(feedback.midpoint.population - 0.01386674928327) < 1e-8);
  const visualReset = await runTransmon("browser-visual-reset", "calibrated visual reset");
  assert.equal(visualReset.midpoint.duration_ns, 680);
  assert.equal(visualReset.midpoint.branch_count, 9);
  assert.equal(visualReset.midpoint.records, 64);
  assert(Math.abs(visualReset.midpoint.population - 0.998702086616831) < 1e-10);
  const wait = await runTransmon("browser-classical-wait", "allocated MLIR adaptive delay sweep");
  assert.equal(wait.points, 2);
  assert.deepEqual(wait.realizedDurations, [206.5, 218.5]);
  const visualWait = await runTransmon("browser-visual-wait", "visual adaptive delay sweep");
  assert.deepEqual(visualWait.realizedDurations, wait.realizedDurations);

  const lookupPath = "experiments/browser-lookup-delay.lab.json";
  const { recipe: lookupRecipe } = await rpc("read_recipe", { path: "experiments/browser-visual-wait.lab.json" });
  await rpc("create_recipe", { path: lookupPath, recipe: { ...lookupRecipe, name: "Mapped adaptive delays" } });
  const lookupEditor = new URL(url);
  lookupEditor.hash = "/?" + new URLSearchParams({ recipe: lookupPath });
  await navigate(lookupEditor.href);
  await clickButton("Edit experiment");
  await until(() => evaluate(`(() => {
    const summary = [...document.querySelectorAll("dialog[open] summary")]
      .find(item => item.textContent.trim() === "Classical handlers");
    if (!summary) return false;
    summary.parentElement.open = true;
    return true;
  })()`), "the classical reply editor");
  await evaluate(`[...document.querySelectorAll("dialog[open] label")]
    .find(label => label.textContent.includes("MLIR callable name")).querySelector("input").focus()`);
  await page("Input.insertText", { text: "provide_delay" });
  await clickButton("Add handler");
  await evaluate(`(() => {
    const select = [...document.querySelectorAll("dialog[open] label")]
      .find(label => label.textContent.includes("Response for provide_delay")).querySelector("select");
    select.value = "lookup";
    select.dispatchEvent(new Event("change", { bubbles: true }));
  })()`);
  await clickButton("Add reply for provide_delay");
  for (const [label, value] of [["Input 1", "4"], ["Reply 1", "16"], ["Input 2", "16"], ["Reply 2", "4"]]) {
    const selector = `dialog[open] input[aria-label="${label} for provide_delay"]`;
    await evaluate(`(() => {
      const input = document.querySelector(${JSON.stringify(selector)});
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set.call(input, ${JSON.stringify(value)});
      input.dispatchEvent(new Event("input", { bubbles: true }));
    })()`);
  }
  await clickButton("Save experiment");
  await until(async () => {
    const saved = await rpc("read_recipe", { path: lookupPath });
    return saved.recipe.routine.options.classical_handlers?.provide_delay?.kind === "lookup";
  }, "the saved typed reply table");
  const lookup = await runTransmon("browser-lookup-delay", "mapped adaptive delay sweep");
  assert.deepEqual(lookup.realizedDurations, [218.5, 206.5]);
  console.log("Chrome changed both realized wait durations using a typed classical reply table.");

  const motionSource = trips => `module attributes {pulse.moves, pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>, pulse.qudit_count = 1 : i64} {
    func.func @main() {
      %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
      %line = pulse.get_move_line {line = 0 : i64} : !pulse.move_line
      %ticks = arith.constant 40000 : i64
      %time = pulse.duration_from_int %ticks : (i64) -> !pulse.duration
      %start = arith.constant 0 : index
      %end = arith.constant ${trips} : index
      %step = arith.constant 1 : index
      %moved = scf.for %i = %start to %end step %step iter_args(%line_in = %line) -> (!pulse.move_line) {
        %line_out = pulse.move %line_in, %time, %q {from_sites = array<i64: 0>, to_sites = array<i64: 4>} : (!pulse.move_line, !pulse.duration, !pulse.qudit) -> !pulse.move_line
        scf.yield %line_out : !pulse.move_line
      }
      %d, %t = pulse.get_drive_line %q {frequency_hz = 0.0 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
      %synced, %ready = pulse.sync %moved, %d : !pulse.move_line, !pulse.drive_line -> !pulse.move_line, !pulse.drive_line
      %count = arith.constant 100 : i64
      %amp = arith.constant 0.01 : f64
      %phase = arith.constant 0.0 : f64
      %wave = pulse.square %count, %amp, %phase : i64, f64, f64 -> !pulse.waveform
      %played, %updated = pulse.drive %ready, %wave, %t : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      return
    }
  }`;
  const motionPath = "experiments/transport-proof.lab.json";
  const zeroTripPath = "experiments/transport-zero-trip.lab.json";
  const transportRecipe = (path, name) => ({
    name, target: "transport", axes: [],
    routine: { kind: "mlir", source: path, entry: "main",
      options: { place_qudits: false, clock_ghz: 1, carriers: [0], modes: [0], level_counts: [2], dt_ns: 1 } },
  });
  const motionRecipe = transportRecipe("routines/transport-proof.mlir", "Browser transport boundary");
  const zeroTripRecipe = transportRecipe("routines/transport-zero-trip.mlir", "Zero-trip transport loop");
  const submitTransport = (path, recipe, source, actions) => evaluate(`(async () => {
    const { browserRpc } = await import(${workspaceImport});
    await browserRpc("create_file", {path: ${JSON.stringify(recipe.routine.source)}, text: ${JSON.stringify(source)}});
    const saved = await browserRpc("create_recipe", {path: ${JSON.stringify(path)}, recipe: ${JSON.stringify(recipe)}});
    for (const action of ${JSON.stringify(actions)}) {
      await browserRpc("submit", {path: saved.path, revision: saved.revision, action});
    }
  })()`);
  await submitTransport(motionPath, motionRecipe, motionSource(1), ["compile", "run"]);
  const compiledMotion = await waitRun(recentJob(motionPath, "", 0, "compile"), "compiled motion schedule");
  assert.equal(compiledMotion.midpoint.duration_ns, 40100);
  assert.match(compiledMotion.midpoint.pulse_mlir, /pulse\.move/);
  assert.deepEqual(compiledMotion.midpoint.motion_events.map(event => ({
    channel: event.channel, start_ns: event.start_ns, duration_ns: event.duration_ns, moves: event.moves,
  })), [{ channel: "motion line 0", start_ns: 0, duration_ns: 40000, moves: [{ carrier: 0, from: 0, to: 4 }] }]);
  const motion = await until(async () => {
    const job = await evaluate(recentJob(motionPath));
    return job && job.status.status !== "running" && job;
  }, "the qudit transport simulation diagnostic");
  assert.equal(motion.status.status, "failed");
  assert.match(motion.status.error, /cannot evolve qudit motion/);

  const motionSnapshot = new URL(url);
  motionSnapshot.hash = "/?" + new URLSearchParams({ run: compiledMotion.status.id, source: motionRecipe.routine.source, point: "0" });
  await navigate(motionSnapshot.href);
  await until(() => evaluate(`document.querySelector('.pulse-compiler-source [aria-label="Open files"] span[title=${JSON.stringify(motionRecipe.routine.source)}]')
    ?.textContent.includes("· Recorded")`), "the captured motion source in Compiler");

  await submitTransport(zeroTripPath, zeroTripRecipe, motionSource(0), ["run"]);
  const zeroTrip = await waitRun(recentJob(zeroTripPath), "zero-trip move loop simulation");
  assert.equal(zeroTrip.midpoint.duration_ns, 100);
  assert.deepEqual(zeroTrip.midpoint.motion_events, []);
  assert(Number.isFinite(zeroTrip.midpoint.population));

  const visualMotionPath = "experiments/visual-transport-proof.lab.json";
  const visualMotionGraph = {
    version: 2, name: "visual_transport_proof",
    channels: [{ id: "motion", kind: "move", index: 0 }, { id: "drive", kind: "drive", carrier: 0 }],
    operations: [
      { id: "transfer", kind: "move", channel: "motion", duration_ns: 40000, moves: [{ carrier: 0, from: 0, to: 4 }] },
      { id: "align", kind: "sync", channels: ["motion", "drive"] },
      { id: "drive", kind: "square", channel: "drive", duration_ns: 100, amplitude: 0.01 },
    ],
  };
  const visualMotionRecipe = {
    name: "Visual transport schedule", target: "transport", axes: [],
    routine: { kind: "visual", source: "routines/visual-transport-proof.pulse.json", options: { language: "mlir", clock_ghz: 1 } },
  };
  await submitTransport(visualMotionPath, visualMotionRecipe, JSON.stringify(visualMotionGraph), ["compile", "run"]);
  const visualMotion = await waitRun(recentJob(visualMotionPath, "", 0, "compile"), "the authored visual motion schedule");
  assert.equal(visualMotion.midpoint.duration_ns, 40100);
  assert.deepEqual(visualMotion.midpoint.motion_events.map(event => ({
    channel: event.channel, start_ns: event.start_ns, duration_ns: event.duration_ns, moves: event.moves,
  })), [{ channel: "motion line 0", start_ns: 0, duration_ns: 40000, moves: [{ carrier: 0, from: 0, to: 4 }] }]);
  const rejectedVisualMotion = await until(async () => {
    const job = await evaluate(recentJob(visualMotionPath));
    return job && ["succeeded", "failed", "cancelled"].includes(job.status.status) && job;
  }, "the authored motion simulation diagnostic");
  assert.equal(rejectedVisualMotion.status.status, "failed");
  assert.match(rejectedVisualMotion.status.error, /cannot evolve qudit motion/);

  const resetRecipe = "experiments/browser-visual-reset.lab.json";
  const resetGraph = "routines/visual_active_reset.pulse.json";
  const compiler = new URL(url);
  compiler.hash = "/?" + new URLSearchParams({ recipe: resetRecipe, source: resetGraph });
  await navigate(compiler.href);
  const insideBuilder = expression => evaluate(`(() => {
    const frame = document.querySelector('iframe[title="Pulse Builder"]');
    const doc = frame?.contentDocument;
    if (!doc || frame.getAttribute("aria-busy") === "true") return false;
    const click = label => {
      const button = [...doc.querySelectorAll("button")].find(el => el.textContent.trim() === label);
      if (!button || button.disabled) return false;
      button.click();
      return true;
    };
    return (${expression});
  })()`);
  await until(() => insideBuilder(
    `doc.querySelector(".visual-toolbar p")?.textContent.includes(${JSON.stringify(resetGraph)}) &&
    doc.querySelector(".visual-code")?.textContent.includes("pulse.drag")`), "load the calibrated graph and its generated preview");
  assert(await insideBuilder('click("Preview source")'));
  let builderPreview;
  await until(async () => {
    builderPreview = await insideBuilder(`({
      generated: Boolean(doc.querySelector(".visual-output-disclosure[open] .visual-code")?.textContent.includes("pulse.drag")),
      toolbarTop: doc.querySelector(".visual-toolbar")?.getBoundingClientRect().top,
      status: doc.querySelector(".visual-feedback")?.textContent
    })`);
    return builderPreview.generated && builderPreview.toolbarTop >= 0;
  }, "show generated MLIR with the Builder toolbar visible").catch(error => {
    throw new Error(`${error.message} ${JSON.stringify(builderPreview)}`, { cause: error });
  });
  assert(await insideBuilder(`(doc.querySelector(".visual-output-disclosure > summary").click(), true)`));
  await until(() => insideBuilder(`Boolean(doc.querySelector(".visual-channel-strip")?.getClientRects().length)`), "return to the Builder sequence");
  await until(() => insideBuilder(`[...doc.querySelectorAll(".visual-toolbar button")].some(button =>
    button.textContent.trim() === "Preview source" && !button.disabled)`), "finish the first source preview");
  assert(await insideBuilder(`(() => {
    if (!click("Preview source")) return false;
    const disclosure = doc.querySelector(".visual-output-disclosure[open]");
    if (!disclosure) return false;
    disclosure.querySelector("summary").click();
    return !disclosure.open;
  })()`));
  await until(() => insideBuilder(`[...doc.querySelectorAll(".visual-toolbar button")].some(button =>
    button.textContent.trim() === "Preview source" && !button.disabled)`), "finish the source refresh after Back to sequence");
  assert(await insideBuilder(`!doc.querySelector(".visual-output-disclosure[open]") &&
    Boolean(doc.querySelector(".visual-channel-strip")?.getClientRects().length)`), "The completed preview reopened after Back to sequence");

  const measuredRecipe = "experiments/measured-drive.lab.json";
  const measuredSource = "routines/measured-drive.pulse.json";
  const measuredProfile = "devices/measured-drive.json";
  const measuredGraph = {
    version: 2, profile: "cudaq-pulse-0.35", name: "measured_drive",
    channels: [{ id: "q0", kind: "drive", carrier: 0 }, { id: "q1", kind: "drive", carrier: 1 }],
    operations: [
      { id: "fixed", kind: "gaussian_area", channel: "q0", mode: "duration", duration_ns: 28, area_rad: -1.7 },
      { id: "ceiling", kind: "gaussian_area", channel: "q0", mode: "ceiling", peak_ceiling: 0.29, area_rad: 2.7 },
      { id: "automatic", kind: "gaussian_area", channel: "q0", mode: "automatic", area_rad: 2.7 },
      { id: "neighbor", kind: "gaussian_area", channel: "q1", mode: "duration", duration_ns: 16, area_rad: 0.25 },
    ],
  };
  await rpc("create_file", { path: measuredSource, text: JSON.stringify(measuredGraph) });
  await rpc("create_file", { path: measuredProfile, text: JSON.stringify({
    format: "cudaq-pulse.system/1", name: "Measured transmon pair", clock_ghz: 2,
    model: { kind: "transmon" }, layout: [0, 1],
    qudits: [0, 1].map(index => ({ index, frequency_hz: 5e9, anharmonicity_hz: -2e8,
      drive: { kind: "drive", amplitude_scale_rad_per_ns: 1 } })),
  }) });
  await rpc("create_recipe", { path: measuredRecipe, recipe: {
    version: 1, name: "Measured drive calibration", target: "transmon-pair", shots: 1, axes: [],
    routine: { kind: "visual", source: measuredSource, options: { language: "mlir", target_profile: measuredProfile,
      area_drives: { 0: { peak_amplitude: 0.4 } }, modes: [0, 1], level_counts: [2, 2],
      drive_scale_rad_per_ns: [1, 1], drive_frequencies_hz: [5e9, 5e9] } },
  } });
  const measuredCalibration = new URL(url);
  measuredCalibration.hash = "/calibration?" + new URLSearchParams({ recipe: measuredRecipe, carrier: "0" });
  await page("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
  await navigate(measuredCalibration.href);
  await until(() => evaluate(`(() => {
    const summary = [...document.querySelectorAll("#calibration-database details summary")]
      .find(item => item.textContent.includes("Measured Rabi response"));
    if (!summary) return false;
    summary.click();
    return true;
  })()`), "the measured response editor");
  const measurement = [[0, 0], [0.1, 0.11], [0.24, 0.21], [0.53, 0.28], [0.7, 0.31]];
  await evaluate(`[...document.querySelectorAll("#calibration-database label")]
    .find(label => label.textContent.includes("Measured samples")).querySelector("textarea").focus()`);
  await page("Input.insertText", { text: measurement.map(pair => pair.join(", ")).join("\n") });
  await until(() => evaluate(`Boolean(document.querySelector("#calibration-database figure polyline") &&
    document.documentElement.scrollWidth <= window.innerWidth)`), "the measured response plot fitting the mobile Calibration page");
  await clickButton("Save curve to experiment");
  const measuredSaved = await until(async () => {
    const saved = await rpc("read_recipe", { path: measuredRecipe });
    return saved.recipe.routine.options.area_drives[0].response_curve && saved;
  }, "the saved measured calibration");
  assert.deepEqual(measuredSaved.recipe.routine.options.area_drives[0], { peak_amplitude: 0.4, response_curve: measurement });
  await rpc("submit", { path: measuredRecipe, revision: measuredSaved.revision, action: "run" });
  const measuredRun = await waitRun(recentJob(measuredRecipe), "the measured Gaussian simulation");
  const measuredArtifact = JSON.parse((await rpc("read_artifact", {
    id: measuredRun.status.id, index: 0, name: "controller",
  })).text);
  const driveCarrier = event => event.qudit ?? measuredArtifact.lines.find(row => row.line === event.line)?.qudit;
  const measuredDrives = measuredArtifact.events.filter(event => event.kind === "drive" && driveCarrier(event) === 0);
  // These envelopes were captured by tests.check_measured_gaussian_area at the engine revision.
  const pinnedPeaks = [-0.09227671446772484, 0.27692048915647727, 0.12584000294304748];
  assert.deepEqual(measuredDrives.map(event => event.duration_cycles), [56, 36, 67]);
  assert.deepEqual(measuredDrives.map(event => event.waveform.params.sigma), [14, 9, 16.75]);
  measuredDrives.forEach((event, index) => assert(Math.abs(event.waveform.params.amplitude - pinnedPeaks[index]) < 1e-13));
  const neighbor = measuredArtifact.events.find(event => event.kind === "drive" && driveCarrier(event) === 1);
  assert.equal(neighbor?.duration_cycles, 32, "q1 retains its profile-derived linear rate");
  assert(Number.isFinite(measuredRun.midpoint.population));
  await page("Emulation.setDeviceMetricsOverride", { width: 1440, height: 960, deviceScaleFactor: 1, mobile: false });
  console.log("Chrome saved a measured response and emitted the three SDK reference Gaussian envelopes alongside a profile-calibrated neighbor.");

  const compositionRecipe = "experiments/composed-rabi.lab.json";
  if (python) {
    await rpc("create_recipe", { path: compositionRecipe, recipe: { ...sharedRecipe, name: "Composed Rabi",
      routine: { ...sharedRecipe.routine, source: sourcePath }, axes: [], parameters: { amplitude: 0.16, detuning_hz: 0 } } });
  }
  const device = new URL(url);
  const deviceRecipe = python ? compositionRecipe : resetRecipe;
  device.hash = "/device?" + new URLSearchParams({ recipe: deviceRecipe });
  await navigate(device.href);
  const categoryNav = 'nav[aria-label="Device categories"]';
  const currentCategory = `document.querySelector(${JSON.stringify(categoryNav + ' a[aria-current="page"]')})?.textContent.trim()`;
  const shown = selector => `Boolean(document.querySelector(${JSON.stringify(selector)})?.getClientRects().length)`;
  const quantumShown = ["#device-quantum", "#target", "#topology", '[aria-label="Browser device setup"]']
    .map(shown).join(" && ");
  const controlShown = ["#device-control-system", "#resources", "#control-composition"].map(shown).join(" && ");
  const browserDeviceQuery = `new URLSearchParams(location.hash.split("?")[1]?.split("#")[0])`;
  const selectDeviceCategory = name => until(() => evaluate(`(() => {
    const option = [...document.querySelectorAll(${JSON.stringify(categoryNav + " :is(a, button)")})]
      .find(item => item.textContent.trim() === ${JSON.stringify(name)} && item.getClientRects().length);
    if (!option) return false;
    option.click();
    return true;
  })()`), `the Device category ${name}`);
  const sameRecipe = `${browserDeviceQuery}.get("recipe") === ${JSON.stringify(deviceRecipe)}`;
  const overview = `!${browserDeviceQuery}.has("category") && ${quantumShown} && ${controlShown} && ${sameRecipe}`;
  const sectionFocused = id => `(() => {
    const section = document.getElementById(${JSON.stringify(id)});
    if (!section?.contains(document.activeElement)) return false;
    const bounds = section.getBoundingClientRect();
    const headerBottom = document.querySelector(".pl-shell__head")?.getBoundingClientRect().bottom ?? 0;
    return bounds.bottom > headerBottom && bounds.top < innerHeight;
  })()`;
  await until(() => evaluate(overview), "both Device categories in the default overview");
  assert.deepEqual(await evaluate('[...document.querySelectorAll("#device-quantum, #device-control-system")]' +
    '.map(section => section.getAttribute("aria-label"))'), ["Quantum", "Control System"]);
  assert.deepEqual(await evaluate(`[...document.querySelectorAll(${JSON.stringify(categoryNav + " a")})]
    .filter(link => ["Quantum", "Control System"].includes(link.textContent.trim()))
    .map(link => [link.textContent.trim(), Boolean(link.querySelector("svg"))])`),
  [["Quantum", true], ["Control System", true]], "Device category choices show their icons in overview order");

  await selectDeviceCategory("Control System");
  await until(() => evaluate(`${currentCategory} === "Control System" && ${controlShown} &&
    ${browserDeviceQuery}.get("category") === "control-system" && ${sameRecipe}`),
  "the focused Control System category preserves the working experiment");
  assert(await evaluate(`!${shown("#target")} && !${shown("#topology")} &&
    !${shown('[aria-label="Browser device setup"]')}`), "Focused Control System hides the quantum profile, topology, and setup");

  await selectDeviceCategory("Quantum");
  await until(() => evaluate(`${currentCategory} === "Quantum" && ${quantumShown} &&
    ${browserDeviceQuery}.get("category") === "quantum" && ${sameRecipe}`),
  "the focused Quantum category preserves the working experiment");
  assert(await evaluate(`!${shown("#resources")} && !${shown("#control-composition")}`),
    "Focused Quantum hides control resources and composition");
  await selectDeviceCategory("Show both");
  await until(() => evaluate(overview), "restoring both Device categories preserves the working experiment");

  for (const [category, id, sectionIds] of [
    ["Quantum", "topology", ["target", "topology"]],
    ["Control System", "control-composition", ["control-composition", "resources"]],
  ]) {
    const trigger = `${categoryNav} button[aria-label="${category} sections"]`;
    const button = `document.querySelector(${JSON.stringify(trigger)})`;
    await until(() => evaluate(`Boolean(${button}?.getClientRects().length && ${button}.getAttribute("aria-expanded") === "false")`),
      `the collapsed ${category} section choices`);
    await until(() => evaluate(`new Promise(resolve => {
      ${button}.focus();
      requestAnimationFrame(() => resolve(document.activeElement === ${button}));
    })`), `keyboard focus on the ${category} disclosure`);
    const enter = { key: "Enter", code: "Enter", windowsVirtualKeyCode: 13 };
    await page("Input.dispatchKeyEvent", { type: "keyDown", ...enter, text: "\r" });
    await page("Input.dispatchKeyEvent", { type: "keyUp", ...enter });
    const options = `document.getElementById(${button}?.getAttribute("aria-controls"))`;
    await until(() => evaluate(`${button}?.getAttribute("aria-expanded") === "true" && Boolean(${options}?.getClientRects().length)`),
      `the open ${category} section choices`);
    assert.deepEqual(await evaluate(`[...${options}.querySelectorAll("a")].map(link => link.href.split("#").at(-1))`),
      sectionIds, `${category} lists its own sections in order`);
    await evaluate(`[...${options}.querySelectorAll("a")].find(link => link.href.endsWith(${JSON.stringify("#" + id)})).click()`);
    await until(() => evaluate(`location.hash.endsWith(${JSON.stringify("#" + id)}) && ${overview} &&
      ${button}?.getAttribute("aria-expanded") === "false" && ${sectionFocused(id)}`),
    `the ${category} dropdown scrolls to ${id} without changing the overview`);
  }
  await selectDeviceCategory("Quantum");
  await until(() => evaluate(`${browserDeviceQuery}.get("category") === "quantum" && ${sameRecipe}`),
    "the working Device is focused before reopening its primary tab");
  await evaluate(`[...document.querySelectorAll('nav[aria-label="Main navigation"] a')]
    .find(link => link.textContent.trim() === "Device").click()`);
  await until(() => evaluate(overview), "reselecting the Device tab shows both categories and keeps the working experiment");
  for (const id of ["resources", "adapters", "control-composition"]) {
    const legacy = new URL(device.href);
    legacy.hash += "#" + id;
    await navigate(legacy.href);
    const targetReady = id === "adapters" ? "true" : sectionFocused(id);
    await until(() => evaluate(`location.hash === ${JSON.stringify(legacy.hash)} && ${overview} && ${targetReady}`),
      `the legacy ${id} link preserves the Device overview`);
  }
  assert(!await evaluate(`[...document.querySelectorAll("#main-content label:has(> select) > span")]
    .some(label => label.textContent.trim() === "Experiment")`), "Device keeps the route's experiment without a picker");
  console.log("Chrome verified the Device overview, focused categories, section menus, recipe context, and legacy links.");
  const compose = label => evaluate(`(() => {
    const button = [...document.querySelectorAll("#control-composition button")]
      .find(item => item.textContent.trim() === ${JSON.stringify(label)} && !item.matches(":disabled") && item.getClientRects().length);
    if (!button) return false;
    button.click();
    return true;
  })()`);
  const electronicsStatus = text => evaluate(`[...document.querySelectorAll('#control-composition [role="status"]')]
    .some(item => item.textContent.includes(${JSON.stringify(text)}))`);
  await until(() => compose("Load single-qudit feedback example"), "load the single-qudit example in Control System");
  assert(await compose("Save composition"));
  const rackPath = "devices/one-carrier-feedback.electronics.json";
  await until(() => electronicsStatus(`Saved ${rackPath}`), "saved browser electronics composition");

  if (python) {
    assert(await compose("Derive control system"));
    const timing = 'pre[aria-label="Timing derivation"]';
    await until(async () => {
      const error = await evaluate(`document.querySelector('#control-composition [role="alert"]')?.textContent`);
      if (error) throw new Error(error);
      return evaluate(`document.querySelector(${JSON.stringify(timing)})?.textContent.includes("feedback 28 ns")`);
    }, "SDK-derived wiring timing");
    const mlir = await evaluate(`document.querySelector('#control-composition pre[aria-label="Pulse MLIR"]')?.textContent`);
    assert.match(mlir, /pulse\.control_system/);
    assert.match(mlir, /clock_period_fs = 500000/);
    const rack = await rpc("read_file", { path: rackPath });
    const recipe = await rpc("read_recipe", { path: compositionRecipe });
    await assert.rejects(rpc("attach_control_composition", {
      path: compositionRecipe, revision: recipe.revision, composition: rackPath, composition_revision: "stale",
    }), /saved composition changed/);
    assert(await compose("Attach to experiment"));
    await until(async () => {
      const error = await evaluate(`document.querySelector('#control-composition [role="alert"]')?.textContent`);
      if (error) throw new Error(error);
      return electronicsStatus("Attached to Composed Rabi");
    }, "attach the checked control system");

    const composedRun = new URL(url);
    composedRun.hash = "/run?" + new URLSearchParams({ recipe: compositionRecipe });
    await navigate(composedRun.href);
    await until(() => evaluate(`document.querySelector("#run")?.dataset.recipe === ${JSON.stringify(compositionRecipe)}`), "the composed Rabi recipe");
    await clickButton("Compile");
    const compiled = await waitRun(recentJob(compositionRecipe, "", 0, "compile"), "the composed Rabi compilation");
    assert.match(compiled.midpoint.pulse_mlir, /grid_cycles = 2/);
    await startRun();
    const performed = await waitRun(recentJob(compositionRecipe), "the composed Rabi simulation");
    assert.equal(performed.midpoint.pulse_mlir, compiled.midpoint.pulse_mlir);
    assert(Number.isFinite(performed.midpoint.population));
    const runId = performed.status.id;
    const snapshot = await rpc("read_snapshot_file", { id: runId, path: rackPath });
    assert.deepEqual(snapshot, rack);

    await clickButton("Share");
    const sharedRack = await until(() => evaluate(`document.querySelector('dialog[aria-label="Share experiment"] input[readonly]')?.value`),
      "a share link for the composed experiment");
    const sharedLocation = new URL(sharedRack);
    const sharedPayload = new URLSearchParams(sharedLocation.hash.split("?")[1]).get("share");
    const sharedBytes = Buffer.from(sharedPayload, "base64url");
    const sharedBundle = JSON.parse(sharedBytes);
    assert.equal(sharedBundle.electronics, rack.text);
    const importedPath = `experiments/shared-${sha256(sharedBytes).slice(0, 16)}.lab.json`;
    await clickButton("Close");
    await navigate(sharedLocation.href);
    await until(() => evaluate(`document.querySelector("#run")?.dataset.recipe === ${JSON.stringify(importedPath)}`),
      "the shared control system experiment imported by URL");
    const importedRecipe = await rpc("read_recipe", { path: importedPath });
    assert.notEqual(importedRecipe.recipe.routine.options.control_composition, rackPath);
    await startRun();
    const importedResult = await waitRun(recentJob(importedPath), "the shared control system simulation");
    assert.equal(importedResult.midpoint.pulse_mlir, performed.midpoint.pulse_mlir);
    assert.equal(importedResult.midpoint.population, performed.midpoint.population);

    const changedRack = JSON.parse(rack.text);
    changedRack.parts.find(part => part.id === "drive-dac").fields.grid_samples = 4;
    await rpc("write_file", { path: rackPath, revision: rack.revision, text: JSON.stringify(changedRack) });
    const previous = await rpc("get_run", { id: runId });
    const replay = await rpc("reproduce_run", { id: runId, input_revision: previous.input_revision });
    await until(async () => {
      const run = await rpc("get_run", { id: replay.id });
      if (run.status === "failed") throw new Error(run.error);
      return run.status === "succeeded";
    }, "replay from captured composition");
    assert.deepEqual(await rpc("read_snapshot_file", { id: replay.id, path: rackPath }), rack);
    assert.equal((await rpc("get_point", { id: replay.id, index: 0 })).metrics.population, performed.midpoint.population);
    assert.equal((await rpc("read_artifact", { id: replay.id, index: 0, name: "scheduled_mlir" })).text, performed.midpoint.pulse_mlir);
    console.log("Chrome derived and attached a control rack, compiled and simulated its schedule, shared it, and replayed its captured inputs after the rack changed.");

    const mixedGraphPath = "routines/mixed-rate-drives.pulse.json";
    const mixedGraph = { version: 2, name: "mixed_rate_drives", channels: [
      { id: "slow", kind: "drive", carrier: 0 }, { id: "fast", kind: "drive", carrier: 1 },
    ], operations: [
      { id: "slow_first", kind: "square", channel: "slow", duration_ns: 8, amplitude: 0.125 },
      { id: "fast_first", kind: "square", channel: "fast", duration_ns: 6, amplitude: 0.125 },
      { id: "join", kind: "sync", channels: ["slow", "fast"] },
      { id: "slow_second", kind: "square", channel: "slow", duration_ns: 8, amplitude: 0.125 },
      { id: "fast_second", kind: "square", channel: "fast", duration_ns: 6, amplitude: 0.125 },
    ] };
    await rpc("create_file", { path: mixedGraphPath, text: JSON.stringify(mixedGraph) });

    function rateRack(secondRate) {
      const parts = [{ id: "reference", kind: "Reference", fields: { ghz: 0.1 } }];
      const lines = [];
      [2, secondRate].forEach((rate, carrier) => {
        const sequencer = `sequencer-${carrier}`, dac = `dac-${carrier}`;
        const tones = `tones-${carrier}`, memory = `memory-${carrier}`, output = `output-${carrier}`;
        parts.push({ id: sequencer, kind: "Sequencer", fields: { clock_ghz: 1, reference: "reference" } },
          { id: dac, kind: "DAC", fields: { rate_ghz: rate, grid_samples: carrier ? (rate === 3 ? 9 : 3) : 4 } },
          { id: tones, kind: "Tones", fields: { count: 2 } }, { id: memory, kind: "Memory", fields: { samples: 2048 } },
          { id: output, kind: "Output", fields: { sequencer, dacs: [dac], tones, memory } });
        lines.push({ id: `drive-${carrier}`, kind: "drive", carrier, terminal: output, stages: [] });
      });
      return { version: 1, parts, lines, wires: [], measurements: [] };
    }

    for (const secondRate of [3, 1.5]) {
      const rack = rateRack(secondRate);
      const rackPath = `devices/rack-${secondRate}.electronics.json`;
      const savedRack = await rpc("create_file", { path: rackPath, text: JSON.stringify(rack) });
      const preview = await rpc("preview_control_composition", { document: rack });
      assert.deepEqual(preview.control_system.controllers.map(row => row.sample_rate_ghz), [2, secondRate]);
      const join = secondRate === 3 ? 12 : 8;
      const expectedPopulation = Math.sin(1) ** 2 * Math.sin(0.75) ** 2;
      let scheduled;
      for (const controller of secondRate === 3 ? [0, 1] : [1]) {
        const path = `experiments/rates-${secondRate}-controller-${controller}.lab.json`;
        const recipe = { name: `Rack ${secondRate} GHz · controller ${controller}`, target: "rate-rack", axes: [],
          routine: { kind: "visual", source: mixedGraphPath, options: { language: "mlir", clock_ghz: 1,
            modes: [0, 1], level_counts: [2, 2], drive_frequencies_hz: [5e9, 5e9], drive_scale_rad_per_ns: [1, 1],
            population_level: 3, dt_ns: 0.05, controller: { controller }, sample_rate_ghz: 7 } } };
        const saved = await rpc("create_recipe", { path, recipe });
        const attached = await rpc("attach_control_composition", { path, revision: saved.revision,
          composition: rackPath, composition_revision: savedRack.revision });
        if (secondRate === 3 && controller === 1) {
          const rackRoute = new URL(url);
          rackRoute.hash = "/device?" + new URLSearchParams({ recipe: path, category: "control-system" });
          await navigate(rackRoute.href);
          await until(() => compose("Open attached composition"), "open the mixed-rate rack in Device");
          await until(() => compose("Derive control system"), "derive the saved mixed-rate rack");
          await until(() => evaluate(`(() => {
            const rates = document.querySelector('[aria-label="Controller sample rates"]')?.textContent ?? "";
            const selection = [...document.querySelectorAll("#control-composition dt")]
              .find(item => item.textContent === "Controller export")?.nextElementSibling?.textContent;
            return rates.includes("2 GSa/s") && rates.includes("3 GSa/s") && selection === "Controller 1";
          })()`), "Device rates and saved export controller");
        }
        await rpc("submit", { path, revision: attached.revision, action: "run" });
        const run = await waitRun(recentJob(path), `the mixed-rate controller ${controller} simulation`);
        const point = await rpc("get_point", { id: run.status.id, index: 0 });
        const rows = point.schedule.events.filter(event => event.operation === "drive")
          .map(event => [event.qudit, event.start_cycles, event.duration_cycles]);
        assert.deepEqual(rows, [[0, 0, 8], [1, 0, 6], [0, join, 8], [1, join, 6]]);
        assert(Math.abs(point.metrics.population - expectedPopulation) < 1e-8);
        if (scheduled) assert.equal(run.midpoint.pulse_mlir, scheduled, "selection changes only the controller export");
        scheduled = run.midpoint.pulse_mlir;
        const exported = await rpc("read_artifact", { id: run.status.id, index: 0, name: "controller" });
        const program = JSON.parse(exported.text);
        assert.deepEqual(program.lines.map(row => row.qudit), [controller]);
        const drives = program.events.filter(event => event.kind === "drive");
        assert.equal(drives.length, 2);
        if (secondRate === 3) {
          assert.equal(program.sample_rate_ghz, controller === 0 ? 2 : 3);
          assert.deepEqual(drives.map(event => event.samples?.re.length), controller === 0 ? [16, 16] : [18, 18]);
        } else {
          assert.equal(program.sample_rate_ghz, null);
          assert(drives.every(event => event.samples === undefined));
          assert(point.diagnostics.some(item => /Controller 1.*whole multiple/.test(item.message)));
        }
        if (controller === 1) {
          const view = new URL(url);
          view.hash = "/run?" + new URLSearchParams({ recipe: path, run: run.status.id });
          await navigate(view.href);
          await until(() => evaluate(`document.querySelector('#envelopes select[aria-label="Recorded waveform envelope"]') &&
            document.querySelector("#envelopes")?.textContent.includes(${JSON.stringify(secondRate === 3 ? "3 GSa/s" : "Sample data is unavailable")}) &&
            ${noProgramPanels}`), "Run presents the waveform envelope for the selected controller");
        }
      }
    }
    console.log("Chrome derived mixed-rate electronics, simulated both carriers, and exported each controller at its own rate.");

    const serialGraphPath = "routines/shared-drive-serial.pulse.json";
    const [slowDrive, fastDrive] = mixedGraph.operations;
    const serialGraph = { ...mixedGraph, name: "shared_drive_serial", operations: [slowDrive,
      { id: "between_drives", kind: "sync", channels: ["slow", "fast"] }, fastDrive] };
    await rpc("create_file", { path: serialGraphPath, text: JSON.stringify(serialGraph) });

    async function attachShared({ name, toneCount, memory, serial = false, frequencies = [5e9, 5e9] }) {
      const rack = { version: 1, parts: [
        { id: "sequencer", kind: "Sequencer", fields: { clock_ghz: 1 } },
        { id: "dac", kind: "DAC", fields: { rate_ghz: 2 } },
        { id: "tones", kind: "Tones", fields: { count: toneCount } },
        { id: "memory", kind: "Memory", fields: { samples: memory } },
        { id: "output", kind: "Output", fields: { sequencer: "sequencer", dacs: ["dac"], tones: "tones", memory: "memory" } },
      ], lines: [0, 1].map(carrier => ({ id: `drive-${carrier}`, kind: "drive", carrier, terminal: "output", stages: [] })),
      wires: [], measurements: [] };
      const rackPath = `devices/shared-${name}.electronics.json`;
      const saved = await rpc("create_file", { path: rackPath, text: JSON.stringify(rack) });
      const path = `experiments/shared-${name}.lab.json`;
      const recipe = { name: `Shared output · ${name}`, target: "shared-rack", axes: [],
        routine: { kind: "visual", source: serial ? serialGraphPath : mixedGraphPath, options: { language: "mlir", clock_ghz: 1,
          modes: [0, 1], level_counts: [2, 2], drive_frequencies_hz: frequencies, drive_scale_rad_per_ns: [1, 1],
          population_level: 3, dt_ns: 0.05 } } };
      const experiment = await rpc("create_recipe", { path, recipe });
      return rpc("attach_control_composition", { path, revision: experiment.revision, composition: rackPath,
        composition_revision: saved.revision });
    }

    await assert.rejects(attachShared({ name: "overlap-over-cap", toneCount: 1, memory: 2048 }), /tones? (at once|concurrently)|concurrent tone/i);
    await assert.rejects(attachShared({ name: "frequency-over-cap", toneCount: 1, memory: 2048,
      serial: true, frequencies: [5e9, 5.1e9] }), /tone frequencies|frequency limit/i);
    await assert.rejects(attachShared({ name: "shared-memory-limit", toneCount: 2, memory: 27 }), /waveform memory|waveforms take/i);
    for (const [name, toneCount, serial] of [["overlap", 2, false], ["serial", 1, true]]) {
      const { path, revision } = await attachShared({ name, toneCount, memory: 28, serial });
      if (!serial) {
        const rackRoute = new URL(url);
        rackRoute.hash = "/device?" + new URLSearchParams({ recipe: path, category: "control-system" });
        await navigate(rackRoute.href);
        await until(() => compose("Open attached composition"), "open the shared-output rack in Device");
        await until(() => compose("Derive control system"), "derive the shared output");
        await until(() => evaluate(`document.querySelector('[aria-label="Derived shared drive outputs"]')?.textContent.includes("q0, q1")`),
          "Device lists the physical drive output shared by both carriers");
      }
      await rpc("submit", { path, revision, action: "run" });
      const run = await waitRun(recentJob(path), `the valid ${name} shared output simulation`);
      const left = serial ? 0.5 : 1;
      const right = serial ? 0.375 : 0.75;
      assert(Math.abs(run.midpoint.population - Math.sin(left) ** 2 * Math.sin(right) ** 2) < 1e-8);
      const artifact = await rpc("read_artifact", { id: run.status.id, index: 0, name: "controller" });
      const exported = JSON.parse(artifact.text);
      assert.deepEqual(exported.lines.map(line => [line.qudit, line.qudits, line.max_concurrent_tones]),
        [[0, [0, 1], toneCount], [1, [0, 1], toneCount]]);
      const drives = exported.events.filter(event => event.kind === "drive").map(event =>
        [event.qudit, event.start_cycles, event.tone_slot]);
      assert.deepEqual(drives, serial ? [[0, 0, 0], [1, 8, 0]] : [[0, 0, 0], [1, 0, 1], [0, 8, 0], [1, 8, 1]]);
      if (!serial) {
        const view = new URL(url);
        view.hash = "/run?" + new URLSearchParams({ recipe: path, run: run.status.id });
        await navigate(view.href);
        await until(() => evaluate(`document.querySelectorAll('#envelopes select[aria-label="Recorded waveform envelope"] option').length === 4 &&
          ${noProgramPanels}`), "Run shows the four waveform envelopes recorded on the shared drive output");
      }
    }
    console.log("Chrome verified shared drive tone slots, capacity, distinct frequencies, and waveform memory.");

    const feedline = { version: 1, parts: [
      { id: "ref", kind: "Reference", fields: { ghz: 0.1 } },
      { id: "seq", kind: "Sequencer", fields: { clock_ghz: 1, reference: "ref" } },
      { id: "dac", kind: "DAC", fields: { rate_ghz: 2 } },
      { id: "adc", kind: "ADC", fields: { rate_ghz: 2, pipeline_ns: 4 } },
      { id: "decision", kind: "Discriminator", fields: { latency_ns: 3 } },
      { id: "tones", kind: "Tones", fields: { count: 2 } },
      { id: "drive-memory", kind: "Memory", fields: { samples: 512 } },
      { id: "probe-memory", kind: "Memory", fields: { samples: 144 } },
      { id: "drive", kind: "Output", fields: { sequencer: "seq", dacs: ["dac"], tones: "tones", memory: "drive-memory" } },
      { id: "probe", kind: "Output", fields: { sequencer: "seq", dacs: ["dac"], tones: "tones", memory: "probe-memory" } },
      { id: "input", kind: "Input", fields: { sequencer: "seq", adc: "adc", discriminator: "decision", tones: "tones" } },
      ...[["drive-cable", 8], ["probe-cable", 5], ["return0", 2], ["return1", 7]].map(([id, delay_ns]) =>
        ({ id, kind: "Cable", fields: { delay_ns } })),
    ], lines: [
      { id: "drive0", kind: "drive", carrier: 0, terminal: "drive", stages: ["drive-cable"] },
      ...[0, 1].flatMap(carrier => [
        { id: `probe${carrier}`, kind: "probe", carrier, terminal: "probe", stages: ["probe-cable"] },
        { id: `return${carrier}`, kind: "return", carrier, terminal: "input", stages: [`return${carrier}`] },
      ]),
    ], wires: [], measurements: [] };
    const feedlinePath = "devices/shared-readout.electronics.json";
    const savedFeedline = await rpc("create_file", { path: feedlinePath, text: JSON.stringify(feedline) });
    const sharedProbe = await rpc("preview_control_composition", { document: feedline });
    assert.deepEqual(sharedProbe.control_system.controllers[0].readout_lines, [{
      qudits: [0, 1], delay_ns: 3, max_concurrent_tones: 2, return_delay_ns: { 0: 7, 1: 12 },
    }]);
    const feedlineOptions = { language: "mlir", clock_ghz: 1, modes: [0, 1], level_counts: [2, 2],
      drive_frequencies_hz: [5e9, 5.1e9], readout_frequencies_hz: [6.1e9, 6.2e9],
      drive_scale_rad_per_ns: [1, 1], dt_ns: 0.05 };
    for (const raw of [false, true]) {
      const kind = raw ? "probe" : "measure";
      const path = `experiments/shared-${kind}.lab.json`;
      const source = `routines/shared-${kind}.pulse.json`;
      const graph = { version: 2, name: `shared_${kind}`, channels: [
        { id: "d", kind: "drive", carrier: 0 }, { id: "r0", kind: "readout", carrier: 0 },
        { id: "r1", kind: "readout", carrier: 1 },
      ], operations: [
        { id: "prepare", kind: "square", channel: "d", duration_ns: 20, amplitude: 0.08 },
        { id: "align", kind: "sync", channels: ["d", "r0", "r1"] },
        ...[0, 1].flatMap(carrier => [
          { id: `wave${carrier}`, kind: "waveform", shape: "square", duration_ns: carrier ? 32 : 40,
            amplitude: 0.05, result: `pulse${carrier}` },
          { id: `probe${carrier}`, kind, channel: `r${carrier}`, waveform: `pulse${carrier}`, result: `signal${carrier}` },
          ...(raw ? [
            { id: `window${carrier}`, kind: "waveform", shape: "square", duration_ns: 16,
              amplitude: 1, result: `weights${carrier}` },
            { id: `acquire${carrier}`, kind: "acquire", probe: `signal${carrier}`, offset_cycles: 4,
              weights: `weights${carrier}`, result: `bit${carrier}` },
          ] : []),
        ]),
      ] };
      await rpc("create_file", { path: source, text: JSON.stringify(graph) });
      const saved = await rpc("create_recipe", { path, recipe: { name: `Shared ${kind}`, target: "shared-readout",
        axes: [], routine: { kind: "visual", source, options: feedlineOptions } } });
      const attached = await rpc("attach_control_composition", { path, revision: saved.revision,
        composition: feedlinePath, composition_revision: savedFeedline.revision });
      await rpc("submit", { path, revision: attached.revision, action: "run" });
      const measured = await waitRun(recentJob(path), `shared ${kind} simulation`);
      assert(Math.abs(measured.midpoint.population - Math.sin(0.8) ** 2) < 1e-8);
      if (raw) {
        const artifact = await rpc("read_artifact", { id: measured.status.id, index: 0, name: "acquisition_windows" });
        assert.deepEqual(JSON.parse(artifact.text).windows.map(row => [row.qudit, row.end_cycles, row.input_end_cycles]),
          [[0, 43, 50], [1, 43, 55]]);
      } else {
        const artifact = await rpc("read_artifact", { id: measured.status.id, index: 0, name: "controller" });
        assert.deepEqual(JSON.parse(artifact.text).events.filter(event => event.kind === "readout").map(event =>
          [event.qudit, event.start_cycles, event.duration_cycles, event.tone_slot]), [[0, 23, 40, 0], [1, 23, 32, 1]]);
        const view = new URL(url);
        view.hash = "/run?" + new URLSearchParams({ recipe: path, run: measured.status.id });
        await navigate(view.href);
        await until(() => evaluate(`document.querySelector("#measurements")?.getClientRects().length && ${noProgramPanels}`),
          "Run shows the readout without program or instruction panels");
        const device = new URL(url);
        device.hash = "/device?" + new URLSearchParams({ recipe: path, category: "control-system" });
        await navigate(device.href);
        await until(() => compose("Open attached composition"), "open the shared readout composition");
        await until(() => compose("Derive control system"), "derive the shared readout timing");
        await until(() => evaluate(`document.querySelector('[aria-label="Derived shared readout outputs"]')
          ?.textContent.includes("q0 · 7 ns, q1 · 12 ns")`), "Device displays the per-carrier return delays");
      }
    }
    console.log("Chrome derived and ran multiplexed readout and raw probes with calibrated per-carrier return delays.");
  }

  const broadcastPath = "experiments/visual-broadcast-proof.lab.json";
  const broadcastSource = "routines/visual-broadcast-proof.pulse.json";
  const broadcastTarget = "devices/broadcast-pair.json";
  const broadcastGraph = { version: 2, name: "global_rabi", profile: "cudaq-pulse-0.35",
    channels: [{ id: "global", kind: "broadcast_drive", carriers: [1, 0], line: "global" }],
    operations: [{ id: "drive_both", kind: "square", channel: "global", duration_ns: 8, amplitude: 0.125 }] };
  const broadcastDevice = { format: "cudaq-pulse.target/1", name: "Independent pair", carrier_ids: [0, 1], clock_ghz: 1,
    qudit_frequencies_hz: [5e9, 5e9], control_system: { controllers: [{ index: 0, grid_cycles: 1,
      limits: { drive_lines: [{ qudits: [0, 1], name: "global", broadcast: true }] } }] } };
  await rpc("create_file", { path: broadcastSource, text: JSON.stringify(broadcastGraph) });
  await rpc("create_file", { path: broadcastTarget, text: JSON.stringify(broadcastDevice) });
  await rpc("create_recipe", { path: broadcastPath, recipe: { name: "Visual pair Rabi", target: "independent-pair", axes: [],
    routine: { kind: "visual", source: broadcastSource, options: { language: "mlir", target_profile: broadcastTarget,
      modes: [0, 1], level_counts: [2, 2], drive_scale_rad_per_ns: [1, 1], population_level: 3, dt_ns: 0.05 } } } });
  const broadcastEditor = new URL(url);
  broadcastEditor.hash = "/?" + new URLSearchParams({ recipe: broadcastPath, source: broadcastSource });
  await navigate(broadcastEditor.href);
  try {
    await until(() => insideBuilder(`[...doc.querySelectorAll(".visual-lane-id")].some(label => label.textContent === "global") &&
      click("Edit channels")`), "the broadcast channel editor");
  } catch (error) {
    const state = await evaluate(`(() => {
      const doc = document.querySelector('iframe[title="Pulse Builder"]')?.contentDocument;
      return { route: location.hash, builder: doc?.querySelector(".visual-toolbar")?.innerText,
        lanes: [...doc?.querySelectorAll(".visual-lane-id") ?? []].map(label => label.textContent),
        alerts: [...document.querySelectorAll('[role="alert"]')].map(item => item.textContent) };
    })()`);
    throw new Error(`${error.message}. Compiler state ${JSON.stringify(state)}`, { cause: error });
  }
  await until(() => insideBuilder(`doc.querySelectorAll(".visual-broadcast-members input").length === 2 && click("Add qudit")`),
    "add a member in the structured qudit editor");
  await until(() => insideBuilder(`doc.querySelectorAll(".visual-broadcast-members input").length === 3`), "three editable broadcast members");
  assert(await insideBuilder(`(doc.querySelector('button[aria-label="Remove qudit 1"]').click(), true)`));
  assert(await insideBuilder(`(() => {
    const member = doc.querySelectorAll(".visual-broadcast-members input")[1];
    if (member?.value !== "2") return false;
    member.value = "1";
    member.dispatchEvent(new Event("change", { bubbles: true }));
    return click("Save program");
  })()`));
  await until(async () => {
    const savedGraph = JSON.parse((await rpc("read_file", { path: broadcastSource })).text);
    return savedGraph.channels[0].carriers.join() === "0,1";
  }, "persist the edited physical broadcast members");
  const broadcastRoute = new URL(url);
  broadcastRoute.hash = "/run?" + new URLSearchParams({ recipe: broadcastPath });
  await navigate(broadcastRoute.href);
  await until(() => evaluate(`document.querySelector("#run")?.dataset.recipe === ${JSON.stringify(broadcastPath)}`), "the visual broadcast recipe");
  await startRun();
  const broadcastRun = await waitRun(recentJob(broadcastPath), "the global visual drive");
  assert(Math.abs(broadcastRun.midpoint.population - Math.sin(0.5) ** 4) < 1e-8, "both resonant carriers evolve under the global drive");
  const broadcastPoint = await rpc("get_point", { id: broadcastRun.status.id, index: 0 });
  const [broadcastDrive] = broadcastPoint.schedule.events.filter(event => event.operation === "drive");
  assert.deepEqual(broadcastDrive.qudits, [0, 1]);
  const broadcastExport = await rpc("read_artifact", { id: broadcastRun.status.id, index: 0, name: "controller" });
  const [broadcastLine] = JSON.parse(broadcastExport.text).lines;
  assert.equal(broadcastLine.broadcast, true);
  assert.deepEqual(broadcastLine.qudits, broadcastDrive.qudits);
  await until(() => evaluate(`document.querySelector('#envelopes select[aria-label="Recorded waveform envelope"]') &&
    document.querySelector('#recorded-run [data-metric="population"]') && ${noProgramPanels}`),
    "the broadcast population and waveform in recorded outputs");
  console.log("Chrome edited a visual broadcast lane and verified both carriers evolved on one physical output.");

  for (const { workspace, family, routine, recipePath, program, profilePath, active, count, levels, dimensions } of [
    { workspace: "transmon-rabi", family: "transmons", routine: "transmon-drive", active: "D1", count: 17, levels: 3,
      recipePath: "experiments/surface17-chevron.lab.json", program: "routines/chevron.mlir", dimensions: [17, 9],
      profilePath: "devices/surface17-system.json" },
    { workspace: "neutral-atoms", family: "neutral-atoms", routine: "rydberg-rabi", active: "A0", count: 16, levels: 2,
      recipePath: "experiments/rydberg-chevron.lab.json", program: "routines/rydberg-chevron.mlir", dimensions: [13, 11],
      profilePath: "devices/rydberg-array16-system.json" },
    { workspace: "cat-qubits", family: "cat-qubits", routine: "storage-displacement", active: "C0", count: 5, levels: 20,
      recipePath: "experiments/cat-displacement-interference.lab.json", program: "routines/cat-displacement-interference.mlir", dimensions: [9, 13],
      profilePath: "devices/cat-chain5-system.json" },
  ]) {
    const defaultRun = new URL(url);
    defaultRun.searchParams.set("workspace", workspace);
    defaultRun.hash = "/run";
    await navigate(defaultRun.href);
    await until(() => evaluate(`location.search === ${JSON.stringify(defaultRun.search)} &&
      document.querySelector("#run")?.dataset.recipe === ${JSON.stringify(recipePath)}`), `${workspace} default sweep`);
    assert.equal((await rpc("workspace")).default_recipe, recipePath);
    const { recipe } = await rpc("read_recipe", { path: recipePath });
    assert.equal(recipe.routine.source, program);
    assert.deepEqual(recipe.axes.map(axis => axis.count), dimensions);
    const compiler = new URL(defaultRun);
    compiler.hash = "/?" + new URLSearchParams({ recipe: recipePath, source: program });
    await navigate(compiler.href);
    await until(() => evaluate(`document.querySelector('.pulse-compiler-source button[aria-pressed=true][title]')?.title === ${JSON.stringify(program)} &&
      Boolean(document.querySelector(${JSON.stringify(sourceEditor)}))`), `${workspace} default program in the Compiler editor`);
    if (family === "cat-qubits") {
      await clickButton("Compile");
      await until(() => evaluate(`[...document.querySelectorAll('#compiler-output [role="status"]')]
        .some(node => node.textContent === "Compiled")`), "the compiled Cat Qubits starter");
      const drives = [
        { source: /pulse\.drive %line, %first, %tone/, output: /pulse\.drive .*start_cycles = 0 : i64/, start: 0 },
        { source: /pulse\.drive %driven, %second, %rotated/, output: /pulse\.drive .*start_cycles = 48 : i64/, start: 48 },
      ];
      for (const { source, output } of drives) await hoverCodeLink(source, output);
      const [first, second] = drives;
      await clickPointer(await codePointer(sourcePane, first.source));
      await leavePanes();
      await linkedCodeLine(outputPane, first.output);
      await clickPointer(await codePointer(outputPane, second.output));
      await leavePanes();
      await linkedCodeLine(sourcePane, second.source);
      for (const [index, { source, output, start }] of drives.entries()) {
        const bar = `#compiler-output button[aria-label="Instruction ${index} drive on line 0 at ${start} ns for 48 ns"]`;
        await clickPointer(await pointer(`document.querySelector(${JSON.stringify(bar)})`, `Cat drive ${index + 1} in the Gantt chart`));
        await leavePanes();
        await linkedCodeLine(outputPane, output, "pl-mlir-link");
        await linkedCodeLine(sourcePane, source);
      }
      console.log("Chrome verified the exact two Cat drive lines from both editors and the schedule bars.");
    }
    const { options } = recipe.routine;
    assert.equal(options.device_profile, profilePath);
    assert.deepEqual(options.modes, [0]);
    assert.deepEqual(options.level_counts, [levels]);
    const physical = await rpc("read_file", { path: profilePath });
    const packaged = await readFile(join(root, "starter", "sdk-devices", family, profilePath.split("/").at(-1)), "utf8");
    assert.equal(physical.text, packaged);
    const system = JSON.parse(physical.text);
    assert.equal(system.name, recipe.target);
    if (family === "cat-qubits") assert.equal(Object.keys(system.model.cats).length, count);
    else assert.equal(system.qudits.length, count);
    if (family === "neutral-atoms") assert.equal(system.sites.length, count);
    const carrier = system.qudits.find(item => item.index === 0);
    assert.equal(carrier.label, active);
    if (options.qudit_frequency_hz) assert.equal(options.qudit_frequency_hz[0], carrier.frequency_hz ?? 0);
    else assert(Math.abs(options.drive_frequencies_hz[0] - carrier.frequency_hz) < 100_000,
      "The Surface-17 chevron keeps its calibrated drive near the D1 inventory frequency");
    assert(Math.abs(options.t1_ns[0] - carrier.t1_us * 1000) < 1e-8);
    assert(Math.abs(options.t2_ns[0] - carrier.t2_star_us * 1000) < 1e-8);
    if (family === "transmons") {
      assert(!(await rpc("list_runs")).some(item => item.action === "run" && item.recipe_path === recipePath),
        "The default transmon chevron has not been run before opening its workspace card");
      const chooser = new URL(defaultRun);
      chooser.searchParams.set("workspace", "");
      chooser.hash = "/";
      await openWorkspace(chooser.href);
      await until(() => evaluate(`(() => {
        const starter = document.querySelector('button[aria-label="Open Transmons"]');
        if (!starter || starter.disabled) return false;
        starter.click();
        return true;
      })()`), "open the Transmons card in the hosted workspace chooser");
      await until(() => evaluate(`location.search === ${JSON.stringify(defaultRun.search)} && location.hash === "#/" &&
        document.querySelector('.pulse-compiler-source button[aria-pressed=true][title]')?.title === ${JSON.stringify(program)}`),
      "the workspace card opens its default program in Compiler");
      assert(!(await rpc("list_runs")).some(item => item.action === "run" && item.recipe_path === recipePath),
        "Opening the workspace card leaves the showcase available for Run");

      const showcase = new URL(defaultRun);
      showcase.hash = "/run?preview=starter";
      await navigate(showcase.href);
      await until(() => evaluate(`location.search === ${JSON.stringify(defaultRun.search)} &&
        location.hash.endsWith("#results") && typeof ${browserDeviceQuery}.get("run") === "string"`),
      "the explicit showcase link opens the starter run results");
    } else {
      await navigate(defaultRun.href);
      await until(() => evaluate(`document.querySelector("#run")?.dataset.recipe === ${JSON.stringify(recipePath)}`),
        `${workspace} default Run after visiting Compiler`);
      await startRun();
    }
    const starterRun = await waitRun(recentJob(recipePath, family === "transmons" ? "" : workspace), `${workspace} reduced-register sweep`);
    const run = await rpc("get_run", { id: starterRun.status.id });
    const pointCount = dimensions.reduce((product, axis) => product * axis, 1);
    assert.equal(run.completed_points, pointCount);
    assert.equal(run.files[profilePath].revision, physical.revision);
    assert.equal((await rpc("read_snapshot_file", { id: run.id, path: profilePath })).text, packaged);
    const first = await rpc("get_point", { id: run.id, index: 0 });
    const last = await rpc("get_point", { id: run.id, index: pointCount - 1 });
    assert.equal(first.populations.length, levels);
    assert.equal(last.populations.length, levels);
    const populations = run.results.map(point => point.metrics.population);
    assert(Math.max(...populations) - Math.min(...populations) > 0.01, `${workspace} sweep response`);
    await until(() => evaluate(`document.querySelector('#results [aria-label="2D sweep heatmap"]')?.getClientRects().length &&
      document.querySelector('#recorded-run [data-metric="population"]') && ${noProgramPanels}`),
    `${workspace} renders its population heatmap and recorded metric in Run`);
    assert(await evaluate(`document.querySelector("#run")?.dataset.recipe === ${JSON.stringify(recipePath)} &&
      document.querySelectorAll('#run [data-command="run"]').length === 1 &&
      ![...document.querySelectorAll('#run label')].some(label => label.firstElementChild?.textContent === "Experiment")`),
    "Run shows a single execution action for the Compiler experiment without a second recipe picker");
    const portable = await rpc("export_browser_experiment", { path: recipePath });
    assert.equal(portable.inventory, physical.text);
    assert.equal(typeof portable.target, "string");
    const shared = await rpc("import_browser_experiment", { payload: JSON.stringify(portable) });
    const { recipe: reopened } = await rpc("read_recipe", shared);
    assert.equal((await rpc("read_file", { path: reopened.routine.options.device_profile })).text, physical.text);

    const device = new URL(defaultRun);
    device.hash = "/device?" + new URLSearchParams({ recipe: recipePath, run: run.id, point: "0" });
    await navigate(device.href);
    await until(() => evaluate(`(() => {
      const terms = [...document.querySelectorAll("#target dt")];
      const fact = label => terms.find(term => term.textContent === label)?.nextElementSibling?.textContent;
      return fact("Physical qudits") === ${JSON.stringify(String(system.qudits.length))} &&
        fact("Simulated qudits") === ${JSON.stringify(`1 of ${system.qudits.length} · ${active}`)};
    })()`), `${workspace} full Device topology and active sweep qudit`);

    if (family === "transmons") {
      const samePoint = `${browserDeviceQuery}.get("run") === ${JSON.stringify(run.id)} &&
        ${browserDeviceQuery}.get("recipe") === ${JSON.stringify(recipePath)} && ${browserDeviceQuery}.get("point") === "0"`;
      await until(() => evaluate(`${shown("#topology")} && ${shown("#resources")} &&
        !${browserDeviceQuery}.has("category") && ${samePoint}`), "the recorded Device overview preserves the run and point");
      await selectDeviceCategory("Control System");
      await until(() => evaluate(`${currentCategory} === "Control System" && ${shown("#resources")} &&
        !${shown("#topology")} && !${shown("#control-composition")} && ${samePoint}`),
      "the recorded Control System preserves the run and point and exposes captured resources");
      await selectDeviceCategory("Quantum");
      await until(() => evaluate(`${currentCategory} === "Quantum" && ${shown("#topology")} &&
        !${shown("#resources")} && ${samePoint}`), "the recorded Quantum category preserves the run and point");
      await selectDeviceCategory("Show both");
      await until(() => evaluate(`${shown("#topology")} && ${shown("#resources")} &&
        !${browserDeviceQuery}.has("category") && ${samePoint}`), "restoring the recorded Device overview keeps the run and point");
    }

    const calibration = new URL(defaultRun);
    calibration.hash = "/calibration?" + new URLSearchParams({ recipe: recipePath }) + "#calibration-database";
    await navigate(calibration.href);
    await until(() => evaluate(`document.querySelectorAll('#calibration-database [aria-label="Calibration qudit graph"] button[aria-label*="Qudit "]').length === ${system.qudits.length}`),
      `${workspace} full Calibration qudit graph`);
    assert.equal(await evaluate(shown(categoryNav)), false, "Device controls stay scoped to the Device tab");

    if (family === "cat-qubits") {
      await page("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
      await until(() => evaluate(`window.innerWidth === 390 && document.documentElement.scrollWidth <= window.innerWidth &&
        Boolean(document.querySelector('#calibration-database [aria-label="Calibration qudit graph"]')?.getClientRects().length)`),
      "the Calibration workspace at a 390px viewport without page overflow");
      await page("Emulation.setDeviceMetricsOverride", { width: 1440, height: 960, deviceScaleFactor: 1, mobile: false });
    }

    if (family === "neutral-atoms") {
      const path = "experiments/rydberg-array-transport.lab.json";
      const transport = new URL(defaultRun);
      transport.hash = "/run?" + new URLSearchParams({ recipe: path });
      await navigate(transport.href);
      await until(() => evaluate(`document.querySelector("#run")?.dataset.recipe === ${JSON.stringify(path)} &&
        [...document.querySelectorAll("#run button")].some(button => button.disabled && button.textContent.trim() === "Run experiment")`),
      "the compile-only neutral-atom starter");
      await assert.rejects(rpc("submit", { path, action: "run" }), /compile-only/);
      await clickButton("Compile");
      const transfer = await waitRun(recentJob(path, workspace, 0, "compile"), "the neutral-atom starter motion schedule");
      assert.equal(transfer.midpoint.duration_ns, 80100);
      assert.deepEqual(transfer.midpoint.motion_events.map(event => event.moves), [
        [{ carrier: 0, from: 0, to: 16 }], [{ carrier: 0, from: 16, to: 0 }],
      ]);
      transport.hash = "/run?" + new URLSearchParams({ recipe: path, run: transfer.status.id, point: 0 }) + "#program";
      await navigate(transport.href);
      await until(() => evaluate(`location.hash.endsWith("#recorded-run") &&
        Boolean(document.querySelector("#recorded-run")) && ${noProgramPanels}`),
      "the legacy compiled-program link resolves to Recorded outputs");
    }

    const paths = (await rpc("list_files")).map(item => item.path);
    const pythonSources = paths.filter(path => path.endsWith(".py"));
    assert(pythonSources.length > paths.filter(path => path.endsWith(".mlir")).length,
      `${family} should have more Python examples than other source files`);
    const starterExamples = {
      transmons: ["examples/transmon-hahn-echo.py", "routines/browser-python-drive.py", "routines/browser-python-waveform-suite.py",
        "routines/browser-python-independent-pair.py", "routines/browser-python-flux-pair.py", "routines/browser-python-readout.py"],
      "neutral-atoms": ["examples/rydberg-composite-drive.py", "examples/rydberg-spin-echo.py"],
      "cat-qubits": ["examples/storage-spectroscopy.py", "examples/phase-space-loop.py", "examples/storage-two-photon-population.py"],
    };
    for (const path of starterExamples[family]) assert(pythonSources.includes(path), `${family} is missing ${path}`);
    const source = `routines/${routine}.py`;
    const script = new URL(url);
    script.searchParams.set("workspace", workspace);
    script.hash = "/?" + new URLSearchParams({ source });
    await navigate(script.href);
    const executionHint = python ? "Browser Python" : "Runs in the local Pulse Lab";
    await until(() => evaluate(`(() => {
      const editor = document.querySelector(".pulse-compiler-source");
      const selected = [...(editor?.querySelectorAll('button[aria-pressed="true"]') ?? [])]
        .some(button => button.title === ${JSON.stringify(source)});
      return selected && editor.textContent.includes(${JSON.stringify(executionHint)});
    })()`), `${workspace} Python source in Compiler Explorer`);
    assert.match((await rpc("read_file", { path: source })).text, /@pulse\.kernel/);
  }

  const recordingRoute = new URL(url);
  recordingRoute.searchParams.set("workspace", "transmon-rabi");
  recordingRoute.hash = "/run?" + new URLSearchParams({
    recipe: "experiments/browser-chevron.lab.json", run: job.status.id, point: "76",
  }) + "#results";
  await navigate(recordingRoute.href);
  await until(() => evaluate(`location.href === ${JSON.stringify(recordingRoute.href)} &&
    document.querySelector("#run")?.dataset.recipe === "experiments/browser-chevron.lab.json"`),
  "the selected Transmon run and point before opening the example");
  const iqDialog = 'dialog[aria-labelledby="starter-iq-recording-title"][open]';
  const waitIqDialog = () => until(() => evaluate(`(() => {
    const dialog = document.querySelector(${JSON.stringify(iqDialog)});
    return dialog?.querySelector('[role="img"][aria-label^="I and Q scatter"]')?.getClientRects().length &&
      dialog.querySelector('[role="status"]')?.textContent.includes("256 recorded");
  })()`), "the independent I/Q example viewer");
  const closeIqDialog = async () => {
    await evaluate(`document.querySelector(${JSON.stringify(iqDialog + " header button")}).click()`);
    await until(() => evaluate(`!document.querySelector(${JSON.stringify(iqDialog)})`), "close the I/Q viewer");
  };
  await clickButton("Open simulated I/Q recording");
  await waitIqDialog();
  assert.equal(await evaluate("location.href"), recordingRoute.href, "Opening the example preserves the Run recipe, run and point");
  await closeIqDialog();
  assert.equal(await evaluate("location.href"), recordingRoute.href, "Closing the example returns to the same Run view");

  recordingRoute.hash = "/?" + new URLSearchParams({ source: "routines/rabi.mlir" });
  await navigate(recordingRoute.href);
  await until(() => evaluate(`location.href === ${JSON.stringify(recordingRoute.href)} &&
    document.querySelector('.pulse-compiler-source button[aria-pressed=true][title]')?.title === "routines/rabi.mlir"`),
  "the working transmon source before opening the example");
  await showWorkspaceFiles();
  await clickButton("Simulated I/Q recording");
  await waitIqDialog();
  assert.equal(await evaluate("location.href"), recordingRoute.href, "The I/Q example stays on the current Compiler source");
  await closeIqDialog();

  const searchButton = 'button[aria-label="Search or run a command"]';
  const searchInput = 'dialog[aria-label="Command palette"][open] input';
  await clickPointer(await pointer(`document.querySelector(${JSON.stringify(searchButton)})`, "the workspace search button"));
  await until(() => evaluate(`document.activeElement.matches(${JSON.stringify(searchInput)})`), "the command palette input");
  await page("Input.insertText", { text: "IQ scatter" });
  const iqSearchResult = `[...document.querySelectorAll('dialog[aria-label="Command palette"] [role="option"]')]
    .find(option => option.querySelector('.pl-palette__label')?.textContent === "Simulated I/Q recording")`;
  await clickPointer(await pointer(iqSearchResult, "the I/Q recording search result"));
  await waitIqDialog();
  const escape = { key: "Escape", code: "Escape", windowsVirtualKeyCode: 27 };
  await page("Input.dispatchKeyEvent", { ...escape, type: "keyDown" });
  await page("Input.dispatchKeyEvent", { ...escape, type: "keyUp" });
  await until(() => evaluate(`!document.querySelector(${JSON.stringify(iqDialog)}) &&
    document.activeElement.matches(${JSON.stringify(searchButton)})`), "the closed I/Q viewer and restored search focus");
  assert.equal(await evaluate("location.href"), recordingRoute.href, "The search shortcut preserves the current Compiler source");
  console.log("Chrome opened the I/Q example from Run, Compiler files, and search while preserving the current view and restoring focus.");

  recordingRoute.hash = "/run?example=iq";
  await navigate(recordingRoute.href);
  const archivedId = await until(() => evaluate(`(() => {
    if (!location.hash.startsWith("#/run?") || !location.hash.endsWith("#iq")) return false;
    const params = ${browserDeviceQuery};
    return !params.has("example") && params.get("point") === "0" &&
      document.querySelector('#iq [role="img"][aria-label^="I and Q scatter"]')?.getClientRects().length &&
      document.querySelector('#iq [role="status"]')?.textContent.includes("256 recorded") && params.get("run");
  })()`), "the shipped read-only Transmon I/Q example opened its scatter plot");
  const archivedRun = await rpc("get_run", { id: archivedId });
  assert.equal(archivedRun.execution.mode, "recorded");
  const archive = JSON.parse(await readFile(join(root, "starter", "recordings", "simulated-transmon-iq.json"), "utf8"));
  const archivedSamples = await rpc("read_artifact", { id: archivedId, name: "iq_samples", index: 0 });
  assert.equal(sha256(archivedSamples.text), archive.artifact.revision);
  assert(await evaluate(noProgramPanels), "Opening the I/Q example exposes recorded outputs without a program panel");
  console.log("Chrome opened the shipped Transmon I/Q recording at its scatter plot and verified the archived samples.");

  const invalidShare = new URL(url);
  invalidShare.hash = "/run?" + new URLSearchParams({ share: "not-a-valid-bundle" });
  await navigate(invalidShare.href);
  await until(() => evaluate(`document.querySelector('#run')?.dataset.recipe && [...document.querySelectorAll('[role="alert"]')]
    .some(item => item.textContent.includes("Could not open the shared experiment"))`),
    "an invalid share link reports the error while leaving the starter usable");
  assert.equal((await rpc("get_run", { id: job.status.id })).status, "succeeded");

  const previousRequests = requests.length;
  const pythonRoute = new URL(url);
  pythonRoute.hash = "/";
  await navigate(pythonRoute.href);
  await until(() => evaluate('Boolean(document.querySelector(".pulse-compiler"))'), "Compiler Explorer for the Python packaging check");
  const pythonRequests = () => requests.slice(previousRequests).filter(({ path }) => path.startsWith(base + "engine/python/"));
  assert.deepEqual(pythonRequests(), [], "Opening Compiler Explorer fetched the optional Python runtime");
  await smokeSourceInputs({ url, navigate, rpc, evaluate, until, page, clickButton });
  await navigate(pythonRoute.href);
  await until(() => evaluate('!location.search && Boolean(document.querySelector(".pulse-compiler"))'),
    "return to the default Compiler Explorer workspace");

  if (python) {
    async function openPythonSource(path) {
      pythonRoute.hash = "/?" + new URLSearchParams({ source: path });
      await navigate(pythonRoute.href);
    }
    async function openPythonSettings() {
      await showWorkspaceFiles();
      await until(() => evaluate(`(() => {
        const settings = document.querySelector('select[aria-label="Python device profile"]')?.closest("details");
        if (!settings) return false;
        settings.open = true;
        return true;
      })()`), "the sidebar Python settings");
    }
    async function editPythonValue(path, pattern, replacement, previousDraft) {
      await until(() => evaluate(`Boolean(document.querySelector(${JSON.stringify(sourceEditor)})) &&
        new URLSearchParams(location.hash.split("?")[1]).get("source") === ${JSON.stringify(path)} &&
        document.querySelector('button[data-command="compile"]')?.matches(':enabled')`),
        "the editable Python source and its ready compiler action");
      const saved = (await rpc("read_file", { path })).text;
      const original = previousDraft ?? saved;
      const matches = [...original.matchAll(new RegExp(pattern, "dg"))];
      assert.equal(matches.length, 1, `${path} must contain exactly one source edit matching ${pattern}`);
      const [start, end] = matches[0].indices.groups.value;
      const draft = original.slice(0, start) + replacement + original.slice(end);
      assert.notEqual(original, draft);
      // Select the matched value by offset so reflowing a call or signature preserves the edit.
      await until(() => evaluate(`(() => {
        const editor = (${compilerEditor})(${JSON.stringify(sourcePane)});
        const model = editor?.getModel();
        if (!model || model.getValue() !== ${JSON.stringify(original)}) return false;
        const start = model.getPositionAt(${start});
        const end = model.getPositionAt(${end});
        editor.setSelection({ startLineNumber: start.lineNumber, endLineNumber: end.lineNumber,
          startColumn: start.column, endColumn: end.column });
        editor.focus();
        return editor.hasTextFocus();
      })()`), "the Python value selected in Monaco");
      await page("Input.insertText", { text: replacement });
      await until(() => evaluate('document.querySelector(".pulse-compiler-source")?.textContent.includes("Draft")'), "the edited Python draft");
      assert.equal((await rpc("read_file", { path })).text, saved, "The Python edit is still a draft");
      return draft;
    }

    async function capturePython(draft, { viaRunTab = false, onPreview } = {}) {
      const source = await evaluate('document.querySelector(".pulse-compiler-source button[aria-pressed=true][title]")?.title');
      const savedBefore = await rpc("read_file", { path: source });
      const recipesBefore = await rpc("list_recipes");
      await clickButton("Compile");
      await until(async () => {
        const error = await evaluate('document.querySelector(".pulse-compiler [role=alert]")?.textContent');
        if (error) throw new Error(error);
        return evaluate(`document.querySelector('#compiler-output select[aria-label="Compiler output"] option[value="scheduled_mlir"]') &&
          [...document.querySelectorAll('#compiler-output [role=status]')].some(status => status.textContent === "Compiled")`);
      }, "scheduled Pulse MLIR in the Python editor’s Output pane", 55_000);
      assert.equal(await evaluate('document.querySelector(".pulse-compiler-source button[aria-pressed=true][title]")?.title'), source);
      assert.deepEqual(await rpc("read_file", { path: source }), savedBefore, "Compile keeps the saved Python source intact");
      assert.deepEqual(await rpc("list_recipes"), recipesBefore, "Preview compilation does not register an experiment");
      const preview = (await rpc("list_runs")).find(run => run.action === "compile" && run.files?.[source]?.revision === sha256(draft));
      assert(preview, "The compile output records the exact Python editor draft");
      assert.equal(preview.python_capture.source_revision, sha256(draft));
      assert.equal(preview.python_capture.cpython, "3.12.7");
      assert.equal(preview.python_capture.pyodide, "0.27.7");
      assert((await rpc("read_artifact", { id: preview.id, name: "scheduled_mlir", index: preview.point_index })).text.includes("module"));
      if (onPreview) {
        await evaluate(`(() => {
          const format = document.querySelector('#compiler-output select[aria-label="Compiler output"]');
          format.value = 'scheduled_mlir';
          format.dispatchEvent(new Event('change', { bubbles: true }));
        })()`);
        await onPreview(preview);
      }
      if (viaRunTab) {
        await evaluate(`[...document.querySelectorAll('nav[aria-label="Main navigation"] a')]
          .find(item => item.textContent.trim() === "Run").click()`);
      } else await clickButton("Open Python experiment");
      const path = await until(() => evaluate('document.querySelector("#run")?.dataset.recipe?.match(/^experiments\\/shared-[a-f0-9]+\\.lab\\.json$/)?.[0]'),
        "the Python capture selected in Run");
      const recipe = (await rpc("read_recipe", { path })).recipe;
      assert.equal(recipe.routine.kind, "mlir");
      const mlir = (await rpc("read_file", { path: recipe.routine.source })).text;
      const portable = await rpc("export_browser_experiment", { path });
      assert.equal(portable.source, mlir);
      assert.deepEqual(portable.python_capture, preview.python_capture);
      assert.doesNotMatch(mlir, /SHA-256|CUDA-Q Pulse Python capture/);
      return { path, recipe, mlir, provenance: portable.python_capture, preview };
    }

    async function linkScheduleBar(event, source, output) {
      await until(() => withCodeLine(outputPane, output, () => true), "the scheduled instruction in the loaded MLIR model");
      const selector = `#compiler-output button[aria-label="Instruction ${event.index} ${event.operation} on ${event.channel} at ${event.start_ns} ns for ${event.duration_ns} ns"]`;
      await clickPointer(await pointer(`document.querySelector(${JSON.stringify(selector)})`, "the exact Python scheduled instruction"));
      await leavePanes();
      await linkedCodeLine(outputPane, output, "pl-mlir-link");
      await linkedCodeLine(sourcePane, source);
    }

    async function runPythonExperiment(path) {
      await startRun();
      return until(async () => {
        const latest = (await rpc("list_runs")).find(item => item.recipe_path === path && item.action === "run");
        if (latest?.status === "failed") throw new Error(JSON.stringify(latest.error));
        return latest?.status === "succeeded" && latest;
      }, "the captured Python program simulated by the Wasm Pulse engine");
    }

    async function runPythonCapture(path) {
      const run = await runPythonExperiment(path);
      return { ...await rpc("get_point", { id: run.id, index: 0 }), runId: run.id };
    }

    async function runSeededPythonPoint(path, name, recipe, parameters) {
      await rpc("create_recipe", { path, recipe: {
        ...recipe, name, shots: 1, parameters,
        routine: { ...recipe.routine, options: { ...recipe.routine.options, seed: 391 } },
      } });
      pythonRoute.hash = "/run?" + new URLSearchParams({ recipe: path });
      await navigate(pythonRoute.href);
      await until(() => evaluate(`document.querySelector("#run")?.dataset.recipe === ${JSON.stringify(path)}`), `${name} in Run`);
      return runPythonCapture(path);
    }

    const driveRanges = point => point.schedule.events.filter(event => event.operation === "drive")
      .map(event => [event.start_cycles, event.duration_cycles]);
    const repeatCount = /\brange\s*\(\s*(?<value>3)\s*,?\s*\)/;
    const readoutCycles = /\bsquare\s*\(\s*(?<value>32)\s*,\s*0\.05\s*,?\s*\)/;
    await openPythonSource("routines/browser-python-drive.py");
    const draft = await editPythonValue("routines/browser-python-drive.py", repeatCount, "4");
    assert.deepEqual(pythonRequests(), [], "Editing Python fetched the runtime before compile");
    const capturedSquare = await capturePython(draft);
    assert.deepEqual(capturedSquare.recipe.parameters, { amplitude: 0.125 });
    const point = await runPythonCapture(capturedSquare.path);
    assert.deepEqual(driveRanges(point), [[0, 8], [12, 8], [24, 8], [36, 8]]);
    assert(Math.abs(point.metrics.population - Math.sin(1) ** 2) < 1e-11);
    assert.deepEqual([...served].filter(path => path.startsWith(base + "engine/python/"))
      .map(path => path.slice((base + "engine/python/").length)).sort(), pythonAssets);
    console.log("Chrome edited, captured and simulated a Python draft using only the packaged runtime.");

    const stockDrivePath = "routines/transmon-drive.py";
    await openPythonSource(stockDrivePath);
    await openPythonSettings();
    await until(() => evaluate(`document.querySelector('[aria-label="Python device profile"]')?.value
      === "devices/surface17-d1-system.json"`), "the stock Python Surface-17 D1 profile");
    const stockRecipes = await rpc("list_recipes");
    assert(!stockRecipes.some(recipe => recipe.source === stockDrivePath), "The stock Python source has no registered recipe before compiling");
    await evaluate(`document.querySelector(${JSON.stringify(autoCompile)}).click()`);
    await until(() => evaluate(`document.querySelector('#compiler-output select[aria-label="Compiler output"] option[value="scheduled_mlir"]') &&
      [...document.querySelectorAll('#compiler-output [role=status]')].some(status => status.textContent === "Compiled")`),
    "Auto compile shows the stock Python program’s scheduled MLIR", 55_000);
    await hoverCodeLink(/\bdrive\(control, envelope\)/, /= pulse\.drive\b/);
    await evaluate(`(() => {
      const format = document.querySelector('#compiler-output select[aria-label="Compiler output"]');
      format.value = "scheduled_mlir";
      format.dispatchEvent(new Event("change", { bubbles: true }));
    })()`);
    await hoverCodeLink(/\bdrive\(control, envelope\)/, /= pulse\.drive\b/);
    assert.deepEqual(await rpc("list_recipes"), stockRecipes, "Auto compile leaves the saved experiment list unchanged");
    await evaluate(`document.querySelector(${JSON.stringify(autoCompile)}).click()`);
    const stock = await capturePython((await rpc("read_file", { path: stockDrivePath })).text, { viaRunTab: true });
    assert.deepEqual(stock.recipe.axes.map(axis => axis.name), ["amplitude"]);
    assert.deepEqual(stock.recipe.routine.options.modes, [0]);
    assert.deepEqual(stock.recipe.routine.options.level_counts, [3]);
    const physical = await rpc("read_file", { path: stock.recipe.routine.options.device_profile });
    assert.equal(JSON.parse(physical.text).layout.length, 17);
    const stockRun = await runPythonExperiment(stock.path);
    assert.equal(stockRun.completed_points, 7);
    const stockPoint = await rpc("get_point", { id: stockRun.id, index: 3 });
    assert.equal(stockPoint.populations.length, 3);
    assert(Math.abs(stockPoint.metrics.population) > 0.01);
    console.log("Chrome verified the stock Python drive in captured and scheduled MLIR and ran its D1 sweep from the main Run tab.");

    const ramseySource = "routines/browser-python-ramsey.py";
    await rpc("create_file", { path: ramseySource, text: `import cudaq_pulse as pulse

@pulse.kernel(schedule="asap")
def ramsey(q: pulse.Qudit, amplitude: float = 0.125, detuning_hz: float = 0.0, phase_rad: float = 0.125):
    port = get_drive_line(q)
    shift_frequency(port.tone, detuning_hz)
    drive(port, gaussian(16, amplitude, 4))
    wait(port, 10)
    shift_phase(port.tone, phase_rad)
    drive(port, gaussian(16, amplitude, 4))
` });
    pythonRoute.hash = "/?" + new URLSearchParams({ source: ramseySource });
    await navigate(pythonRoute.href);
    const editedRamsey = await editPythonValue(ramseySource, /\bwait\s*\(\s*port\s*,\s*(?<value>10)\s*,?\s*\)/, "11");
    const capturedRamsey = await capturePython(editedRamsey);
    assert.deepEqual(capturedRamsey.recipe.parameters, { amplitude: 0.125, detuning_hz: 0, phase_rad: 0.125 });
    // Native CPU reference at the browser's Pulse pin, two levels, a 2 GHz clock,
    // a 0.025 ns RK4 time step, and seed 391. Each point binds all three floats.
    const ramseyPoints = [
      [0.05, -2e6, 0.125, 0.05610471455960941],
      [0.125, 0, 0.125, 0.31585548594754975],
      [0.25, 2e6, -0.125, 0.8652893819040248],
    ];
    for (const [index, [amplitude, detuning_hz, phase_rad, population]] of ramseyPoints.entries()) {
      const path = `experiments/browser-python-ramsey-${index + 1}.lab.json`;
      const parameters = { amplitude, detuning_hz, phase_rad };
      const ramsey = await runSeededPythonPoint(path, `Browser Python Ramsey point ${index + 1}`, capturedRamsey.recipe, parameters);
      assert.deepEqual(ramsey.point, parameters);
      assert.deepEqual(driveRanges(ramsey), [[0, 16], [27, 16]]);
      assert(Math.abs(ramsey.metrics.population - population) < 1e-11, `Ramsey point ${index + 1} native population`);
    }
    console.log("Chrome edited and captured a Gaussian Ramsey program and matched three native-reference tone-shift points.");

    const pairPath = "routines/browser-python-independent-pair.py";
    await openPythonSource(pairPath);
    const devicePath = "devices/browser-python-independent-pair.json";
    const editedPair = await editPythonValue(pairPath, /\bwait\s*\(\s*right_port\s*,\s*(?<value>3)\s*,?\s*\)/, "4");
    await openPythonSettings();
    const select = '[aria-label="Python device profile"]';
    assert.equal(await evaluate(`document.querySelector(${JSON.stringify(select)})?.value`), devicePath);
    const chooseDevice = path => evaluate(`(() => {
      const field = document.querySelector(${JSON.stringify(select)});
      Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, "value").set.call(field, ${JSON.stringify(path)});
      field.dispatchEvent(new Event("change", { bubbles: true }));
    })()`);
    await chooseDevice("");
    await clickButton("Compile");
    await until(() => evaluate('document.querySelector(".pulse-compiler [role=alert]")?.textContent.includes("device has 1 carrier")'),
      "the two-qudit source rejected on the single-carrier device");
    await chooseDevice(devicePath);
    const capturedPair = await capturePython(editedPair);
    const pairOptions = capturedPair.recipe.routine.options;
    const profile = (await rpc("read_file", { path: devicePath })).text;
    assert.equal((await rpc("read_file", { path: pairOptions.target_profile })).text, profile);
    assert.equal(capturedPair.provenance.device_revision, sha256(profile));
    assert.deepEqual(pairOptions.drive_frequencies_hz, [4.8e9, 5.3e9]);
    assert.deepEqual(pairOptions.drive_scale_rad_per_ns, [0.9, 1.35]);
    assert.deepEqual(pairOptions.modes, [0, 1]);
    assert.equal(pairOptions.clock_ghz, 2.5);
    assert.equal(pairOptions.population_level, 3);
    // Native 0.35 CPU reference with the staged system profile, seed 391,
    // two levels per carrier, and 0.025 ns RK4. q0 is the low basis bit.
    const pairPoints = [
      [0.125, 0.25, [0.6615463326943727, 0.0741178493931252, 0.2377040981410888, 0.026631719771413882]],
      [0.05, 0.15, [0.9186787550280678, 0.035386340319416114, 0.04423117586446915, 0.0017037287880473312]],
      [0.25, 0.05, [0.22122465930592494, 0.0009257675878177006, 0.7746080401810302, 0.003241532925224655]],
    ];
    for (const [index, [left_amplitude, right_amplitude, expected]] of pairPoints.entries()) {
      const path = `experiments/browser-python-pair-${index + 1}.lab.json`;
      const parameters = { left_amplitude, right_amplitude };
      const pair = await runSeededPythonPoint(path, `Independent Python pair point ${index + 1}`, capturedPair.recipe, parameters);
      assert.deepEqual(pair.point, parameters);
      assert.deepEqual(pair.schedule.events.filter(event => event.operation === "drive")
        .map(event => [event.qudit, event.start_cycles, event.duration_cycles]), [[1, 0, 8], [0, 4, 12], [1, 12, 8]]);
      assert.equal(pair.populations.length, expected.length);
      expected.forEach((population, basis) => assert(Math.abs(pair.populations[basis] - population) < 1e-11,
        `Independent pair point ${index + 1}, basis population ${basis}`));
      assert.equal(pair.metrics.population, pair.populations[3]);
    }
    console.log("Chrome matched native timing and all four basis populations at three Python points on the staged two-carrier device.");

    const latestPairPath = "routines/browser-python-independent-pair-alap.py";
    await rpc("create_file", { path: latestPairPath, text: editedPair });
    await openPythonSource(latestPairPath);
    const latestPairDraft = await editPythonValue(latestPairPath, /schedule="(?<value>asap)"/, "alap");
    await until(() => evaluate(`[...document.querySelector(${JSON.stringify(select)})?.options ?? []]
      .some(option => option.value === ${JSON.stringify(devicePath)})`), "the ALAP two-carrier device profile");
    await chooseDevice(devicePath);
    const latestPair = await capturePython(latestPairDraft);
    const latestPairPoint = await rpc("get_point", { id: latestPair.preview.id, index: latestPair.preview.point_index });
    assert.equal(latestPair.recipe.routine.options.schedule, "alap");
    assert.deepEqual(driveRanges(latestPairPoint), [[0, 8], [8, 12], [12, 8]],
      "ALAP moves the independent 12-cycle drive from cycle 4 to cycle 8");

    const decoratorEditPath = "routines/user-decorator-edits.py";
    await rpc("create_file", { path: decoratorEditPath, text: editedPair });
    await openPythonSource(decoratorEditPath);
    await until(() => evaluate(`(() => {
      const selected = document.querySelector('.pulse-compiler-source button[aria-pressed=true][title]');
      const editor = (${compilerEditor})(${JSON.stringify(sourcePane)});
      return selected?.title === ${JSON.stringify(decoratorEditPath)} && editor?.getModel()?.getValue() === ${JSON.stringify(editedPair)};
    })()`), "the custom kernel loaded in the editor");
    await openPythonSettings();
    await until(() => evaluate(`[...document.querySelector(${JSON.stringify(select)})?.options ?? []]
      .some(option => option.value === ${JSON.stringify(devicePath)})`), "the device profile for a user kernel");
    await chooseDevice(devicePath);
    await until(() => evaluate(`document.querySelector(${JSON.stringify(select)})?.value === ${JSON.stringify(devicePath)} &&
      document.querySelector('button[data-command="compile"]')?.matches(':enabled') &&
      document.querySelector(${JSON.stringify(autoCompile)})?.matches(':enabled')`), "the user kernel and its Auto compile control");
    const wasAutoCompile = await evaluate(`document.querySelector(${JSON.stringify(autoCompile)}).checked`);
    if (!wasAutoCompile) await evaluate(`document.querySelector(${JSON.stringify(autoCompile)}).click()`);
    await clickButton("Compile");
    const decoratorResult = (draft, status) => until(async () => {
      const runs = await rpc("list_runs");
      return runs.find(run => run.action === "compile" && run.status === status &&
        run.files?.[decoratorEditPath]?.revision === sha256(draft));
    }, `the ${status} compile of edited decorator arguments`, 55_000);
    const initialDecorator = await decoratorResult(editedPair, "succeeded");
    assert.equal(initialDecorator.recipe.routine.options.schedule, "asap");
    const shortBudget = await editPythonValue(decoratorEditPath, /(?<value>schedule="asap")/,
      'schedule="alap", cache_size=4, max_duration_cycles=19');
    const budgetFailure = await decoratorResult(shortBudget, "failed");
    assert.match((await rpc("get_run", { id: budgetFailure.id })).error, /takes 20 cycles.*max_duration_cycles=19/);
    const validBudget = await editPythonValue(decoratorEditPath, /max_duration_cycles=(?<value>19)/, "20", shortBudget);
    const latestDecorator = await decoratorResult(validBudget, "succeeded");
    assert.equal(latestDecorator.recipe.routine.options.schedule, "alap");
    assert.equal(latestDecorator.recipe.routine.options.max_duration_cycles, 20);
    const decoratorPoint = await rpc("get_point", { id: latestDecorator.id, index: latestDecorator.point_index });
    assert.deepEqual(driveRanges(decoratorPoint), [[0, 8], [8, 12], [12, 8]]);
    if (!wasAutoCompile) await evaluate(`document.querySelector(${JSON.stringify(autoCompile)}).click()`);
    console.log("Chrome automatically recompiled an edited user kernel, enforced its duration limit, and recovered after the decorator was fixed.");

    const syncFixture = JSON.parse(await readFile(new URL("./native-python-sync.json", import.meta.url), "utf8"));
    const syncPath = "routines/browser-python-synchronized-pair.py";
    assert.equal(syncFixture.core_revision, revision);
    assert.equal(sha256(profile), syncFixture.profile_sha256);
    assert.equal(sha256((await rpc("read_file", { path: syncPath })).text), syncFixture.source_sha256);
    pythonRoute.hash = "/?" + new URLSearchParams({ source: syncPath });
    await navigate(pythonRoute.href);
    const editedSync = await editPythonValue(syncPath, /\bphase_rad\s*:\s*float\s*=\s*(?<value>0\.25)(?=\s*[,)]\s*)/, "0.5");
    const syncCapture = await capturePython(editedSync, { onPreview: async preview => {
      await hoverCodeLink(/\bwait\(left_port,/, /\bpulse\.wait\b/);
      await hoverCodeLink(/\bsync\(left_port, right_port\)/, /\bpulse\.sync\b/);
      await hoverCodeLink(/\bshift_frequency\(right_port\.tone,/, /\bpulse\.shift_frequency\b/);
      const captured = await rpc("read_artifact", { id: preview.id, name: "captured_mlir", index: preview.point_index });
      for (const [expression, operation] of [
        ["5.3e9 + detuning_hz", "arith.addf"], ["-detuning_hz", "arith.negf"], ["-phase_rad", "arith.negf"],
      ]) {
        const line = editedSync.split("\n").findIndex(text => text.includes(expression)) + 1;
        assert(line && captured.text.split("\n").some(row => row.includes(operation) && row.includes(`loc("${syncPath}":${line}:`)),
          `Captured arithmetic must link to the authored ${expression} on line ${line}`);
      }
      await evaluate(`(() => {
        const format = document.querySelector('#compiler-output select[aria-label="Compiler output"]');
        format.value = 'captured_mlir';
        format.dispatchEvent(new Event('change', { bubbles: true }));
      })()`);
      await until(() => withCodeLine(outputPane, /\barith\.addf\b/, (_editor, model) =>
        !/\bloc\(/.test(model.getValue())), "captured MLIR displays without inline source annotations");
      await movePointer(await codePointer(outputPane, /\barith\.addf\b/));
      await linkedCodeLine(sourcePane, /5\.3e9 \+ detuning_hz/);
      await leavePanes();
    } });
    assert.equal(syncCapture.recipe.parameters.phase_rad, 0.5);
    for (const [index, expected] of syncFixture.points.entries()) {
      const path = `experiments/browser-python-sync-${index + 1}.lab.json`;
      const point = await runSeededPythonPoint(path, `Synchronized Python pair point ${index + 1}`,
        syncCapture.recipe, expected.parameters);
      const controller = JSON.parse((await rpc("read_artifact", { id: point.runId, index: 0, name: "controller" })).text);
      const events = controller.events.map(({ kind, qudit, start_cycles, duration_cycles, frequency_hz, phase_rad }) =>
        [kind, qudit ?? null, start_cycles, duration_cycles, frequency_hz ?? null, phase_rad ?? null]);
      assert.deepEqual(events, expected.events);
      assert.equal(point.populations.length, expected.populations.length);
      for (const [basis, population] of expected.populations.entries()) {
        assert(Math.abs(point.populations[basis] - population) < 1e-11, `Synchronized pair point ${index + 1}, basis ${basis}`);
      }
    }
    console.log("Chrome matched native synchronization, absolute and relative tone updates, and all basis populations on a two-carrier kernel.");

    const savedReadoutProfile = "devices/browser-python-readout.json";
    const readoutPath = "routines/browser-python-readout.py";
    const probePath = "routines/browser-python-probe.py";
    await openPythonSource(readoutPath);
    const editedReadout = await editPythonValue(readoutPath, readoutCycles, "36");
    const readoutCapture = await capturePython(editedReadout);
    const profileText = (await rpc("read_file", { path: savedReadoutProfile })).text;
    assert.equal(readoutCapture.provenance.device_revision, sha256(profileText));
    assert.match(readoutCapture.mlir, /pulse\.readout /);
    assert.deepEqual(readoutCapture.recipe.routine.options.readout_frequencies_hz, [6.71e9]);
    assert.equal(readoutCapture.recipe.shots, 0);
    const measuredPoint = await runPythonCapture(readoutCapture.path);
    assert.deepEqual(measuredPoint.schedule.events.filter(event => event.operation === "readout")
      .map(event => [event.qudit, event.start_cycles, event.duration_cycles]), [[0, 16, 36]]);
    assert.deepEqual(measuredPoint.measurements, [{ readout: 0, qudit: 0, iteration: [], start_ns: 8, end_ns: 26 }]);

    pythonRoute.hash = "/?" + new URLSearchParams({ source: probePath });
    await navigate(pythonRoute.href);
    const editedProbe = await editPythonValue(probePath, /\bacquire\s*\(\s*probe_pulse\s*,\s*(?<value>4)\s*,/, "6");
    const probeCapture = await capturePython(editedProbe);
    assert.equal(probeCapture.provenance.device_revision, sha256(profileText));
    assert.match(probeCapture.mlir, /pulse\.probe /);
    assert.match(probeCapture.mlir, /pulse\.acquire /);
    assert.equal(probeCapture.recipe.routine.options.controller_export, false);
    const acquiredPoint = await runPythonCapture(probeCapture.path);
    assert.deepEqual(acquiredPoint.schedule.events.filter(event => event.operation === "probe")
      .map(event => [event.qudit, event.start_cycles, event.duration_cycles]), [[0, 16, 32]]);
    assert.deepEqual(acquiredPoint.measurements, [{ readout: 0, qudit: 0, iteration: [], start_ns: 11, end_ns: 19 }]);
    assert(acquiredPoint.artifacts.acquisition_windows);
    assert(!acquiredPoint.artifacts.controller);
    await until(() => evaluate('document.querySelector(\'[aria-label="Scheduled acquisition windows"] tbody\')?.textContent.includes("38 cycles")'),
      "the recorded 38-cycle Python acquisition window in Run");
    for (const point of [measuredPoint, acquiredPoint]) {
      // Pinned native exact CPU outcomes for the same preparation on this profile.
      const native = [0.7701511529340698, 0.22984884706593017];
      assert.equal(point.populations.length, native.length);
      assert.equal(point.branches.length, native.length);
      native.forEach((population, level) => {
        assert(Math.abs(point.populations[level] - population) < 1e-11);
        const branch = point.branches.find(item => item.levels[0] === level);
        assert(branch && Math.abs(branch.probability - population) < 1e-11);
      });
    }
    console.log("Chrome captured native-equivalent Python readout and probe timing, exact branches, and the recorded acquisition window.");

    const resetPath = "routines/browser-python-active-reset.py";
    const negativePath = "routines/browser-python-ground-conditional.py";
    const savedReset = (await rpc("read_file", { path: resetPath })).text;
    await rpc("create_file", { path: negativePath, text: savedReset });
    const resetPoints = [
      { sourcePath: resetPath, name: "Python active reset", edit: [readoutCycles, "36"],
        positive: true, end: 26, population: 0.0670989882377177 },
      { sourcePath: negativePath, name: "Python ground-conditioned drive", edit: [/\bif\s+(?<value>measured)\s*:/, "not measured"],
        positive: false, end: 24, population: 0.7751724065112888 },
    ];
    for (const { sourcePath, name, edit, positive, end, population } of resetPoints) {
      pythonRoute.hash = "/?" + new URLSearchParams({ source: sourcePath });
      await navigate(pythonRoute.href);
      const resetDraft = await editPythonValue(sourcePath, ...edit);
      await until(() => evaluate(`[...document.querySelector(${JSON.stringify(select)})?.options ?? []]
        .some(option => option.value === ${JSON.stringify(savedReadoutProfile)})`), "the dispersive device profile available to Python");
      await chooseDevice(savedReadoutProfile);
      const captured = await capturePython(resetDraft, { onPreview: positive ? async preview => {
        await hoverCodeLink(/\bif measured:/, /\bscf\.if\b/);
        const run = await rpc("get_run", { id: preview.id });
        const events = run.schedule.events.map((event, index) => ({ ...event, index }));
        await linkScheduleBar(events.find(event => event.operation === "drive" && event.start_cycles > 0),
          /\bdrive\(drive_line, square\(16, reset_amplitude\)\)/, /\bpulse\.drive\b.*start_cycles = 52 : i64/);
      } : undefined });
      assert.match(captured.mlir, /scf\.if/);
      const path = `experiments/browser-python-reset-${positive ? "excited" : "ground"}.lab.json`;
      const point = await runSeededPythonPoint(path, name, captured.recipe, { amplitude: 0.125, reset_amplitude: 0.25 });
      assert.deepEqual(point.measurements, [{ readout: 0, qudit: 0, iteration: [], start_ns: 8, end_ns: end }]);
      const artifact = await rpc("read_artifact", { id: point.runId, index: 0, name: "controller" });
      const drives = JSON.parse(artifact.text).events.filter(event => event.kind === "drive");
      assert.deepEqual(drives.map(event => [event.start_cycles, event.duration_cycles]), [[0, 16], [2 * end, 16]]);
      assert.equal(drives[1].conditions.length, 1);
      assert.equal(drives[1].conditions[0].test, "is_set");
      assert.equal(drives[1].conditions[0].arm, positive);
      assert(Math.abs(point.metrics.population - population) < 1e-11);
      for (const [level, expected] of [0.7701511529340697, 0.2298488470659302].entries()) {
        const branch = point.branches.find(item => item.levels[0] === level);
        assert(branch && Math.abs(branch.probability - expected) < 1e-11);
      }
    }
    console.log("Chrome captured both Python measurement-branch polarities and matched native correction timing and output populations.");

    const latestResetPath = "routines/browser-python-active-reset-alap.py";
    await rpc("create_file", { path: latestResetPath, text: savedReset });
    await openPythonSource(latestResetPath);
    const latestResetDraft = await editPythonValue(latestResetPath, /schedule="(?<value>asap)"/, "alap");
    await until(() => evaluate(`[...document.querySelector(${JSON.stringify(select)})?.options ?? []]
      .some(option => option.value === ${JSON.stringify(savedReadoutProfile)})`), "the ALAP reset device profile");
    await chooseDevice(savedReadoutProfile);
    const latestReset = await capturePython(latestResetDraft);
    assert.equal(latestReset.preview.recipe.routine.options.schedule, "alap");
    assert.equal(latestReset.recipe.routine.options.schedule, "alap");
    assert.match(latestReset.mlir, /scf\.if/);
    const latestPoint = await runPythonCapture(latestReset.path);
    assert.deepEqual(latestPoint.measurements, [{ readout: 0, qudit: 0, iteration: [], start_ns: 8, end_ns: 24 }]);
    assert.deepEqual(driveRanges(latestPoint), [[0, 16], [48, 16]]);
    const latestArtifact = await rpc("read_artifact", { id: latestPoint.runId, index: 0, name: "controller" });
    const correction = JSON.parse(latestArtifact.text).events.find(event => event.kind === "drive" && event.conditions?.length);
    assert(correction, "The ALAP controller program contains a conditional correction");
    assert.deepEqual([correction.start_cycles, correction.conditions[0].test, correction.conditions[0].arm], [48, "is_set", true]);
    console.log("Chrome compiled and ran the stock adaptive reset with ALAP, preserving its schedule policy and conditional correction.");

    const replyPath = "routines/browser-python-inverted-reply.py";
    pythonRoute.hash = "/?" + new URLSearchParams({ source: replyPath });
    await navigate(pythonRoute.href);
    const replyDraft = await editPythonValue(replyPath, readoutCycles, "34");
    const replyCapture = await capturePython(replyDraft);
    assert.match(replyCapture.mlir, /classical\.callable @invert__1 /);
    assert.match(replyCapture.mlir, /classical\.submit /);
    const handlers = { invert__1: { kind: "not_bit" } };
    assert.deepEqual(replyCapture.recipe.routine.options.classical_handlers, handlers);
    const portableReply = await rpc("export_browser_experiment", { path: replyCapture.path });
    assert.deepEqual(portableReply.recipe.routine.options.classical_handlers, handlers);
    const reply = await runPythonCapture(replyCapture.path);
    assert.deepEqual(reply.measurements, [{ readout: 0, qudit: 0, iteration: [], start_ns: 8, end_ns: 25 }]);
    const replyController = await rpc("read_artifact", { id: reply.runId, index: 0, name: "controller" });
    const replyDrives = JSON.parse(replyController.text).events.filter(event => event.kind === "drive");
    assert.deepEqual(replyDrives.map(event => [event.start_cycles, event.duration_cycles]), [[0, 16], [51, 16]]);
    assert.equal(replyDrives[1].conditions[0].test, "answer");
    assert.equal(replyDrives[1].conditions[0].arm, true);
    assert(Math.abs(reply.metrics.population - 0.7751724065112887) < 1e-11);
    for (const [level, probability] of [0.7701511529340697, 0.2298488470659302].entries()) {
      const branch = reply.branches.find(item => item.levels[0] === level);
      assert(branch && Math.abs(branch.probability - probability) < 1e-11);
      assert.deepEqual(branch.calls, [{ function: "invert__1", inputs: [[level]], answer: [[1 - level]], start_ns: 25, in_time: true }]);
    }
    console.log("Chrome captured the native Python bit reply, replayed its registered handler, and matched both replies and the correction timing.");

    const readoutLoopPath = "routines/browser-python-reset-threshold.py";
    const probeLoopPath = "routines/browser-python-probe-run-out.py";
    for (const [path, original, option] of [
      [readoutLoopPath, "routines/browser-python-retained-reset.py", "unroll_threshold=2"],
      [probeLoopPath, "routines/browser-python-retained-probe.py", 'loop_exit="run_out"'],
    ]) {
      const text = (await rpc("read_file", { path: original })).text.replace("unroll_threshold=0", option);
      assert(text.includes(option), `The retained reset fixture uses ${option}`);
      await rpc("create_file", { path, text });
    }
    const loopCases = [
      { source: readoutLoopPath, label: "Retained Python readout reset", edit: [repeatCount, "4"],
        times: [[8, 24], [40, 56], [72, 88], [104, 120]], levels: "0101",
        branchProbability: 0.04048387473636557, population: 0.054641598523981115, count: 4, acquisition: false },
      { source: probeLoopPath, label: "Retained Python probe reset", edit: [/\bacquire\s*\(\s*signal\s*,\s*(?<value>4)\s*,/, "6"],
        times: [[11, 19], [43, 51], [75, 83]], levels: "101",
        branchProbability: 0.05256614183090273, population: 0.05540432044314822, count: 3, acquisition: true },
    ];
    for (const { source, label, edit, times, levels, branchProbability, population, count, acquisition } of loopCases) {
      pythonRoute.hash = "/?" + new URLSearchParams({ source });
      await navigate(pythonRoute.href);
      const draft = await editPythonValue(source, ...edit);
      await until(() => evaluate(`[...document.querySelector(${JSON.stringify(select)})?.options ?? []]
        .some(option => option.value === ${JSON.stringify(savedReadoutProfile)})`), "the retained reset device profile");
      await chooseDevice(savedReadoutProfile);
      const capture = await capturePython(draft, { onPreview: acquisition ? undefined : async preview => {
        await hoverCodeLink(/\bfor _ in range\(/, /\bscf\.for\b/);
        await hoverCodeLink(/\bif measured:/, /\bscf\.if\b/);
        const run = await rpc("get_run", { id: preview.id });
        const events = run.schedule.events.map((event, index) => ({ ...event, index }));
        const secondRound = events.find(event => event.operation === "drive" && event.start_cycles === 112);
        await linkScheduleBar(secondRound, /\bdrive\(drive_line, square\(16, reset_amplitude\)\)/,
          /\bpulse\.drive\b.*start_cycles = 48 : i64/);
      } });
      assert.equal((capture.mlir.match(/\bscf\.for\b/g) ?? []).length, 1);
      assert.equal((capture.mlir.match(/\bscf\.if\b/g) ?? []).length, 1);
      assert.deepEqual(capture.recipe.routine.options.controller, acquisition ? undefined : { version: 2 });
      const path = `experiments/browser-python-retained-${acquisition ? "probe" : "readout"}.lab.json`;
      const point = await runSeededPythonPoint(path, label, capture.recipe, { amplitude: 0.125, reset_amplitude: 0.25 });
      assert.deepEqual(point.measurements.map(({ start_ns, end_ns, iteration }) => [start_ns, end_ns, iteration]),
        times.map(([start, end], index) => [start, end, [index]]));
      assert.equal(point.branches.length, 2 ** count);
      const branch = point.branches.find(item => item.levels.join("") === levels);
      assert(branch && Math.abs(branch.probability - branchProbability) < 1e-11);
      assert(Math.abs(point.metrics.population - population) < 1e-11);
      const scheduled = await rpc("read_artifact", { id: point.runId, index: 0, name: "scheduled_mlir" });
      assert.equal((scheduled.text.match(/\bscf\.for\b/g) ?? []).length, 1);
      assert.equal((scheduled.text.match(/\bscf\.if\b/g) ?? []).length, 1);
      if (acquisition) {
        const windows = await rpc("read_artifact", { id: point.runId, index: 0, name: "acquisition_windows" });
        assert.deepEqual(JSON.parse(windows.text).windows, [{ qudit: 0, end_cycles: 38, rounds: [{ trips: 3, shift_cycles: 64 }] }]);
        await until(() => evaluate('document.querySelector(\'[aria-label="Scheduled acquisition windows"] tbody\')?.textContent.includes("64 cycles/round")'),
          "the retained acquisition window in Run");
      } else {
        const controller = await rpc("read_artifact", { id: point.runId, index: 0, name: "controller" });
        const structured = JSON.parse(controller.text);
        assert.equal(structured.format, "cudaq-pulse.controller/2");
        const loop = structured.events[0];
        assert.deepEqual([loop.kind, loop.trips, loop.period_cycles], ["loop", 4, 64]);
        const correction = loop.body.find(event => event.kind === "play" && event.conditions?.length);
        assert.deepEqual([correction.start_cycles, correction.duration_cycles, correction.conditions[0].arm], [48, 16, true]);
      }
    }
    console.log("Chrome retained both Python reset loops and matched the native outcomes and acquisition timing by round.");
    await smokePythonScript({ url, navigate, clickButton, evaluate, until, rpc, editPythonValue });
    await smokePythonFlux({ url, navigate, clickButton, until, rpc, editPythonValue, capturePython });
    await smokePythonEnvelopes({ url, navigate, clickButton, until, rpc, editPythonValue, capturePython });
    await smokePythonFeedback({ url, navigate, clickButton, evaluate, until, rpc, editPythonValue, capturePython, linkScheduleBar });
    await smokePythonJointReadout({ url, navigate, rpc, until, editPythonValue, capturePython, revision });

    const calibratedSource = "routines/browser-python-calibrated-ramsey.py";
    await rpc("create_file", { path: calibratedSource, text: `import cudaq_pulse as pulse

@pulse.kernel(schedule="asap")
def calibrated_ramsey(
    q: pulse.Qudit,
    amplitude: float = 0.125,
    gain: float = 1.25,
    bias: float = -0.02,
    detuning_hz: float = 0.0,
    phase_rad: float = 0.125,
):
    port = get_drive_line(q)
    shift_frequency(port.tone, gain * detuning_hz - 1250000.0)
    drive(port, gaussian(16, gain * amplitude + bias, 4))
    wait(port, 11)
    shift_phase(port.tone, -(phase_rad - bias))
    drive(port, gaussian(16, gain * (amplitude + bias) - 0.01, 4))
` });
    pythonRoute.hash = "/?" + new URLSearchParams({ source: calibratedSource });
    await navigate(pythonRoute.href);
    const calibratedDraft = await editPythonValue(calibratedSource,
      /\bgain\s*\*\s*\(\s*amplitude\s*\+\s*bias\s*\)\s*-\s*(?<value>0\.01)\s*,\s*4\s*,?\s*\)/, "0.015");
    const calibrated = await capturePython(calibratedDraft);
    assert.deepEqual(calibrated.recipe.parameters, { amplitude: 0.125, gain: 1.25, bias: -0.02, detuning_hz: 0, phase_rad: 0.125 });
    for (const op of ["mulf", "addf", "subf", "negf"]) assert(calibrated.mlir.includes(`arith.${op} `));
    const sweepPath = "experiments/browser-python-calibrated-ramsey.lab.json";
    const amplitudes = [0.05, 0.125, 0.25];
    const detunings = [-2, 0, 2];
    const fixed = { gain: 1.25, bias: -0.02, phase_rad: 0.125 };
    await rpc("create_recipe", { path: sweepPath, recipe: {
      ...calibrated.recipe, name: "Browser Python calibrated Ramsey sweep", parameters: fixed,
      axes: [
        { name: "amplitude", type: "float", spacing: "values", values: amplitudes },
        { name: "detuning_hz", type: "float", unit: "MHz", spacing: "values", values: detunings },
      ],
    } });
    pythonRoute.hash = "/run?" + new URLSearchParams({ recipe: sweepPath });
    await navigate(pythonRoute.href);
    await until(() => evaluate(`document.querySelector("#run")?.dataset.recipe === ${JSON.stringify(sweepPath)}`),
      "the symbolic calibration sweep in Run");
    const sweep = await runPythonExperiment(sweepPath);
    assert.equal(sweep.completed_points, 9);
    // Native pinned SDK CPU results with the same five symbolic bindings.
    const populations = [
      0.022807850172058525, 0.023646426164838044, 0.023978570071862708,
      0.30499969985695613, 0.31753629675272865, 0.3225040301778471,
      0.8964121382794294, 0.9367815931162911, 0.9525225302773394,
    ];
    const frequencies = [4_996_250_000, 4_998_750_000, 5_001_250_000];
    const phases = [-0.46308625617596655, -0.2510287520586555, -0.03897124794134447];
    const pulseAmplitudes = [[0.0425, 0.0225], [0.13625, 0.11625], [0.2925, 0.2725]];
    for (const [index, expected] of populations.entries()) {
      const row = Math.floor(index / detunings.length);
      const column = index % detunings.length;
      const result = await rpc("get_point", { id: sweep.id, index });
      assert.deepEqual(result.point, { amplitude: amplitudes[row], detuning_hz: detunings[column] * 1e6, ...fixed });
      assert.deepEqual(driveRanges(result), [[0, 16], [27, 16]]);
      assert(Math.abs(result.metrics.population - expected) < 1e-11);
      const artifact = await rpc("read_artifact", { id: sweep.id, index, name: "controller" });
      const drives = JSON.parse(artifact.text).events.filter(event => event.kind === "drive");
      assert.equal(drives.length, 2);
      for (const [pulse, event] of drives.entries()) {
        assert.equal(event.frequency_hz, frequencies[column]);
        assert(Math.abs(event.phase_rad - (pulse === 0 ? 0 : phases[column])) < 1e-11);
        assert(Math.abs(event.waveform.params.amplitude - pulseAmplitudes[row][pulse]) < 1e-11);
      }
    }
    console.log("Chrome preserved symbolic Python arithmetic and matched nine native calibration points with fixed and swept bindings.");

    const registerFile = "routines/browser-python-four-carrier.py";
    const calibrationFile = "calibrations/current.py";
    const calibration = `"""Calibration snapshot for the independent carrier fixture."""
GAIN = 1.25
BIAS = -0.02
DETUNING = 250000.0
PHASE = 0.125
`;
    const fourCarrierDevice = "devices/browser-python-four-carrier.json";
    await rpc("import_browser_device_profile", { path: fourCarrierDevice, text: JSON.stringify({
      format: "cudaq-pulse.system/1", name: "Four independent transmons", clock_ghz: 2.5,
      model: { kind: "transmon" }, layout: [3, 1, 0, 2], qudits: [
        {"index": 0, "frequency_hz": 4800000000.0, "t1_us": 0, "t2_star_us": 0, "drive": {"kind": "drive", "amplitude_scale_rad_per_ns": 0.9}},
        {"index": 1, "frequency_hz": 5300000000.0, "t1_us": 0, "t2_star_us": 0, "drive": {"kind": "drive", "amplitude_scale_rad_per_ns": 1.35}},
        {"index": 2, "frequency_hz": 4200000000.0, "t1_us": 0, "t2_star_us": 0, "drive": {"kind": "drive", "amplitude_scale_rad_per_ns": 0.8}},
        {"index": 3, "frequency_hz": 5900000000.0, "t1_us": 0, "t2_star_us": 0, "drive": {"kind": "drive", "amplitude_scale_rad_per_ns": 1.2}},
      ],
    }) });
    await rpc("create_file", { path: registerFile, text: `import cudaq_pulse as pulse
from calibrations.current import GAIN, BIAS, DETUNING, PHASE as FRAME_OFFSET


@pulse.kernel(schedule="asap")
def independent_register(
    a: pulse.Qudit, b: pulse.Qudit, c: pulse.Qudit, d: pulse.Qudit, amplitude: float = 0.125,
):
    a_port = get_drive_line(a)
    b_port = get_drive_line(b)
    c_port = get_drive_line(c)
    d_port = get_drive_line(d)
    drive(a_port, square(8, GAIN * amplitude + BIAS))
    wait(b_port, 2)
    drive(b_port, gaussian(12, amplitude, 3))
    shift_frequency(c_port.tone, DETUNING)
    drive(c_port, square(6, amplitude + BIAS))
    shift_phase(d_port.tone, FRAME_OFFSET)
    wait(d_port, 3)
    drive(d_port, square(9, amplitude))
    wait(a_port, 4)
    drive(a_port, square(8, GAIN * amplitude))
` });
    pythonRoute.hash = "/?" + new URLSearchParams({ source: registerFile });
    await navigate(pythonRoute.href);
    const registerDraft = await editPythonValue(registerFile, /\bwait\s*\(\s*b_port\s*,\s*(?<value>2)\s*,?\s*\)/, "4");
    await until(() => evaluate(`Boolean(document.querySelector(${JSON.stringify(select)})?.querySelector(
      'option[value="devices/browser-python-four-carrier.json"]'))`), "the four-carrier Python device");
    await chooseDevice(fourCarrierDevice);
    await clickButton("Compile");
    await until(() => evaluate(`document.querySelector(".pulse-compiler [role=alert]")?.textContent.includes("calibrations.current")`),
      "an actionable error for the missing saved module");
    await rpc("create_file", { path: calibrationFile, text: calibration });
    const capturedRegister = await capturePython(registerDraft);
    assert.deepEqual(capturedRegister.provenance.imports, [{ path: calibrationFile, revision: sha256(calibration) }]);
    assert.deepEqual(capturedRegister.recipe.parameters, { amplitude: 0.125 });
    assert.deepEqual(capturedRegister.recipe.routine.options.modes, [0, 1, 2, 3]);
    assert.equal(capturedRegister.recipe.routine.options.population_level, 15);
    // Native CPU reference with the same calibration module, device layout, and pulse schedule.
    const registerPopulations = [
      [
        0.9450064536666364, 0.000992723473221552, 0.008928958802004328, 9.379816359932629e-06,
        0.0049158939708434215, 5.164116412626548e-06, 4.644816400343297e-05, 4.879351085309743e-08,
        0.039472618702568, 4.146574341916986e-05, 0.00037295976640321803, 3.9179194296064833e-07,
        0.00020533532606535574, 2.1570349785485732e-07, 1.9401250212041695e-06, 2.038089400141666e-09,
      ],
      [
        0.6451659325667153, 0.008368188426592794, 0.03939312005737931, 0.0005109523530870046,
        0.02136332113528945, 0.000277095066277359, 0.0013044208198780705, 1.6919119050651212e-05,
        0.255400759228882, 0.0033127007651394514, 0.015594488587218793, 0.00020226985397359397,
        0.008457062227344879, 0.00010969316048139053, 0.0005163788893575534, 6.697743332706091e-06,
      ],
      [
        0.10201486737723388, 0.006562851473179843, 0.028261532729162275, 0.0018181295126389106,
        0.014453375307601928, 0.0009298189242711943, 0.004004068699332327, 0.0002575909623981715,
        0.5424161314607093, 0.03489487948676796, 0.15026742298151355, 0.009667049550472026,
        0.07684903292020945, 0.004943875368115273, 0.021289754296349335, 0.0013696189500444116,
      ],
    ];
    const registerTiming = [
      [3, 0, 8, 5_900_000_000],
      [1, 4, 12, 5_300_000_000],
      [0, 0, 6, 4_800_250_000],
      [2, 3, 9, 4_200_000_000],
      [3, 12, 8, 5_900_000_000],
    ];
    const registerSweep = "experiments/browser-python-four-carrier.lab.json";
    const values = [0.05, 0.125, 0.25];
    await rpc("create_recipe", { path: registerSweep, recipe: {
      ...capturedRegister.recipe, name: "Browser Python four-carrier calibration sweep",
      parameters: {}, axes: [{ name: "amplitude", type: "float", spacing: "values", values }],
    } });
    pythonRoute.hash = "/run?" + new URLSearchParams({ recipe: registerSweep });
    await navigate(pythonRoute.href);
    await until(() => evaluate(`document.querySelector("#run")?.dataset.recipe === ${JSON.stringify(registerSweep)}`),
      "the four-carrier calibration sweep in Run");
    const registerRun = await runPythonExperiment(registerSweep);
    assert.equal(registerRun.completed_points, values.length);
    for (const [index, amplitude] of values.entries()) {
      const point = await rpc("get_point", { id: registerRun.id, index });
      assert.deepEqual(point.point, { amplitude });
      assert.equal(point.populations.length, 16);
      point.populations.forEach((population, basis) => {
        assert(Math.abs(population - registerPopulations[index][basis]) < 1e-11);
      });
      assert.equal(point.metrics.population, point.populations[15]);
      const artifact = await rpc("read_artifact", { id: registerRun.id, index, name: "controller" });
      const drives = JSON.parse(artifact.text).events.filter(event => event.kind === "drive");
      assert.deepEqual(drives.map(event => [event.qudit, event.start_cycles, event.duration_cycles, event.frequency_hz]), registerTiming);
      assert(Math.abs(drives[0].waveform.params.amplitude - (1.25 * amplitude - 0.02)) < 1e-11);
      assert(Math.abs(drives.at(-1).waveform.params.amplitude - 1.25 * amplitude) < 1e-11);
    }
    console.log("Chrome compiled a Python draft with a saved calibration module and matched all 16 native basis populations across three four-carrier sweep points.");
  } else {
    assert(!await evaluate('[...document.querySelectorAll(".pulse-compiler button")].some(button => button.textContent.trim() === "Run Python script")'));
  }

  assert(served.has(base + "engine/pulse_engine.wasm"), "Chrome did not fetch the packaged WebAssembly engine");
  await smokeCompilerLayout({ url, openWorkspace, navigate, rpc, evaluate, until, clickButton, page, python });
  await cdp("Browser.setDownloadBehavior", { behavior: "allow", downloadPath: profile });
  await smokeBrowserWorkspaceEntry({ url, openWorkspace, navigate, rpc, evaluate, until, clickButton, downloadDirectory: profile });
  await smokePhoneLayout({ url, openWorkspace, evaluate, until, page });
  await smokeBrowserTour({ url, openWorkspace, evaluate, until, page });
  for (const family of ["transmons", "neutral-atoms", "cat-qubits"]) {
    assert(served.has(`${base}starter/packs/${family}.json`), `Chrome did not load the ${family} starter pack`);
  }
  assert(!requests.some(({ method, path }) => method !== "GET" || /(?:^|\/)api(?:\/|$)/.test(path)), "The static runtime attempted a host API request");
  assert.deepEqual([...exceptions.values()], []);
  console.log(`Chrome ran ${job.points} WebAssembly sweep points at ${base}, verified calibrated graph preview, device setup, checkpoints, seeded feedback, adaptive waits, compile-only transport inspection, and starter workspaces.`);
} catch (error) {
  console.error(stderr);
  throw error;
} finally {
  if (chrome.pid && chrome.exitCode === null && chrome.signalCode === null) {
    const stopped = once(chrome, "exit");
    chrome.kill();
    await Promise.race([stopped, delay(3000).then(() => chrome.kill("SIGKILL"))]);
  }
  await new Promise(done => {
    server.close(done);
    server.closeAllConnections();
  });
  await rm(profile, { recursive: true, force: true });
}
