// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { installVisualEditor } from "./visual.js";
import { rpcBody } from "./workspace-context.js";

let files = [];
let recipes = [];
let active;
let visualExecution = false;
let request = 0;
const pending = new Map();
const pendingRpc = new Map();
const browserRuntime = new URLSearchParams(window.location.search).get("runtime") === "browser";
let selectedRecipe;
const runId = /^(?:[a-f0-9]{32}|[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12})$/;

async function rpc(method, params = {}) {
  if (browserRuntime) {
    if (window.parent === window) throw new Error("Open Pulse Builder from Compiler Explorer.");
    return new Promise((resolve, reject) => {
      const id = ++request;
      const timeout = setTimeout(() => {
        pendingRpc.delete(id);
        reject(new Error("Pulse Lab did not respond."));
      }, 30000);
      pendingRpc.set(id, reply => {
        clearTimeout(timeout);
        if (reply.error) reject(new Error(reply.error));
        else resolve(reply.result);
      });
      tell("rpc", {method, params}, id);
    });
  }
  const response = await fetch("/api", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: rpcBody(method, params),
  });
  const data = await response.json();
  if (!response.ok || data.error) throw new Error(data.error?.message || "Pulse Lab request failed.");
  return data.result;
}

function tell(action, payload, id) {
  window.parent.postMessage({channel: "pulse-builder", action, payload, request: id}, window.location.origin);
}

function useDraft(payload) {
  if (window.parent === window) return false;
  return new Promise(resolve => {
    const id = ++request;
    const timeout = setTimeout(() => {
      pending.delete(id);
      resolve(false);
    }, 15000);
    pending.set(id, accepted => {
      clearTimeout(timeout);
      resolve(accepted);
    });
    tell("draft", payload, id);
  });
}

async function refresh() {
  [files, recipes] = await Promise.all([rpc("list_files"), rpc("list_recipes")]);
}

async function graphFor(source) {
  if (source?.endsWith(".pulse.json")) {
    if (!files.some(item => item.path === source)) await refresh();
    return files.some(item => item.path === source) ? {path: source} : null;
  }
  if (!source || !/\.(py|rs|mlir)$/i.test(source)) return null;
  try {
    const file = await rpc("read_file", {path: source + ".pulsemap.json"});
    const link = JSON.parse(file.text);
    if (link.source === source) {
      if (!files.some(item => item.path === link.path)) await refresh();
      if (files.some(item => item.path === link.path)) return link;
    }
  } catch { /* Handwritten source has no visual mapping. */ }
  return null;
}

function status(message, error = false) {
  const target = document.querySelector(".visual-feedback");
  if (!target) return;
  target.textContent = message;
  target.dataset.error = String(error);
  target.hidden = !message;
}

const root = document.getElementById("visual-view");
const historyHost = window.frameElement;

// The frame shares the Console origin. Replay must finish before the global history moves the entry.
function requestHistory(action, session, detail = {}) {
  return historyHost?.dispatchEvent(new CustomEvent("pulse-builder-history", {
    detail: {action, session, ...detail}, cancelable: true,
  })) === false;
}

const builder = installVisualEditor(root, {
  rpc, status, refresh, files: () => files, recipes: () => recipes, activeProgram: () => active,
  languages: browserRuntime ? ["mlir"] : undefined,
  graphRoutines: () => visualExecution,
  visualContext: path => {
    const matching = recipes.filter(item => item.kind === "visual" && item.source === path);
    const recipe = matching.find(item => item.path === selectedRecipe) ?? (matching.length === 1 ? matching[0] : null);
    return recipe ? {recipe_path: recipe.path} : {};
  },
  openSource: path => tell("open-source", path),
  registerRoutine: (path, metadata) => tell("register", {
    path,
    entry: metadata?.entry,
    language: metadata?.language,
    kind: metadata?.kind,
    routine_options: metadata?.routine_options,
    parameters: metadata?.parameters,
  }),
  openRun: id => tell("open-run", id),
  onUseSource: useDraft,
  onCompiled: run => tell("compiled", run.id),
  onSaved: saved => tell("graph-saved", saved),
  graphHistory: historyHost ? {
    reset: session => requestHistory("reset", session),
    record: (session, before, after) => requestHistory("record", session, {before, after}),
    move: (session, offset) => requestHistory(offset < 0 ? "undo" : "redo", session),
  } : undefined,
});
window.addEventListener("pulse-console-history", event => {
  const {action, session, draft, ...history} = event.detail;
  if (action === "state") builder.setSharedHistory(session, history);
  else if (action === "apply" && builder.restoreSharedDraft(session, draft)) event.preventDefault();
});
builder.setEmbedded(true);
let sourceRequest = 0;
let desiredSource;
let desiredRecording;
let workingPath;
let initialized = false;
let receiveInitialContext;
const initialContext = new Promise(resolve => { receiveInitialContext = resolve; });

function showContext(source, linked) {
  const context = document.getElementById("pulse-builder-context");
  const separate = Boolean(source && builder.path && linked?.path !== builder.path);
  context.hidden = !separate;
  context.textContent = separate ? `The editor is open to ${source}. Builder changes apply to the graph shown here.` : "";
}

async function selectSource(source, recording) {
  const generation = ++sourceRequest;
  try {
    if (recording?.id && runId.test(recording.id)) {
      if (!builder.snapshot) workingPath = builder.path;
      const run = await rpc("get_run", {id: recording.id});
      if (!run.visual_source?.path || generation !== sourceRequest) return;
      const point = Number.isInteger(recording.point) && run.status === "succeeded" && run.results?.some(item => item.index === recording.point)
        ? await rpc("get_point", {id: run.id, index: recording.point})
        : null;
      if (generation !== sourceRequest) return;
      await builder.open(run.visual_source.path, {
        snapshot: run.id, operation: recording.operation,
        run: point?.schedule ? {...run, schedule: point.schedule} : run,
        current: () => generation === sourceRequest,
      });
      if (generation === sourceRequest) showContext(undefined);
      return;
    }
    if (selectedRecipe && !recipes.some(item => item.path === selectedRecipe)) await refresh();
    if (generation !== sourceRequest) return;
    const linked = await graphFor(source);
    if (generation !== sourceRequest) return;
    const next = linked?.path ?? (builder.snapshot ? workingPath : null);
    if (next && (next !== builder.path || builder.snapshot) && !builder.dirty) {
      await builder.open(next, {current: () => generation === sourceRequest});
    }
    if (generation === sourceRequest) showContext(source, linked);
  } catch (error) {
    status(error.message, true);
  }
}

window.addEventListener("message", async event => {
  if (event.source !== window.parent || event.origin !== window.location.origin || event.data?.channel !== "pulse-console") return;
  const {action, source, recipe, theme, fontScale, request, accepted, snapshot, operation, point} = event.data;
  if (action === "draft-result" && pending.has(request)) {
    pending.get(request)(accepted === true);
    pending.delete(request);
  } else if (action === "rpc-result" && pendingRpc.has(request)) {
    pendingRpc.get(request)(event.data);
    pendingRpc.delete(request);
  } else if (action === "context") {
    const recipeChanged = recipe !== selectedRecipe;
    selectedRecipe = recipe;
    document.documentElement.dataset.theme = theme === "nvidia-light" || theme === "nvidia-retro" ? "light" : "dark";
    document.documentElement.dataset.appearance = theme ?? "nvidia";
    const scale = [0.875, 1, 1.125].includes(fontScale) ? fontScale : 1;
    document.documentElement.style.fontSize = `${scale * 100}%`;

    const recording = snapshot ? {
      id: snapshot,
      operation,
      point: typeof point === "string" && /^\d+$/.test(point) ? Number(point) : undefined,
    } : null;
    const selectionChanged = source !== desiredSource || recording?.id !== desiredRecording?.id ||
      recording?.operation !== desiredRecording?.operation || recording?.point !== desiredRecording?.point;
    desiredSource = source;
    desiredRecording = recording;
    receiveInitialContext();
    if (initialized && (selectionChanged || recipeChanged)) await selectSource(source, recording);
  }
});

window.addEventListener("beforeunload", event => {
  if (builder.dirty) event.preventDefault();
});

async function start() {
  try {
    const [workspace, capabilities] = await Promise.all([rpc("workspace"), rpc("capabilities"), refresh()]);
    visualExecution = Boolean(capabilities.routine_adapters?.visual);
    if (window.parent !== window) await initialContext;
    const recipe = recipes.find(item => item.path === (selectedRecipe ?? workspace.default_recipe));
    const startingSource = desiredSource || recipe?.source;
    active = await graphFor(startingSource);
    await builder.present();
    initialized = true;
    if (desiredRecording || (desiredSource && desiredSource !== startingSource)) await selectSource(desiredSource, desiredRecording);
    else showContext(startingSource, active);
    window.addEventListener("focus", () => builder.detectChanges());
  } catch (error) {
    status(error.message, true);
  }
}
start();
