// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { coordinates, formatValue, metricKeys, plannedConditions, scheduleEvents, showFit, showSweep, showTimeline } from "./charts.js";
import { installVisualEditor } from "./visual.js";
import { waveformViewer } from "./waveforms.js";
import { installSourceEditor } from "./editor.js";
import { installCompilerOutput } from "./compiler-output.js";
import { rpcBody, scopedUrl } from "./workspace-context.js";

const byId = id => document.getElementById(id);
const find = selector => document.querySelector(selector);
const findAll = selector => [...document.querySelectorAll(selector)];
const phases = new Set(["pending", "queued", "running", "cancel_requested", "cancelling"]);
const generatedMetadata = new Map();
const successfulCompiles = new Map();
let visualEditor;
let sourceEditor;
let compilerOutput;
const state = {
  workspace: null, capabilities: null, files: [], recipes: [], recipe: null, recipeDraft: null,
  editAxes: false, recipeDirty: false, file: null, fileDirty: false,
  view: "source", runs: [], run: null, point: null, event: null,
  metric: null, slices: {}, compare: null, proposal: null, messages: [], artifact: null,
  busy: false, poll: null, chartCleanup: null, fitCleanup: null, hardwarePreflight: null,
  compilerRecipe: null, compilerRecords: new Map(), compilerSnapshot: null,
  compileRequest: null, autoTimer: null, autoPending: false, builderExpanded: true,
};

function el(tag, classes, text) {
  const item = document.createElement(tag);
  if (classes) item.className = classes;
  if (text !== undefined) item.textContent = text;
  return item;
}

function button(label, handler, classes = "button small") {
  const item = el("button", classes, label);
  item.type = "button";
  item.addEventListener("click", handler);
  return item;
}

function option(value, label, selected = false) {
  return new Option(label, String(value), selected, selected);
}

function status(message, isError = false) {
  const item = byId("status-message");
  item.textContent = message;
  item.classList.toggle("error-text", isError);
}

function feedback(id, message, isError = false) {
  const target = byId(id);
  target.hidden = !message;
  target.textContent = message || "";
  target.dataset.error = String(isError);
}

async function rpc(method, params = {}) {
  const response = await fetch("/api", {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: rpcBody(method, params),
  });
  let data;
  try {
    data = await response.json();
  } catch {
    throw new Error("The Pulse Lab service returned an invalid response (" + response.status + ").");
  }
  if (!response.ok || data.error) throw new Error(data.error?.message || data.error || "Request failed (" + response.status + ").");
  return data.result;
}

async function work(action) {
  if (state.busy) return;
  state.busy = true;
  updateButtons();
  try {
    return await action();
  } catch (error) {
    status(error.message, true);
  } finally {
    state.busy = false;
    updateButtons();
  }
}

function showView(view) {
  state.view = view;
  findAll("[data-view]").forEach(item => item.setAttribute("aria-pressed", String(item.dataset.view === view)));
  byId("program-tab").setAttribute("aria-pressed", String(view === "source" || view === "visual"));
  ["experiment", "source", "controller"].forEach(name => { byId(name + "-view").hidden = name !== view; });
  placeBuilder();
  findAll(".header-menu[open]").forEach(menu => { menu.open = false; });
  placeInspector();
  if (view === "experiment") {
    renderResults();
    renderInspector(null);
  }
  if (view === "controller") renderSchedule();
  if (view === "source") renderCompilerOutput();
}

function placeBuilder() {
  const embedded = state.view === "source";
  const root = byId("visual-view");
  const target = byId(embedded ? "compiler-visual-slot" : "visual-home");
  if (root.parentNode !== target) target.append(root);
  const expanded = embedded && state.builderExpanded && !state.file?.snapshot;
  target.hidden = embedded && !expanded;
  byId("builder-resize").hidden = !expanded;
  byId("compiler-left").classList.toggle("builder-collapsed", !expanded);
  const toggle = byId("toggle-builder");
  toggle.hidden = Boolean(state.file?.snapshot);
  toggle.setAttribute("aria-expanded", String(expanded));
  toggle.textContent = expanded ? "Collapse" : "Show";
  const visible = expanded || state.view === "visual";
  const wasHidden = root.hidden;
  root.hidden = !visible;
  visualEditor?.setEmbedded?.(embedded);
  if (visible && (wasHidden || !root.childElementCount || !visualEditor?.path)) visualEditor?.present();
}

function placeInspector() {
  const panel = byId("inspector-section");
  const slot = state.view === "controller" ? byId("controller-inspector") : byId("sweep-inspector");
  if (panel.parentNode !== slot) slot.append(panel);
  const context = scheduleContext();
  panel.hidden = (state.view !== "controller" && state.view !== "experiment") ||
    !(context.point || (state.view === "controller" && state.event !== null));
  byId("sweep-point-link").hidden = !context.point;
}

function showAssistant(open) {
  const trigger = find("[data-side=agent]");
  trigger.setAttribute("aria-expanded", String(open));
  trigger.hidden = open;
  byId("agent-drawer").hidden = !open;
  if (open) byId("agent-prompt").focus();
  else trigger.focus();
}

function renderExperimentChoices() {
  const select = byId("experiment-select");
  select.replaceChildren(...state.recipes.map(recipe => option(recipe.path, recipe.name || recipe.path)));
  if (!state.recipes.length) select.append(option("", "No experiments"));
  if (state.recipe && state.recipes.some(recipe => recipe.path === state.recipe.path)) select.value = state.recipe.path;
  select.disabled = !state.recipes.length;
}

function updateButtons() {
  ["validate", "compile", "run"].forEach(id => { byId(id).disabled = state.busy || !state.recipe; });
  byId("refresh-workspace").disabled = state.busy;
  byId("experiment-select").disabled = state.busy || !state.recipes.length;
  updateCompilerControls();
  byId("save-recipe").disabled = state.busy || !state.recipeDirty;
  byId("save-file").disabled = state.busy || !state.fileDirty || Boolean(state.file?.snapshot);
  byId("reload-file").disabled = state.busy || !state.file || Boolean(state.file.snapshot);
  byId("register-routine").disabled = state.busy || !state.file || state.fileDirty || Boolean(state.file.snapshot) || state.file.path.endsWith(".lab.json");
  byId("send-agent").disabled = state.busy || !state.recipe;
}

function renderWorkspace() {
  byId("project-name").textContent = state.workspace.name || "Pulse Lab project";
  byId("status-project").textContent = state.workspace.root || state.workspace.name || "Pulse Lab";
  const environment = state.workspace.environment ?? {};
  const label = typeof environment === "string" ? environment : environment.name ?? environment.profile ?? "Local simulator";
  byId("environment").lastElementChild.textContent = label;
  byId("environment").dataset.ready = "true";
  const properties = typeof environment === "object" ? Object.entries(environment) : [];
  const adapters = Object.entries(state.capabilities?.routine_adapters ?? {});
  const environmentDetails = byId("environment-details");
  environmentDetails.replaceChildren(el("h2", "", "Project environment"));
  if (properties.length) environmentDetails.append(fieldList(properties));
  if (adapters.length) environmentDetails.append(el("h2", "", "Routine adapters"), fieldList(adapters.map(([kind, adapter]) => [kind, adapter.execution])));
  renderFileTree();
  renderHistory();
  renderExperimentChoices();
  renderCompilerFiles();
}

function renderFileTree() {
  const target = byId("file-tree");
  const nodes = [];
  const recipes = new Map(state.recipes.map(recipe => [recipe.path, recipe.name]));
  let previousFolder = "";
  for (const item of state.files.filter(file => !file.path.endsWith(".pulsemap.json")).sort((a, b) => a.path.localeCompare(b.path))) {
    const pieces = item.path.split("/");
    const folder = pieces.slice(0, -1).join("/");
    const file = pieces.at(-1);
    if (folder && folder !== previousFolder) nodes.push(el("div", "tree-folder", "▾ " + folder));
    previousFolder = folder;
    const isRecipe = recipes.has(item.path);
    const isVisual = item.path.endsWith(".pulse.json");
    const label = isRecipe ? "Open experiment " + (recipes.get(item.path) || file) : isVisual ? "Open visual program " + item.path : "Open " + item.path;
    const artifact = /\.(?:packed|mlirbc)$/i.test(file);
    const row = button("", () => work(() => {
      if (isRecipe) return openRecipe(item.path);
      if (isVisual) {
        return awaitVisualFile(item.path);
      }
      if (artifact) return registerRoutine(item.path);
      return openSource(item.path);
    }), "tree-row");
    const marker = isRecipe ? "◇" : isVisual ? "∿" : file.endsWith(".py") ? "Py" : file.endsWith(".rs") ? "Rs" : file.endsWith(".mlir") ? "IR" : "·";
    row.title = item.path;
    row.setAttribute("aria-label", label);
    const selected = (isRecipe && state.view === "experiment" && state.recipe?.path === item.path) ||
      (isVisual && state.view === "visual" && visualEditor?.path === item.path) ||
      (state.view === "source" && state.file?.path === item.path && !state.file.snapshot);
    row.setAttribute("aria-current", String(selected));
    row.append(el("span", "file-icon", marker), el("span", "", file));
    nodes.push(row);
    if (isRecipe || isVisual) {
      const raw = button("", () => work(() => openSource(item.path)), "tree-row raw-recipe");
      raw.setAttribute("aria-label", "Edit " + item.path + " as source");
      raw.append(el("span", "file-icon", "{}"), el("span", "", isVisual ? "Program JSON" : "Recipe source"));
      nodes.push(raw);
    }
  }
  if (!nodes.length) nodes.push(el("p", "quiet", "No project files"));
  target.replaceChildren(...nodes);
}

async function awaitVisualFile(path, options) {
  try {
    await visualEditor.open(path, options);
    showView("visual");
    renderFileTree();
  } catch (error) {
    status(error.message, true);
  }
}

function renderHistory() {
  const target = byId("run-history");
  const history = state.runs.map(run => {
    const item = button("", () => work(async () => {
      await openRun(run.id);
      showView("experiment");
    }), "run-row");
    const indicator = el("span", "run-state");
    indicator.dataset.status = run.status;
    const title = el("span", "", shortId(run.id));
    title.append(el("small", "", (run.recipe?.name ?? run.recipe_path ?? run.action ?? "Run") +
      (run.editor_draft ? " · Editor draft" : "") + " · " + run.status));
    item.append(indicator, title);
    item.setAttribute("aria-current", String(run.id === state.run?.id));
    return item;
  });
  target.replaceChildren(...(history.length ? history : [el("p", "quiet", "No saved runs")]));
}

async function refreshWorkspace(detectChanges = false) {
  const [workspace, fileResult, recipeResult, runResult, capabilities] = await Promise.all([
    rpc("workspace"), rpc("list_files"), rpc("list_recipes"), rpc("list_runs"), rpc("capabilities"),
  ]);
  state.workspace = workspace;
  state.capabilities = capabilities;
  state.files = Array.isArray(fileResult) ? fileResult : fileResult.files;
  state.recipes = Array.isArray(recipeResult) ? recipeResult : recipeResult.recipes;
  state.runs = Array.isArray(runResult) ? runResult : runResult.runs;
  renderWorkspace();
  if (!state.recipe && state.recipes.length) {
    const initial = state.recipes.find(recipe => recipe.path === workspace.default_recipe);
    await openRecipe((initial ?? state.recipes[0]).path, false);
  }
  if (!state.recipe && !state.run && state.runs.length) await openRun(state.runs[0].id);
  if (state.view === "source" && !state.file) {
    const path = state.recipe?.recipe.routine?.source;
    const first = state.files.find(file => /\.(?:py|rs|mlir)$/i.test(file.path));
    const initial = path && !/\.(?:packed|mlirbc)$/i.test(path) ? path : first?.path;
    if (initial) await openSource(initial);
    else placeBuilder();
  } else if (state.file) {
    await prepareCompilerRecipe();
  }
  status(state.recipe ? "Workspace ready" : "No experiment recipe was found in this project.");
  if (detectChanges) await detectExternalChanges();
}

async function detectExternalChanges() {
  if (state.view === "visual" || state.view === "source" && state.builderExpanded) await visualEditor?.detectChanges();
  if (state.recipe && state.recipes.some(recipe => recipe.path === state.recipe.path)) {
    const saved = await rpc("read_recipe", { path: state.recipe.path });
    if (saved.revision !== state.recipe.revision) {
      dismissHardware();
      if (state.recipeDirty) {
        feedback("recipe-feedback", "The recipe changed on disk. Save conflicts must be resolved before applying this draft.", true);
      } else {
        state.recipe = saved;
        state.recipeDraft = null;
        renderRecipe();
        feedback("recipe-feedback", "Reloaded recipe edits from disk.");
      }
    }
  }
  if (state.file && !state.file.snapshot && state.files.some(file => file.path === state.file.path)) {
    const saved = await rpc("read_file", { path: state.file.path });
    if (saved.revision !== state.file.revision) {
      dismissHardware();
      if (state.fileDirty) {
        feedback("file-feedback", "The file changed on disk. Keep a copy of your draft before reloading.", true);
      } else {
        state.file = { ...saved, snapshot: null };
        byId("editor").value = saved.text;
        updateLineNumbers();
        sourceEditor?.refresh(saved.path);
        feedback("file-feedback", "Reloaded source edits from disk.");
        queueAutoCompile();
      }
    }
  }
}

function addField(parent, title, name, value, type = "text") {
  const label = el("label", "", title);
  const control = el(type === "textarea" ? "textarea" : "input");
  if (control instanceof HTMLInputElement) control.type = type;
  if (type === "number") control.step = "any";
  if (type === "textarea") control.rows = 2;
  control.name = name;
  control.value = value ?? "";
  label.append(control);
  parent.append(label);
  return control;
}

async function openRecipe(path, activate = true) {
  if (state.recipeDirty && !window.confirm("Discard unsaved sweep recipe changes?")) return;
  state.recipe = await rpc("read_recipe", { path });
  state.recipeDirty = false;
  state.recipeDraft = null;
  state.editAxes = false;
  dismissHardware();
  renderRecipe();
  byId("experiment-select").value = state.recipe.path;
  if (activate) showView("experiment");
  renderFileTree();
  renderAgent();
  updateButtons();
  if (state.run?.recipe_path !== path) {
    selectRun(null);
    renderRun();
    const recent = state.runs.find(run => run.recipe_path === path && run.action !== "compile") ??
      state.runs.find(run => run.recipe_path === path && !run.editor_draft);
    if (recent) await openRun(recent.id);
  }
}

function renderRecipe() {
  if (!state.recipe) return;
  const recipe = state.recipeDraft ?? state.recipe.recipe;
  byId("run").textContent = hardwareBacked(recipe) ? "Review hardware run" : "Run simulation";
  byId("experiment-name").textContent = recipe.name || state.recipe.path;
  const routine = recipe.routine ?? {};
  byId("experiment-routine").replaceChildren(
    routine.source ? button(routine.source, () => work(() => openSource(routine.source)), "link-button mono") : el("span", "", routine.kind || "Routine"),
    el("span", "", routine.entry ? "  ·  " + routine.entry : ""),
  );
  const fields = byId("recipe-fields");
  const axes = (recipe.axes ?? []).map((axis, index) => {
    const row = el("div", "axis-row");
    row.dataset.configuring = String(state.editAxes);
    const name = el("span", "axis-name", axis.label || axis.name);
    name.append(el("small", "", [axis.name, axis.unit].filter(Boolean).join(" · ")));
    let spacingSelect;
    let typeSelect;
    if (state.editAxes) {
      const options = el("div", "axis-options");
      addField(options, "Sweep parameter", "axis-name-" + index, axis.name).required = true;
      addField(options, "Display label", "axis-label-" + index, axis.label);
      addField(options, "Unit", "axis-unit-" + index, axis.unit);
      const spacingLabel = el("label", "", "Spacing");
      spacingSelect = el("select");
      spacingSelect.name = "axis-spacing-" + index;
      for (const [value, label] of [["linear", "Linear"], ["log", "Logarithmic"], ["values", "Explicit points"]]) {
        spacingSelect.append(option(value, label, value === (axis.spacing ?? "linear")));
      }
      spacingLabel.append(spacingSelect);
      const typeLabel = el("label", "", "Parameter type");
      typeSelect = el("select");
      typeSelect.name = "axis-type-" + index;
      for (const [value, label] of [["float", "Float"], ["integer", "Integer"], ["boolean", "Boolean"], ["string", "Text"]]) {
        typeSelect.append(option(value, label, value === (axis.type ?? "float")));
      }
      typeLabel.append(typeSelect);
      options.append(spacingLabel, typeLabel);
      row.append(options);
    } else {
      row.append(name);
    }
    const start = addField(row, "Start", "start-" + index, axis.start, "number");
    const stop = addField(row, "Stop", "stop-" + index, axis.stop, "number");
    const count = addField(row, "Points", "count-" + index, axis.count, "number");
    count.min = 1;
    count.step = 1;
    const initialValues = axis.values ?? (axis.start === axis.stop ? [axis.start] : [axis.start, axis.stop]);
    const values = addField(row, "Points (JSON array)", "axis-values-" + index, JSON.stringify(initialValues), "textarea");
    function refreshFields() {
      const type = typeSelect?.value ?? axis.type ?? "float";
      if (spacingSelect) {
        const categorical = type === "boolean" || type === "string";
        spacingSelect.querySelector('[value="linear"]').disabled = categorical;
        spacingSelect.querySelector('[value="log"]').disabled = categorical || type === "integer";
        if (categorical) spacingSelect.value = "values";
        if (type === "integer" && spacingSelect.value === "log") spacingSelect.value = "linear";
      }
      const explicit = (spacingSelect?.value ?? axis.spacing ?? "linear") === "values";
      for (const field of [start, stop, count, values]) {
        const show = field === values ? explicit : !explicit;
        field.closest("label").hidden = !show;
        field.disabled = !show;
        field.required = show;
      }
      start.step = stop.step = type === "integer" ? "1" : "any";
    }
    spacingSelect?.addEventListener("change", () => { refreshFields(); renderRecipeCount(); });
    typeSelect?.addEventListener("change", () => {
      if ((typeSelect.value === "boolean" || typeSelect.value === "string") && (spacingSelect.value !== "values" || values.value === JSON.stringify(initialValues))) {
        values.value = typeSelect.value === "boolean" ? "[false, true]" : '["first", "second"]';
        const unit = row.querySelector(`[name="axis-unit-${index}"]`);
        if (unit) unit.value = "";
      }
      refreshFields();
      renderRecipeCount();
    });
    refreshFields();
    if (state.editAxes) {
      const remove = button("×", () => work(async () => {
        state.recipeDraft = draftRecipe();
        state.recipeDraft.axes.splice(index, 1);
        state.recipeDirty = true;
        renderRecipe();
      }), "button small axis-remove");
      remove.setAttribute("aria-label", "Remove sweep axis " + (axis.label || axis.name));
      row.append(remove);
    }
    return row;
  });
  const total = el("div", "recipe-total");
  const gridSize = el("span", "quiet", "");
  gridSize.id = "recipe-count";
  const axisTools = el("div", "view-actions");
  axisTools.append(button(state.editAxes ? "Done editing axes" : "Edit axes", () => work(async () => {
    state.recipeDraft = draftRecipe();
    state.editAxes = !state.editAxes;
    renderRecipe();
  })));
  if (state.editAxes) {
    axisTools.append(button("Add axis", () => work(async () => {
      state.recipeDraft = draftRecipe();
      const names = new Set([...state.recipeDraft.axes.map(axis => axis.name), ...Object.keys(state.recipeDraft.parameters ?? {})]);
      let index = state.recipeDraft.axes.length + 1;
      while (names.has("parameter_" + index)) index++;
      state.recipeDraft.axes.push({ name: "parameter_" + index, unit: "", start: 0, stop: 1, count: 2 });
      state.recipeDirty = true;
      renderRecipe();
    })));
  }
  total.append(gridSize, axisTools, el("span", "quiet mono", recipe.calibration ? "Calibration " + formatValue(recipe.calibration) : ""));
  const settings = el("details", "recipe-options");
  settings.append(el("summary", "", "Routine and environment settings"));
  const layout = el("div", "optional-grid");
  addField(layout, "Experiment name", "recipe-name", recipe.name);
  addField(layout, "Routine kind", "routine-kind", routine.kind);
  addField(layout, "Routine source", "routine-source", routine.source);
  addField(layout, "Entry point", "routine-entry", routine.entry);
  addField(layout, "Target", "recipe-target", typeof recipe.target === "string" ? recipe.target : "");
  addField(layout, "Backend", "recipe-backend", typeof recipe.backend === "string" ? recipe.backend : "");
  addField(layout, "Shots", "recipe-shots", recipe.shots, "number");
  addField(layout, "Waveform sample rate (GSa/s)", "recipe-sample-rate", routine.options?.sample_rate_ghz, "number").min = "0";
  addField(layout, "Fixed parameter bindings (JSON)", "recipe-parameters", JSON.stringify(recipe.parameters ?? {}), "textarea");
  settings.append(layout);
  fields.replaceChildren(...axes, total, settings);
  renderRecipeCount();
  feedback("recipe-feedback", "");
}

function renderRecipeCount() {
  if (!state.recipe) return;
  const form = new FormData(byId("recipe"));
  const recipe = state.recipeDraft ?? state.recipe.recipe;
  const sizes = (recipe.axes ?? []).map((axis, index) => {
    if ((form.get("axis-spacing-" + index) ?? axis.spacing) !== "values") return Number(form.get("count-" + index));
    try {
      const values = JSON.parse(form.get("axis-values-" + index));
      return Array.isArray(values) ? values.length : 0;
    } catch {
      return 0;
    }
  });
  const total = sizes.reduce((count, next) => count * next, 1);
  byId("recipe-count").textContent = (sizes.length ? sizes.join(" × ") + " · " : "") + total.toLocaleString() + (total === 1 ? " point" : " points");
}

function draftRecipe() {
  if (!state.recipe) throw new Error("Open an experiment recipe first.");
  const form = new FormData(byId("recipe"));
  const recipe = structuredClone(state.recipeDraft ?? state.recipe.recipe);
  recipe.name = String(form.get("recipe-name") || recipe.name);
  recipe.routine ??= {};
  for (const field of ["kind", "source", "entry"]) {
    const value = String(form.get("routine-" + field) || "").trim();
    if (value || field in recipe.routine) recipe.routine[field] = value;
  }
  for (const field of ["target", "backend", "shots"]) {
    const value = form.get("recipe-" + field);
    if (value !== "" && value !== null) recipe[field] = field === "shots" ? Number(value) : value;
    if (field === "shots" && value === "") delete recipe.shots;
  }
  const sampleRate = form.get("recipe-sample-rate");
  if (sampleRate) {
    recipe.routine.options ??= {};
    recipe.routine.options.sample_rate_ghz = Number(sampleRate);
  } else if (recipe.routine.options) {
    delete recipe.routine.options.sample_rate_ghz;
  }
  try {
    const text = String(form.get("recipe-parameters") || "{}");
    const parsed = JSON.parse(text);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) throw new Error();
    if (Object.keys(parsed).length || "parameters" in recipe) recipe.parameters = parsed;
  } catch {
    throw new Error("Fixed parameter bindings must be a JSON object.");
  }
  recipe.axes = (recipe.axes ?? []).map((axis, index) => {
    const updated = { ...axis };
    if (state.editAxes) {
      updated.name = String(form.get("axis-name-" + index)).trim();
      updated.label = String(form.get("axis-label-" + index)).trim() || updated.name;
      updated.unit = String(form.get("axis-unit-" + index)).trim();
      updated.spacing = form.get("axis-spacing-" + index) ?? "linear";
      updated.type = form.get("axis-type-" + index) ?? "float";
    }
    if (updated.spacing === "values") {
      try {
        const values = JSON.parse(form.get("axis-values-" + index));
        if (!Array.isArray(values) || !values.length) throw new Error();
        updated.values = values;
        updated.start = values[0];
        updated.stop = values.at(-1);
        updated.count = values.length;
      } catch {
        throw new Error("Explicit sweep points must be a nonempty JSON array.");
      }
    } else {
      updated.start = Number(form.get("start-" + index));
      updated.stop = Number(form.get("stop-" + index));
      updated.count = Number(form.get("count-" + index));
      delete updated.values;
    }
    return updated;
  });
  return recipe;
}

async function saveRecipe() {
  const recipe = draftRecipe();
  state.recipe = await rpc("write_recipe", { path: state.recipe.path, recipe, revision: state.recipe.revision });
  state.recipeDirty = false;
  state.recipeDraft = null;
  state.editAxes = false;
  dismissHardware();
  renderRecipe();
  feedback("recipe-feedback", "Saved recipe.");
  renderAgent();
}

async function validateRecipe() {
  if (!byId("recipe").reportValidity()) return;
  const checked = await rpc("validate", { path: state.recipe.path, recipe: draftRecipe() });
  const count = checked.point_count ?? checked.shape?.reduce((total, size) => total * size, 1) ?? 1;
  feedback("recipe-feedback", "Recipe is valid · " + count.toLocaleString() + " planned points.");
}

function editorPosition() {
  const editor = byId("editor");
  const offset = editor.selectionStart;
  const prior = editor.value.slice(0, offset).split("\n");
  byId("editor-location").textContent = state.file ? "Ln " + prior.length + " · Col " + (prior.at(-1).length + 1) : "";
}

function updateLineNumbers() {
  const editor = byId("editor");
  const height = editor.value.split("\n").length;
  byId("line-numbers").textContent = Array.from({ length: height }, (_, index) => index + 1).join("\n");
  editorPosition();
}

async function openSource(path, snapshot = null, line = null, reload = false) {
  if (!reload && state.fileDirty && state.file.path === path && state.file.snapshot === snapshot) {
    showView("source");
    return;
  }
  if (state.fileDirty && (state.file.path !== path || state.file.snapshot !== snapshot) && !window.confirm("Discard unsaved source changes?")) return;
  const file = snapshot ? await rpc("read_snapshot_file", { id: snapshot, path }) : await rpc("read_file", { path });
  state.file = { ...file, snapshot };
  state.fileDirty = false;
  state.compilerSnapshot = null;
  byId("recipe-registration").hidden = true;
  const editor = byId("editor");
  editor.disabled = false;
  editor.readOnly = Boolean(snapshot);
  editor.value = file.text;
  editor.setSelectionRange(0, 0);
  editor.scrollTop = 0;
  byId("source-path").textContent = file.path + (snapshot ? " · Recorded in " + shortId(snapshot) : "");
  feedback("file-feedback", snapshot ? "Recorded source revision " + (file.revision ?? "").slice(0, 12) : "");
  showView("source");
  updateLineNumbers();
  sourceEditor?.refresh(file.path);
  renderCompilerFiles();
  renderFileTree();
  updateButtons();
  if (line && Number.isFinite(Number(line))) {
    highlightSourceLine(line);
  }
  if (snapshot && snapshot !== scheduleContext().run?.id && snapshot !== state.compilerRecords.get(file.path)?.run?.id) {
    state.compilerSnapshot = await rpc("get_run", { id: snapshot });
  }
  await prepareCompilerRecipe();
  renderCompilerOutput();
}

function highlightSourceLine(line) {
  const editor = byId("editor");
  const lines = editor.value.split("\n");
  const index = Math.max(0, Number(line) - 1);
  if (!Number.isInteger(index) || index >= lines.length) return;
  const start = lines.slice(0, index).join("\n").length + (index ? 1 : 0);
  editor.focus();
  editor.setSelectionRange(start, start + lines[index].length);
  const height = Number.parseFloat(getComputedStyle(editor).lineHeight) || 20.8;
  editor.scrollTop = Math.max(index - 3, 0) * height;
  editor.dispatchEvent(new window.Event("scroll"));
  editorPosition();
}

async function saveSource() {
  const current = state.file;
  const editor = byId("editor");
  const text = editor.value;
  const file = await rpc("write_file", { path: current.path, revision: current.revision, text });
  state.file = { ...file, snapshot: null };
  state.fileDirty = editor.value !== text;
  feedback("file-feedback", state.fileDirty ? "Unsaved source edits" : "Saved " + file.path);
  if (state.recipe?.path === file.path && !state.recipeDirty) {
    state.recipe = await rpc("read_recipe", { path: file.path });
    state.recipeDraft = null;
    renderRecipe();
  }
  status("Saved source file");
  renderCompilerOutput();
}

function shortId(id) {
  return String(id ?? "").slice(0, 12);
}

function hardwareBacked(recipe) {
  return typeof recipe?.backend === "string" && recipe.backend.startsWith("hardware:");
}

function dismissHardware() {
  state.hardwarePreflight = null;
  const panel = byId("hardware-confirm");
  panel.hidden = true;
  panel.replaceChildren();
}

function reviewHardware(preflight, path, revision) {
  state.hardwarePreflight = { ...preflight, path, revision };
  const configuration = preflight.execution ?? {};
  const panel = byId("hardware-confirm");
  const head = el("header", "panel-header");
  head.append(el("h3", "", "Review hardware run"));
  const body = el("div", "confirmation-body");
  body.append(fieldList([
    ["Backend", configuration.backend], ["Target", configuration.target], ["Points", configuration.point_count],
    ["Shots per point", configuration.shots], ["Total shots", configuration.total_shots],
    ["Input revision", preflight.input_revision], ["Recipe revision", preflight.recipe_revision],
  ]));
  if (configuration.max_points && configuration.max_total_shots) {
    body.append(el("p", "quiet", "Adapter limits: " + configuration.max_points + " points and " + configuration.max_total_shots + " total shots."));
  }
  if (preflight.expires_in_seconds) {
    body.append(el("p", "quiet", "This approval expires in " + preflight.expires_in_seconds + " seconds."));
  }
  const actions = el("div", "view-actions");
  const confirm = button("Submit hardware run", () => work(async () => {
    const exact = state.hardwarePreflight;
    if (!exact || exact.path !== state.recipe?.path || exact.revision !== state.recipe?.revision) {
      throw new Error("The recipe changed since preflight. Review the current hardware run.");
    }
    dismissHardware();
    await submit("run", exact.approval);
  }), "button primary");
  actions.append(confirm, button("Cancel", dismissHardware, "button"));
  body.append(actions);
  panel.replaceChildren(head, body);
  panel.hidden = false;
  showView("experiment");
  confirm.focus();
}

async function submit(action, approval = null) {
  if (!byId("recipe").reportValidity()) return;
  if (state.recipeDirty) throw new Error("Save the recipe changes before submitting a run.");
  if (state.fileDirty) throw new Error("Save the open source file before submitting a run.");
  const params = { path: state.recipe.path, revision: state.recipe.revision, action };
  const hardware = action === "run" && hardwareBacked(state.recipe.recipe);
  if (hardware && !approval) {
    const preflight = await rpc("hardware_preflight", { path: params.path, revision: params.revision });
    reviewHardware(preflight, params.path, params.revision);
    return;
  }
  if (hardware) params.approval = approval;
  if (action === "compile" && state.run?.recipe_path === params.path && state.run.recipe_revision === params.revision && state.point) {
    params.point_index = state.point.index;
  }
  const run = await rpc("submit", params);
  await openRun(run.id);
  await refreshRuns();
  const operation = action === "compile" ? "compilation" : hardware ? "hardware run" : "simulation";
  status("Submitted " + operation + " " + shortId(run.id));
}

async function refreshRuns() {
  const response = await rpc("list_runs");
  state.runs = Array.isArray(response) ? response : response.runs;
  renderHistory();
}

function pointResult(run, index) {
  return run?.results?.find(result => result.index === index);
}

function selectRun(run) {
  clearTimeout(state.poll);
  state.run = run;
  state.point = null;
  state.event = null;
  state.metric = null;
  state.slices = {};
  state.compare = null;
  state.artifact = null;
  state.analysis = null;
  state.calibration = null;
}

async function openRun(id) {
  selectRun(await rpc("get_run", { id }));
  rememberCompile(state.run);
  if (state.run.action === "compile" && state.run.status !== "succeeded" && !successfulCompiles.has(state.run.recipe_path)) {
    const prior = state.runs.find(run => run.recipe_path === state.run.recipe_path && run.action === "compile" && run.status === "succeeded" && !run.editor_draft);
    if (prior) rememberCompile(await rpc("get_run", { id: prior.id }));
  }
  if (state.run.results?.length === 1) {
    state.point = await rpc("get_point", { id, index: state.run.results[0].index });
  }
  renderRun();
  schedulePoll();
}

function schedulePoll() {
  clearTimeout(state.poll);
  if (!state.run || !phases.has(state.run.status)) return;
  const id = state.run.id;
  state.poll = setTimeout(async () => {
    try {
      const current = await rpc("get_run", { id });
      if (state.run?.id !== id) return;
      state.run = current;
      rememberCompile(current);
      if (!phases.has(current.status)) {
        state.artifact = null;
        state.event = null;
        await refreshRuns();
        if (state.run?.id !== id) return;
        if (state.point?.partial && current.status === "succeeded") {
          state.point = await rpc("get_point", { id, index: state.point.index });
        } else if (!state.point && current.results?.length === 1) {
          state.point = await rpc("get_point", { id, index: current.results[0].index });
        }
        status(current.error?.message ?? current.error ?? ("Run " + shortId(id) + " " + current.status), current.status === "failed");
      }
      renderRun();
      schedulePoll();
    } catch (error) {
      status(error.message, true);
      schedulePoll();
    }
  }, 750);
}

async function selectPoint(index) {
  const runId = state.run?.id;
  if (!runId) return;
  const point = await rpc("get_point", { id: runId, index });
  if (state.run?.id !== runId) return;
  state.point = point;
  state.event = null;
  state.artifact = null;
  status("Selected sweep point " + (index + 1));
  renderRun();
}

function withPoint(index) {
  return work(() => selectPoint(index));
}

function renderProgress() {
  const run = state.run;
  const target = byId("run-progress");
  target.hidden = !run || !phases.has(run.status);
  byId("cancel-run").disabled = !run || run.status === "cancel_requested" || run.status === "cancelling";
  if (target.hidden) return;
  const progress = target.querySelector("progress");
  if (run.point_count && typeof run.completed_points === "number") {
    progress.max = run.point_count;
    progress.value = run.completed_points;
  } else {
    progress.removeAttribute("value");
  }
  target.querySelector("span").textContent = run.status + " · " + (run.completed_points ?? 0) + " / " + (run.point_count ?? "—");
}

function renderResults() {
  const run = state.run;
  const reference = byId("result-reference");
  reference.textContent = run ? [run.recipe?.name || run.recipe_path || "Experiment", shortId(run.id), run.status, run.execution?.mode,
    run.partial ? (phases.has(run.status) ? "Live points" : "Partial results") : ""].filter(Boolean).join(" · ") : "";
  const points = run?.results ?? [];
  const keys = metricKeys(points);
  byId("sweep-analysis-link").hidden = !keys.length;
  if (!keys.includes(state.metric)) state.metric = keys.includes("population") ? "population" : keys[0] ?? null;
  const metrics = byId("result-metric");
  metrics.replaceChildren(...keys.map(key => option(key, key, key === state.metric)));
  byId("metric-control").hidden = keys.length < 2;
  const runOptions = state.runs.filter(other => other.id !== run?.id && ["completed", "succeeded", "complete"].includes(other.status) && other.action !== "compile");
  byId("compare-control").hidden = !points.length || !runOptions.length;
  byId("compare-run").replaceChildren(option("", "None", !state.compare), ...runOptions.map(other => option(other.id, shortId(other.id), other.id === state.compare?.run.id)));
  renderProgress();
  state.chartCleanup?.();
  state.fitCleanup?.();
  const target = byId("result-body");
  if (run && run.error && !points.length) {
    const empty = el("div", "empty error-text", typeof run.error === "string" ? run.error : run.error.message ?? JSON.stringify(run.error));
    target.replaceChildren(empty);
    return;
  }
  if (!points.length && run?.action === "compile" && run.schedule) {
    const record = el("div", "empty compile-recorded");
    record.append(el("p", "", "Compilation recorded."), button("Open Controller", () => showView("controller")));
    target.replaceChildren(record);
    return;
  }
  const axes = run?.axes ?? run?.recipe?.axes ?? [];
  state.chartCleanup = showSweep(target, {
    points, axes, metric: state.metric, selected: state.point?.index, slices: state.slices, selectPoint: withPoint,
    selectSlice(name, value) { state.slices[name] = value; renderResults(); },
    comparePoints: state.compare?.run.results,
  });
  if (state.compare) {
    const summary = state.compare.summary;
    const count = summary.matched_points ?? summary.common_count ?? summary.common_point_count ?? summary.points?.length ?? summary.common?.length;
    const deltas = summary.points?.map(point => point.delta?.[state.metric]).filter(Number.isFinite) ?? [];
    const delta = deltas.length ? " Largest |Δ| " + formatValue(deltas.reduce((maximum, value) => Math.max(maximum, Math.abs(value)), 0), 5) + "." : "";
    target.append(el("p", "inline-status", count !== undefined ? count + " shared points marked on the plot." + delta : "Shared coordinates from the comparison run are marked on the plot."));
  }
  if (points.length) renderAnalysis(target, points, axes, keys);
}

function fieldList(entries) {
  const list = el("dl", "detail-grid");
  for (const [label, value] of entries) list.append(el("dt", "", label), el("dd", "", formatValue(value)));
  return list;
}

function rememberCompile(run) {
  if (run.action !== "compile" || run.editor_draft || run.status !== "succeeded" || !run.recipe_path || !run.schedule) return;
  const prior = successfulCompiles.get(run.recipe_path);
  if (!prior || String(prior.created_at ?? "") <= String(run.created_at ?? "")) successfulCompiles.set(run.recipe_path, run);
}

function scheduleContext() {
  const run = state.run;
  if (run?.action === "compile" && run.status !== "succeeded" && !run.schedule) {
    const prior = successfulCompiles.get(run.recipe_path);
    if (prior) return { run: prior, point: null, stale: true };
  }
  return { run, point: state.point, stale: false };
}

function selectedSchedule() {
  const context = scheduleContext();
  return context.point?.schedule ?? context.run?.schedule ?? null;
}

function selectedArtifacts() {
  const context = scheduleContext();
  return context.point?.artifacts ?? context.run?.artifacts ?? [];
}

function artifactEntries() {
  return listArtifacts(selectedArtifacts());
}

function listArtifacts(artifacts) {
  if (Array.isArray(artifacts)) {
    return artifacts.map(item => typeof item === "string" ? { name: item } : item);
  }
  return Object.entries(artifacts).map(([name, content]) => typeof content === "object" && content !== null ? { name, ...content } : { name, content });
}

function renderCompilerFiles() {
  const select = byId("compiler-file");
  const files = state.files.filter(item => !/\.(?:packed|mlirbc)$/i.test(item.path));
  select.replaceChildren(option("", state.file?.snapshot ? "Recorded source" : "Select a project file"),
    ...files.map(file => option(file.path, file.path)));
  if (state.file && !state.file.snapshot && files.some(file => file.path === state.file.path)) select.value = state.file.path;
  select.disabled = !files.length;
}

async function prepareCompilerRecipe(preferred) {
  const file = state.file;
  const select = byId("compiler-recipe");
  const active = state.recipe;
  const choices = file && !file.snapshot ? state.recipes.filter(recipe => recipe.source === file.path ||
    recipe.path === active?.path && active?.recipe.routine?.source === file.path) : [];
  const requested = [preferred, state.compilerRecipe?.path, active?.path].find(path => choices.some(recipe => recipe.path === path)) ??
    choices[0]?.path;
  select.replaceChildren(...choices.map(recipe => option(recipe.path, recipe.name || recipe.path)));
  if (!requested) select.append(option("", file?.snapshot ? "Recorded source" : "No recipe for this file"));
  select.value = requested ?? "";
  select.disabled = !choices.length;
  const old = state.compilerRecipe;
  const selected = requested === active?.path ? active : requested ? await rpc("read_recipe", {path: requested}) : null;
  if (state.file !== file) return;
  state.compilerRecipe = selected?.recipe.routine?.source === file?.path ? selected : null;
  const axes = state.compilerRecipe?.recipe.axes;
  const count = (Array.isArray(axes) ? axes : []).reduce((total, axis) => total * (axis?.spacing === "values" ? axis.values?.length || 1 : axis?.count || 1), 1);
  const point = byId("compiler-point");
  point.max = count;
  if (old?.path !== requested || !point.checkValidity()) point.value = 1;
  updateCompilerControls();
  renderCompilerOutput();
}

function updateCompilerControls() {
  const recipe = state.compilerRecipe;
  const routine = recipe?.recipe.routine;
  const compatible = Boolean(typeof routine?.kind === "string" && routine.kind && routine.source === state.file?.path && !state.file.snapshot);
  const canDraft = compatible && state.capabilities?.compiler_explorer?.source_drafts &&
    ["python", "rust", "mlir", "native"].includes(routine.kind);
  byId("compile-source").disabled = state.busy || Boolean(state.compileRequest) || !compatible || state.fileDirty && !canDraft;
  byId("auto-compile").disabled = !canDraft;
  byId("compiler-point").disabled = !compatible || Number(byId("compiler-point").max) <= 1;
  byId("cancel-compile").hidden = !state.compileRequest?.id;
  byId("compiler-meta").textContent = compatible ? [routine.kind === "mlir" ? "Pulse MLIR" : routine.kind[0].toUpperCase() + routine.kind.slice(1), routine.entry, recipe.recipe.target].filter(Boolean).join(" · ") :
    state.file?.snapshot ? "Read-only snapshot" : state.file ? "Register an experiment to compile this file." : "";
}

function compilerContext() {
  const global = scheduleContext();
  const file = state.file;
  const recorded = state.compilerRecords.get(file?.path);
  if (!file) return {};
  if (file.snapshot) {
    if (global.run?.id === file.snapshot) return global;
    if (recorded?.run?.id === file.snapshot) return recorded;
    return {run: state.compilerSnapshot};
  }
  const recipe = state.compilerRecipe?.path;
  if (recorded && (recorded.run?.recipe_path === recipe || recorded.recipe === recipe)) return recorded;
  if (global.run?.recipe?.routine?.source === file.path && (!recipe || global.run.recipe_path === recipe)) return global;
  return {};
}

function renderCompilerOutput() {
  if (!compilerOutput) return;
  const context = compilerContext();
  const run = context.run;
  const request = state.compileRequest;
  const pending = request?.path === state.file?.path && request?.recipe === state.compilerRecipe?.path ? request : null;
  const schedule = context.point?.schedule ?? run?.schedule;
  byId("compiler-controller").hidden = !schedule || !run || Boolean(pending);
  const notices = [];
  if (!state.file?.snapshot && run && (context.text !== undefined
    ? context.text !== byId("editor").value
    : run.source_revision && (run.source_revision !== state.file?.revision || state.fileDirty))) {
    notices.push("Output is from an earlier source revision.");
  }
  if (run?.editor_draft) notices.push("Compiled from an editor draft.");
  if (run?.recipe_revision && state.compilerRecipe?.path === run.recipe_path && state.compilerRecipe.revision !== run.recipe_revision) {
    notices.push("Output uses an earlier experiment revision.");
  }
  compilerOutput.update({
    run, pointIndex: context.point?.index, schedule,
    artifacts: listArtifacts(context.point?.artifacts ?? run?.artifacts ?? []),
    event: run?.id === scheduleContext().run?.id ? scheduleEvents(schedule)[state.event]?.event : null,
    diagnostics: [run?.diagnostics, context.point?.diagnostics].flatMap(items => Array.isArray(items) ? items : []),
    notices, status: pending?.phase ?? (context.error ? "failed" : run?.status), error: pending ? null : context.error ?? run?.error,
    previous: context.stale || Boolean(context.error && run), visible: state.view === "source",
  });
}

function recordCompilerRun(run, text) {
  const path = run.recipe?.routine?.source;
  if (path) state.compilerRecords.set(path, {run, text, recipe: run.recipe_path});
  renderCompilerOutput();
}

async function compileCurrentSource() {
  if (byId("compile-source").disabled || !byId("compiler-point").reportValidity()) return;
  const recipe = state.compilerRecipe;
  const file = state.file;
  const text = byId("editor").value;
  const point = Number(byId("compiler-point").value) - 1;
  const request = {path: file.path, recipe: recipe.path, phase: "queued", id: null};
  state.autoPending = false;
  clearTimeout(state.autoTimer);
  state.compileRequest = request;
  updateCompilerControls();
  renderCompilerOutput();
  try {
    const params = {path: recipe.path, revision: recipe.revision, point_index: point};
    const supportsDrafts = state.capabilities?.compiler_explorer?.source_drafts &&
      ["python", "rust", "mlir", "native"].includes(recipe.recipe.routine.kind);
    let run = await (supportsDrafts
      ? rpc("compile_source", {...params, source: file.path, source_revision: file.revision, text: state.fileDirty ? text : file.text})
      : rpc("submit", {...params, action: "compile"}));
    request.id = run.id;
    while (phases.has(run.status)) {
      request.phase = run.status;
      updateCompilerControls();
      renderCompilerOutput();
      await new Promise(resolve => setTimeout(resolve, 325));
      run = await rpc("get_run", {id: run.id});
    }
    recordCompilerRun(run, text);
    rememberCompile(run);
    await refreshRuns();
    status(run.error?.message ?? run.error ?? "Compile " + run.status + " · " + shortId(run.id), run.status === "failed");
  } catch (error) {
    const prior = state.compilerRecords.get(file.path);
    state.compilerRecords.set(file.path, {run: prior?.recipe === recipe.path ? prior.run : null, recipe: recipe.path, error: error.message});
    status(error.message, true);
  } finally {
    state.compileRequest = null;
    updateCompilerControls();
    renderCompilerOutput();
    if (state.autoPending) queueAutoCompile();
  }
}

function queueAutoCompile() {
  clearTimeout(state.autoTimer);
  state.autoPending = false;
  if (!byId("auto-compile").checked || byId("auto-compile").disabled || state.view !== "source") return;
  if (state.compileRequest) state.autoPending = true;
  else state.autoTimer = setTimeout(compileCurrentSource, 650);
}

function openCompilerLocation({path, line, runId}) {
  const context = compilerContext();
  const file = state.file;
  const location = path || context.run?.recipe?.routine?.source;
  if (!location) return;
  if (location === file?.path && (file.snapshot === runId || context.text === byId("editor").value ||
    (!state.fileDirty && context.run?.source_revision === file.revision))) {
    highlightSourceLine(line);
  } else {
    work(() => openSource(location, runId, line));
  }
}

async function useGeneratedSource({path, text}) {
  const editor = byId("editor");
  if (state.file?.path === path && !state.file?.snapshot) {
    if (state.fileDirty && editor.value !== text && !window.confirm("Replace the current editor draft with this generated source?")) return;
    showView("source");
  } else {
    await openSource(path);
    if (state.file?.path !== path || state.file?.snapshot) return;
  }
  if (editor.value !== text) {
    editor.value = text;
    editor.dispatchEvent(new window.Event("input", {bubbles: true}));
    status("Generated source loaded into the editor");
  }
  editor.focus();
  return true;
}

function artifactDownload(name, label) {
  const context = scheduleContext();
  const params = new URLSearchParams({ id: context.run.id, name });
  if (context.point) params.set("index", context.point.index);
  const link = el("a", "link-button", label ?? "Download " + name);
  link.href = scopedUrl("/artifact?" + params);
  link.download = "";
  return link;
}

function renderRun() {
  renderHistory();
  renderResults();
  renderSchedule();
  renderAgent();
}

function selectEvent(index) {
  state.event = index;
  renderSchedule();
  renderAgent();
}

function renderSchedule() {
  const schedule = selectedSchedule();
  const events = scheduleEvents(schedule);
  const context = scheduleContext();
  const origin = context.run ? shortId(context.run.id) + (context.point ? " · Point " + (context.point.index + 1) : " · " + context.run.action) + (context.stale ? " · Last successful" : "") : "";
  byId("controller-origin").textContent = [context.run?.recipe?.name, origin].filter(Boolean).join(" · ");
  byId("step-back").disabled = !events.length || state.event === 0;
  byId("step-next").disabled = !events.length || state.event === events.length - 1;
  showTimeline(byId("timeline"), events, state.event, selectEvent);
  const instructionList = byId("instruction-list");
  if (events.length) {
    const frame = el("div", "table-wrap");
    const table = el("table", "result-table");
    const header = table.createTHead().insertRow();
    ["Start", "Duration", "Channel", "Instruction"].forEach(label => {
      const head = el("th", "", label);
      head.scope = "col";
      header.append(head);
    });
    const rows = table.createTBody();
    for (const event of events) {
      const row = rows.insertRow();
      row.insertCell().textContent = formatValue(event.start) + " " + event.unit;
      row.insertCell().textContent = formatValue(event.duration) + " " + event.unit;
      row.insertCell().textContent = event.lane;
      const item = button(event.name, () => selectEvent(event.index), "link-button");
      if (event.index === state.event) item.setAttribute("aria-current", "true");
      row.insertCell().append(item);
    }
    frame.append(table);
    instructionList.replaceChildren(frame);
  } else {
    instructionList.replaceChildren(el("div", "empty", "No scheduled instructions selected."));
  }
  const artifacts = artifactEntries();
  const artifactList = byId("artifact-list");
  artifactList.replaceChildren();
  if (artifacts.length) {
    const links = el("div", "artifact-buttons");
    for (const item of artifacts) {
      const name = item.name ?? item.path ?? item.id;
      if (name) {
        const control = button(name.split("/").at(-1), () => work(() => readArtifact(name)));
        control.setAttribute("aria-pressed", String(state.artifact?.name === name));
        links.append(control);
      }
    }
    artifactList.append(links);
  } else {
    artifactList.append(el("div", "empty", "No artifacts saved for this selection."));
  }
  if (state.artifact) {
    const artifact = state.artifact;
    const text = artifact.encoding === "base64" || artifact.encoding === "download"
      ? "Artifact file · " + formatValue(artifact.size) + " bytes" : artifact.text ?? artifact.content ?? "";
    if (artifact.name === "controller" && artifact.encoding === "utf-8") {
      let program = null;
      try { program = JSON.parse(text); } catch { /* Keep the raw artifact available below. */ }
      const waveform = waveformViewer(program, events[state.event]?.event);
      if (waveform) artifactList.append(waveform);
    }
    const preview = el("pre", "artifact-reader", text);
    preview.setAttribute("aria-label", artifact.name ?? "Compiled artifact");
    artifactList.append(preview);
    if (artifact.downloadUrl) {
      const path = new URL(artifact.downloadUrl, window.location.href);
      if (path.origin === window.location.origin) {
        const download = el("a", "link-button", "Download artifact");
        download.href = path.href;
        download.download = artifact.name || "artifact";
        artifactList.append(download);
      }
    }
  }
  renderCompilerOutput();
  renderInspector(events[state.event] ?? null);
}

async function readArtifact(name) {
  const context = scheduleContext();
  state.artifact = await rpc("read_artifact", { id: context.run.id, name, index: context.point?.index });
  renderSchedule();
}

function renderInspector(event) {
  const target = byId("inspection");
  const heading = byId("inspection-title");
  const context = scheduleContext();
  const point = context.point;
  if (state.view !== "controller") event = null;
  placeInspector();
  if (!event && !point) {
    heading.textContent = "Selection";
    target.replaceChildren(el("p", "quiet", "Select a pulse or a sweep point to inspect it."));
    return;
  }
  heading.textContent = event ? event.name : "Sweep point " + (point.index + 1);
  const rows = [];
  if (context.run) rows.push(["Run", shortId(context.run.id)]);
  if (point) {
    rows.push(...Object.entries(coordinates(point)), ...Object.entries(point.metrics ?? {}));
    if (point.source_revision) rows.push(["Source revision", point.source_revision.slice(0, 12)]);
    if (Number.isInteger(point.branch_count)) rows.push(["Observed branches", point.branch_count]);
  }
  if (event) rows.unshift(["Channel", event.lane], ["Start", formatValue(event.start) + " " + event.unit], ["Duration", formatValue(event.duration) + " " + event.unit]);
  const location = event?.event.source ?? event?.event.location ?? null;
  if (location?.kind) rows.push(["Source mapping", location.kind]);
  const controller = event?.event.controller;
  if (controller?.shape) rows.push(["Envelope", controller.shape]);
  if (Number.isFinite(controller?.frequency_hz)) rows.push(["Scheduled frequency", formatValue(controller.frequency_hz / 1e9, 9) + " GHz"]);
  if (Number.isFinite(controller?.phase_rad)) rows.push(["Scheduled phase", formatValue(controller.phase_rad, 8) + " rad"]);
  if (event?.event.condition !== undefined) rows.push(["Condition", event.event.condition]);
  if (event?.kind === "acquire") {
    const acquired = event.event;
    if (acquired.measurement_index !== undefined) rows.push(["Measurement index", acquired.measurement_index]);
    if (acquired.probe_index !== undefined) rows.push(["Probe index", acquired.probe_index]);
    if (Number.isFinite(acquired.offset_cycles)) rows.push(["Integration offset", formatValue(acquired.offset_cycles) + " cycles"]);
    if (acquired.weight_shape !== undefined) rows.push(["Weight shape", acquired.weight_shape]);
  }
  const source = (typeof location === "string" ? location : location?.path ?? location?.file) ?? point?.recipe_source ?? context.run?.recipe?.routine?.source;
  const line = location?.line ?? event?.event.source_line;
  target.replaceChildren(fieldList(rows));
  if (source) {
    const actions = el("div", "view-actions");
    actions.append(button("Open recorded source", () => work(() => openSource(source, context.run.id, line))));
    actions.append(button("Open working file", () => work(() => openSource(source, null, line))));
    if (context.run?.visual_source) actions.append(button("Open recorded visual program", () => work(() => awaitVisualFile(context.run.visual_source.path, {
      snapshot: context.run.id, operation: event?.event.operation_id,
      run: point?.schedule ? {...context.run, schedule: point.schedule} : context.run,
    }))));
    target.append(actions);
  }
  if (event) {
    const planned = plannedConditions(event.event);
    if (planned.length) target.append(inspectorTable("Planned path conditions", [
      ["Branch", condition => condition.branch ?? condition.id],
      ["Arm", condition => condition.arm === undefined ? "" : condition.arm ? "True" : "False"],
      ["Test", condition => condition.test],
      ["Inputs", condition => [...(condition.readouts ?? []), ...(condition.answers ?? [])]],
    ], planned));
    if (Array.isArray(event.event.moves) && event.event.moves.length) target.append(inspectorTable("Scheduled site transfers", [
      ["Carrier", move => move.carrier], ["From site", move => move.from], ["To site", move => move.to],
    ], event.event.moves));
    if (event.kind === "acquire" && Array.isArray(event.event.levels) && event.event.levels.length) {
      target.append(inspectorTable("Acquisition discriminator coefficients", [
        ["Level", entry => entry.index], ["Coefficients", entry => entry.value],
      ], event.event.levels.map((value, index) => ({index, value}))));
    }
    const details = el("details", "result-data");
    details.append(el("summary", "", "Event fields"), el("pre", "artifact-reader", JSON.stringify(event.event, null, 2)));
    target.append(details);
  }
  if (point) renderMeasurements(target, point);
}

function inspectorTable(title, fields, entries) {
  const section = el("details", "result-data inspector-records");
  section.append(el("summary", "", title + " (" + entries.length + ")"));
  const wrapper = el("div", "table-wrap");
  const table = el("table", "result-table");
  const heading = table.createTHead().insertRow();
  fields.forEach(([label]) => {
    const cell = el("th", "", label);
    cell.scope = "col";
    heading.append(cell);
  });
  const body = table.createTBody();
  for (const entry of entries.slice(0, 32)) {
    const row = body.insertRow();
    fields.forEach(([, get]) => { row.insertCell().textContent = formatValue(get(entry), 6); });
  }
  wrapper.append(table);
  section.append(wrapper);
  if (entries.length > 32) section.append(el("p", "quiet", "First 32 entries shown. Open the recorded artifact for the full result."));
  return section;
}

function renderMeasurements(container, point) {
  if (Array.isArray(point.measurements) && point.measurements.length) {
    container.append(inspectorTable("Measurements", [
      ["Readout", item => item.name ?? item.key ?? item.detector ?? item.readout ?? item.id],
      ["Iteration", item => Array.isArray(item.iteration) ? item.iteration.join(" › ") : item.iteration],
      ["Start", item => item.start_ns !== undefined ? formatValue(item.start_ns) + " ns" : item.start_cycles !== undefined ? formatValue(item.start_cycles) + " cycles" : item.start],
      ["Duration", item => item.duration_ns !== undefined ? formatValue(item.duration_ns) + " ns"
        : typeof item.start_ns === "number" && typeof item.end_ns === "number" ? formatValue(item.end_ns - item.start_ns) + " ns"
        : item.duration_cycles !== undefined ? formatValue(item.duration_cycles) + " cycles" : item.duration],
    ], point.measurements));
  }
  if (Array.isArray(point.branches) && point.branches.length) {
    container.append(inspectorTable("Branch outcomes", [
      ["Levels", item => item.levels ?? item.outcomes ?? item.measurements], ["Probability", item => item.probability ?? item.weight],
    ], point.branches));
  }
  const artifacts = artifactEntries().map(item => item.name ?? item.path).filter(name => name && /shot|measurement|branch|acqui|integration|readout|^iq/i.test(name));
  if (artifacts.length) {
    const downloads = el("div", "point-artifacts");
    downloads.append(el("strong", "", "Acquisition artifacts"));
    for (const name of artifacts) downloads.append(artifactDownload(name));
    container.append(downloads);
  }
}

function renderAnalysis(target, points, axes, metrics) {
  if (!metrics.length) return;
  const panel = el("details", "result-data");
  panel.id = "sweep-analysis";
  panel.open = Boolean(state.analysis || state.calibration);
  panel.append(el("summary", "", "Analyze and calibrate"));
  const form = el("form", "analysis-form");
  const tools = el("div", "view-actions");
  const axisLabel = el("label", "compact-field", "Fit axis ");
  const axis = el("select");
  axes.forEach(entry => axis.append(option(entry.name, entry.label || entry.name, entry.name === state.analysis?.axis)));
  axisLabel.append(axis);
  tools.append(axisLabel);
  const peak = button("Find peak", () => work(async () => {
    state.analysis = await rpc("analyze_run", { id: state.run.id, metric: state.metric, axis: axis.value || undefined, method: "peak", point_index: state.point?.index });
    renderResults();
  }));
  const fit = button("Fit Rabi", () => work(async () => {
    state.analysis = await rpc("analyze_run", { id: state.run.id, metric: state.metric, axis: axis.value || undefined, method: "rabi", point_index: state.point?.index });
    renderResults();
  }));
  fit.disabled = !axes.length || points.length < 5;
  tools.append(peak, fit);
  form.append(tools);
  if (state.analysis) {
    const detail = el("div", "analysis-output");
    const result = state.analysis;
    detail.append(fieldList([
      [result.method === "rabi" ? "Fitted value" : "Peak coordinate", [formatValue(result.value), result.unit].filter(Boolean).join(" ")],
      ["Metric peak", formatValue(result.peak)], ["Standard error", formatValue(result.stderr)], ["Fit RMSE", formatValue(result.rmse)], ["Slice", result.fixed],
    ].filter(([, value]) => value !== undefined && value !== "—")));
    if (Array.isArray(result.samples)) {
      const fitPlot = el("div");
      detail.append(fitPlot);
      const axisName = axes.find(item => item.name === result.axis);
      const label = axisName?.label ?? result.axis ?? "Amplitude";
      state.fitCleanup = showFit(fitPlot, result.samples, label, result.metric);
    }
    const pointIndex = result.point_index ?? result.peak?.index ?? result.index;
    if (Number.isInteger(pointIndex) && pointResult(state.run, pointIndex)) {
      detail.append(button("Inspect peak point", () => withPoint(pointIndex)));
    }
    if (axes.length) {
      const proposal = el("div", "view-actions");
      const parameter = el("input");
      parameter.value = state.calibration?.parameter ?? (axis.value || axes[0].name);
      parameter.setAttribute("aria-label", "Calibration parameter name");
      proposal.append(parameter, button("Propose calibration", () => work(async () => {
        if (!parameter.value.trim()) throw new Error("Enter a calibration parameter name.");
        state.calibration = await rpc("propose_calibration", {
          id: state.run.id, metric: state.metric, axis: axis.value || axes[0].name,
          parameter: parameter.value.trim(), method: result.method ?? "peak", point_index: state.point?.index,
        });
        renderResults();
      })));
      detail.append(proposal);
    }
    form.append(detail);
  }
  if (state.calibration) {
    const calibration = state.calibration;
    const area = el("div", "agent-plan");
    area.append(el("strong", "", "Calibration " + (calibration.status ?? "proposal")));
    area.append(fieldList([
      ["Parameter", calibration.parameter], ["Target", calibration.target], ["Backend", calibration.backend],
      ["Value", calibration.analysis?.value], ["Evidence", shortId(calibration.run_id)],
    ]));
    if (calibration.id && !["promoted", "active"].includes(calibration.status)) {
      area.append(button("Promote calibration", () => work(async () => {
        state.calibration = await rpc("promote_calibration", { id: calibration.id });
        renderResults();
      })));
    }
    form.append(area);
  }
  form.addEventListener("submit", event => event.preventDefault());
  panel.append(form);
  target.append(panel);
}

function renderDiff(diff) {
  const review = el("pre");
  for (const line of String(Array.isArray(diff) ? diff.join("\n") : diff ?? "").split("\n")) {
    const row = el("span", line.startsWith("+") ? "diff-add" : line.startsWith("-") ? "diff-remove" : "", line);
    review.append(row, document.createTextNode("\n"));
  }
  return review;
}

function renderAgent() {
  const spot = [state.recipe?.recipe.name, state.run && shortId(state.run.id), state.point && "point " + (state.point.index + 1)].filter(Boolean);
  byId("agent-context").textContent = spot.join(" · ");
  const container = byId("agent-messages");
  const messages = state.messages.map(message => {
    const row = el("div", "agent-message");
    row.dataset.role = message.role;
    row.append(el("strong", "", message.role === "user" ? "You" : "Agent"), document.createTextNode(message.text));
    return row;
  });
  if (state.proposal) {
    const proposal = state.proposal;
    const review = el("div", "agent-plan");
    const kind = proposal.visual_program ? "visual program" : proposal.recipe ? "recipe" : "source";
    review.append(el("strong", "", proposal.applied ? "Applied changes" : "Review " + kind + " changes"));
    if (proposal.path) review.append(el("p", "quiet mono", proposal.path));
    if (proposal.diff) review.append(renderDiff(proposal.diff));
    const preflight = proposal.preflight;
    if (preflight) {
      const count = preflight.point_count;
      if (count != null) review.append(el("p", "quiet", count.toLocaleString() + " planned points"));
      if (preflight.target || preflight.backend) review.append(el("p", "quiet", [preflight.target, preflight.backend].filter(Boolean).map(value => formatValue(value)).join(" · ")));
      if (preflight.check) review.append(el("p", "quiet", preflight.check));
    }
    const actions = el("div", "agent-actions");
    if (proposal.applied && proposal.visual_program) {
      actions.append(button("Open visual program", () => work(() => awaitVisualFile(proposal.path)), "button small"));
    } else if (proposal.applied && proposal.recipe && state.recipe) {
      actions.append(button(hardwareBacked(state.recipe?.recipe) ? "Review hardware run" : "Run simulation", () => work(() => submit("run")), "button primary small"));
    } else if (proposal.id && proposal.state !== "applied") {
      actions.append(button("Apply " + kind + " change", () => work(applyProposal), "button primary small"));
    }
    review.append(actions);
    messages.push(review);
  }
  container.replaceChildren(...messages);
}

async function sendAgent(prompt) {
  if (state.recipeDirty) throw new Error("Save the current recipe changes before asking the agent to modify the experiment.");
  if (!prompt.trim()) return;
  state.messages.push({ role: "user", text: prompt });
  state.proposal = null;
  byId("agent-prompt").value = "";
  renderAgent();
  const params = { path: state.recipe.path, revision: state.recipe.revision, prompt };
  if (state.run) params.run_id = state.run.id;
  if (state.point) params.point_index = state.point.index;
  try {
    const proposal = await rpc("agent_propose", params);
    const text = proposal.summary ?? proposal.answer ?? "Review the proposed change.";
    state.messages.push({ role: "agent", text });
    if (proposal.id || proposal.diff) state.proposal = { ...proposal, path: params.path };
  } catch (error) {
    state.messages.push({ role: "agent", text: error.message });
  }
  renderAgent();
}

async function applyProposal() {
  const proposal = state.proposal;
  if (state.recipeDirty) throw new Error("Save or discard the current recipe edits before applying the proposal.");
  if (state.fileDirty && state.file.path === proposal.path) throw new Error("Save or discard the current source edits before applying the proposal.");
  if (visualEditor?.dirty && visualEditor.path === proposal.path) throw new Error("Save or discard the visual program draft before applying the proposal.");
  const updated = await rpc("agent_apply", { id: proposal.id });
  if (proposal.recipe) {
    state.recipe = updated.recipe && updated.path && updated.revision ? updated : await rpc("read_recipe", { path: proposal.path });
    state.recipeDraft = null;
    renderRecipe();
  }
  if (state.file?.path === proposal.path && !state.file.snapshot) {
    await openSource(proposal.path, null, null, true);
  }
  if (proposal.visual_program && visualEditor.path === proposal.path) await visualEditor.open(proposal.path, {force: true});
  proposal.applied = true;
  renderAgent();
  status("Applied agent proposal to " + proposal.path);
}

function visualNumber(text) {
  const trimmed = String(text).trim();
  if (!trimmed) throw new Error("Complete every operation field.");
  const numeric = Number(trimmed);
  return Number.isFinite(numeric) ? numeric : trimmed;
}

function registerRoutine(sourcePath = state.file?.path) {
  if (!sourcePath) return;
  const metadata = generatedMetadata.get(sourcePath);
  const panel = byId("recipe-registration");
  const header = el("header", "panel-header");
  header.append(el("h3", "", "Create experiment"), el("span", "quiet mono", sourcePath));
  const form = el("form", "confirmation-body");
  const fields = el("div", "optional-grid");
  const base = sourcePath.split("/").at(-1).replace(/\.[^.]+$/, "");
  const fileText = state.file?.path === sourcePath ? state.file.text : "";
  const fromName = /(?:def\s+|func\.func\s+@|fn\s+)([A-Za-z_][A-Za-z0-9_]*)\s*\(/.exec(fileText)?.[1];
  const guess = sourcePath.endsWith(".pulse.json") ? "visual" : sourcePath.endsWith(".py") ? "python" : sourcePath.endsWith(".rs") ? "rust" : /\.mlir(?:bc)?$/.test(sourcePath) ? "mlir" : sourcePath.endsWith(".packed") ? "packed" : "command";
  const paths = new Set(state.files.map(file => file.path));
  let draftPath = "experiments/" + base + ".lab.json";
  for (let index = 2; paths.has(draftPath); index++) draftPath = "experiments/" + base + "-" + index + ".lab.json";
  addField(fields, "Experiment name", "name", base).required = true;
  addField(fields, "Recipe path", "path", draftPath).required = true;
  const kindLabel = el("label", "", "Routine adapter");
  const kindSelector = el("select");
  kindSelector.name = "kind";
  for (const kind of ["visual", "python", "rust", "mlir", "packed", "command"]) kindSelector.append(option(kind, kind, kind === guess));
  kindLabel.append(kindSelector);
  fields.append(kindLabel);
  const entry = addField(fields, "Entry point", "entry", metadata?.entry ?? fromName ?? "main");
  const currentRecipe = state.recipe?.recipe.routine?.source === sourcePath ? state.recipe.recipe : null;
  addField(fields, "Target", "target", currentRecipe?.target ?? "").required = true;
  const baseOptions = currentRecipe?.routine?.kind === guess ? currentRecipe.routine.options ?? {} : {};
  const defaults = { ...baseOptions, ...metadata?.routine_options };
  const loweringLabel = el("label", "", "Visual compiler");
  const lowering = el("select");
  lowering.name = "language";
  lowering.append(option("", "Select a compiler"), option("rust", "Rust"), option("python", "Python"));
  lowering.value = metadata?.language ?? defaults.language ?? "";
  loweringLabel.append(lowering);
  fields.append(loweringLabel);
  function showAdapterFields() {
    const visual = kindSelector.value === "visual";
    entry.closest("label").hidden = visual;
    entry.required = !visual;
    loweringLabel.hidden = !visual;
    lowering.required = visual;
  }
  kindSelector.addEventListener("change", showAdapterFields);
  showAdapterFields();
  addField(fields, "Routine options (JSON)", "options", JSON.stringify(defaults), "textarea");
  const parameters = Object.fromEntries((metadata?.parameters ?? []).map(parameter => [parameter.name, parameter.default]));
  addField(fields, "Fixed parameters (JSON)", "parameters", JSON.stringify(parameters), "textarea");
  addField(fields, "Worker command (JSON array, optional)", "command", "", "textarea");
  const actions = el("div", "view-actions");
  const submitRecipe = el("button", "button primary small", "Create experiment");
  submitRecipe.type = "submit";
  actions.append(submitRecipe, button("Cancel", () => { panel.hidden = true; }));
  form.append(fields, actions);
  panel.replaceChildren(header, form);
  panel.hidden = false;
  showView("source");
  form.elements.name.focus();
  form.addEventListener("submit", event => {
    event.preventDefault();
    work(async () => {
      if (state.recipeDirty) throw new Error("Save the current recipe before creating another experiment.");
      const data = new FormData(form);
      const name = String(data.get("name")).trim();
      const path = String(data.get("path")).trim();
      let options, parameters, command;
      try {
        options = JSON.parse(String(data.get("options") || "{}"));
        parameters = JSON.parse(String(data.get("parameters") || "{}"));
        command = data.get("command") ? JSON.parse(String(data.get("command"))) : undefined;
      } catch {
        throw new Error("Routine options, fixed parameters, and worker commands must be valid JSON.");
      }
      const routine = { kind: data.get("kind"), source: sourcePath, entry: data.get("entry"), options };
      if (routine.kind === "visual") {
        delete routine.entry;
        routine.options = {...options, language: data.get("language")};
      }
      if (command !== undefined) routine.command = command;
      await rpc("create_recipe", { path, recipe: {
        version: 1, name, target: data.get("target"), backend: "simulator", routine, axes: [], parameters,
      } });
      panel.hidden = true;
      await refreshWorkspace();
      await openRecipe(path);
      status("Created " + path);
    });
  });
}

function installGenerator() {
  const source = byId("source-view");
  const panel = el("details", "panel creator");
  const title = el("summary", "panel-header", "Generate routine from pulse operations");
  const form = el("form");
  const fields = el("div", "optional-grid");
  const name = addField(fields, "Routine name", "name", "pulse_draft");
  name.required = true;
  const label = el("label", "", "Language");
  const language = el("select");
  language.name = "language";
  language.append(option("python", "Python", true), option("rust", "Rust"));
  label.append(language);
  fields.append(label);
  const operations = el("div", "operations");
  const output = el("div", "generator-preview");
  const templates = {
    frequency: { label: "Shift frequency", fields: [["Hz or parameter", "hz", "detuning_hz"]] },
    gaussian: { label: "Gaussian drive", fields: [["Duration (ns)", "duration_ns", 32], ["Sigma (ns)", "sigma_ns", 8], ["Amplitude or parameter", "amplitude", "amplitude"]] },
    square: { label: "Square drive", fields: [["Duration (ns)", "duration_ns", 32], ["Amplitude or parameter", "amplitude", "amplitude"]] },
    wait: { label: "Delay", fields: [["Duration (ns)", "duration_ns", 16]] },
    phase: { label: "Shift phase", fields: [["Radians or parameter", "radians", 0]] },
    calibrated_gate: { label: "Calibrated gate", fields: [["Gate", "gate", "X90"]] },
    measure: { label: "Calibrated measurement", fields: [] },
    conditional_gate: { label: "Gate on last measurement", fields: [["Gate", "gate", "X"]] },
  };
  function appendOperation(kind) {
    const row = el("div", "operation");
    const chooser = el("select");
    chooser.setAttribute("aria-label", "Pulse operation");
    for (const [key, setup] of Object.entries(templates)) chooser.append(option(key, setup.label, key === kind));
    const content = el("div", "operation");
    function updateOperation() {
      content.replaceChildren();
      const template = templates[chooser.value];
      for (const [caption, key, defaultValue] of template.fields) {
        if (key === "gate") {
          const label = el("label", "", caption);
          const gate = el("select");
          gate.name = key;
          for (const value of ["X", "X90", "Y", "Y90", "Z", "S", "T"]) gate.append(option(value, value, value === defaultValue));
          label.append(gate);
          content.append(label);
          continue;
        }
        const numeric = ["duration_ns", "sigma_ns"].includes(key);
        const field = addField(content, caption, key, defaultValue, numeric ? "number" : "text");
        field.required = true;
        if (numeric) field.min = "0";
      }
      row.dataset.kind = chooser.value;
      output.replaceChildren();
    }
    chooser.addEventListener("change", updateOperation);
    row.append(chooser, content, button("Remove", () => { row.remove(); output.replaceChildren(); }));
    operations.append(row);
    updateOperation();
  }
  appendOperation("frequency");
  appendOperation("gaussian");
  const actions = el("div", "view-actions");
  const generate = el("button", "button primary small", "Generate source");
  generate.type = "submit";
  actions.append(button("Add operation", () => appendOperation("wait")), generate);
  form.append(fields, operations, actions, output);
  panel.append(title, form);
  source.append(panel);
  form.addEventListener("input", () => output.replaceChildren());
  form.addEventListener("submit", event => {
    event.preventDefault();
    work(async () => {
      const steps = [...operations.children].map(row => ({
        kind: row.dataset.kind,
        ...Object.fromEntries([...row.querySelectorAll("input[name], select[name]")].map(field => [field.name, visualNumber(field.value)])),
      }));
      if (!steps.length) throw new Error("Add at least one pulse operation.");
      const draft = await rpc("generate_routine", { language: language.value, name: name.value, operations: steps });
      const proposal = el("pre", "generator-output", draft.text);
      const path = el("input");
      path.value = draft.suggested_path;
      path.setAttribute("aria-label", "New source path");
      const save = button("Create source file", () => work(async () => {
        if (state.fileDirty) throw new Error("Save the open source before creating a file.");
        const file = await rpc("create_file", { path: path.value, text: draft.text });
        generatedMetadata.set(file.path ?? path.value, draft);
        await refreshWorkspace();
        await openSource(file.path ?? path.value);
        status("Created " + (file.path ?? path.value));
      }));
      const review = el("div", "view-actions");
      review.append(path, save);
      output.replaceChildren(proposal, review);
    });
  });
}

function installSplitter(splitter, split, vertical, property) {
  const min = Number(splitter.getAttribute("aria-valuemin"));
  const max = Number(splitter.getAttribute("aria-valuemax"));
  function setSplit(percentage) {
    const adjusted = Math.min(max, Math.max(min, percentage));
    split.style.setProperty(property, adjusted + "%");
    splitter.setAttribute("aria-valuenow", String(Math.round(adjusted)));
  }
  splitter.addEventListener("pointerdown", event => splitter.setPointerCapture(event.pointerId));
  splitter.addEventListener("pointermove", event => {
    if (!splitter.hasPointerCapture(event.pointerId)) return;
    const rect = split.getBoundingClientRect();
    const percentage = vertical ? (event.clientY - rect.top) / rect.height : (event.clientX - rect.left) / rect.width;
    if (Number.isFinite(percentage)) setSplit(percentage * 100);
  });
  splitter.addEventListener("keydown", event => {
    const [less, more] = vertical ? ["ArrowUp", "ArrowDown"] : ["ArrowLeft", "ArrowRight"];
    if (![less, more, "Home", "End"].includes(event.key)) return;
    event.preventDefault();
    if (event.key === "Home" || event.key === "End") setSplit(event.key === "Home" ? min : max);
    else setSplit(Number(splitter.getAttribute("aria-valuenow")) + (event.key === less ? -3 : 3));
  });
}

function installAppearance() {
  function display(theme) {
    document.documentElement.dataset.theme = theme;
    byId("toggle-theme").textContent = theme === "light" ? "☾" : "☼";
    byId("toggle-theme").setAttribute("aria-label", theme === "light" ? "Switch to dark appearance" : "Switch to light appearance");
    renderResults();
    if (state.view === "controller") renderSchedule();
  }
  let saved = null;
  try { saved = localStorage.getItem("pulse-lab-theme"); } catch { /* Storage may be disabled. */ }
  display(saved || (matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark"));
  byId("toggle-theme").addEventListener("click", () => {
    const theme = document.documentElement.dataset.theme === "light" ? "dark" : "light";
    try { localStorage.setItem("pulse-lab-theme", theme); } catch { /* Theme still applies. */ }
    display(theme);
  });
}

function install() {
  const editor = byId("editor");
  sourceEditor = installSourceEditor(editor);
  compilerOutput = installCompilerOutput(byId("compilation-output"), {
    readArtifact: (name, {runId, pointIndex}) => rpc("read_artifact", {id: runId, name, index: pointIndex}),
    openSourceLine: openCompilerLocation,
  });
  visualEditor = installVisualEditor(byId("visual-view"), {
    rpc, status, files: () => state.files, recipes: () => state.recipes,
    activeProgram: () => state.run?.recipe_path === state.recipe?.path ? state.run?.visual_source : null,
    refresh: async () => { await refreshWorkspace(); renderFileTree(); }, openSource: path => work(() => openSource(path)),
    registerRoutine: (path, metadata) => { generatedMetadata.set(path, metadata); registerRoutine(path); },
    graphRoutines: () => Boolean(state.capabilities?.routine_adapters?.visual),
    openRun: id => work(async () => { await openRun(id); showView("controller"); }),
    onCompiled: recordCompilerRun,
    onUseSource: draft => work(() => useGeneratedSource(draft)),
  });
  function switchView(view) {
    showView(view);
    renderFileTree();
    if (view === "source" && !state.file) {
      const path = state.recipe?.recipe.routine?.source;
      if (path && !/\.(?:packed|mlirbc)$/i.test(path)) work(() => openSource(path));
    } else if (view === "source") {
      work(() => prepareCompilerRecipe());
    }
  }
  findAll("[data-view]").forEach(item => item.addEventListener("click", () => switchView(item.dataset.view)));
  byId("toggle-builder").addEventListener("click", () => {
    state.builderExpanded = !state.builderExpanded;
    placeBuilder();
  });
  byId("compiler-file").addEventListener("change", event => {
    const path = event.target.value;
    work(async () => {
      try {
        if (path) await openSource(path);
      } finally {
        renderCompilerFiles();
      }
    });
  });
  byId("compiler-recipe").addEventListener("change", event => {
    const path = event.target.value;
    work(async () => {
      await prepareCompilerRecipe(path);
      queueAutoCompile();
    });
  });
  byId("compiler-point").addEventListener("change", queueAutoCompile);
  byId("auto-compile").addEventListener("change", queueAutoCompile);
  byId("cancel-compile").addEventListener("click", async () => {
    const request = state.compileRequest;
    if (!request?.id) return;
    try {
      await rpc("cancel_run", {id: request.id});
    } catch (error) {
      status(error.message, true);
    }
  });
  find("[data-side=agent]").addEventListener("click", () => showAssistant(true));
  byId("close-agent").addEventListener("click", () => showAssistant(false));
  find("[data-show-controller]").addEventListener("click", () => showView("controller"));
  const menus = findAll(".header-menu");
  menus.forEach(menu => menu.querySelector("summary").addEventListener("click", () => {
    menus.filter(other => other !== menu).forEach(other => { other.open = false; });
  }));
  document.addEventListener("click", event => {
    if (!event.target.closest(".header-menu")) menus.forEach(menu => { menu.open = false; });
  });
  byId("experiment-select").addEventListener("change", event => {
    const selection = event.target.value;
    work(async () => {
      try {
        await openRecipe(selection);
      } finally {
        if (state.recipe) byId("experiment-select").value = state.recipe.path;
      }
    });
  });
  byId("recipe").addEventListener("input", () => {
    dismissHardware();
    state.recipeDirty = true;
    renderRecipeCount();
    updateButtons();
  });
  byId("recipe").addEventListener("submit", event => {
    event.preventDefault();
    work(saveRecipe);
  });
  byId("validate").addEventListener("click", () => work(validateRecipe));
  byId("compile").addEventListener("click", () => work(() => submit("compile")));
  byId("compile-source").addEventListener("click", compileCurrentSource);
  byId("compiler-controller").addEventListener("click", () => work(async () => {
    const context = compilerContext();
    if (!context.run?.id) return;
    if (state.run?.id !== context.run.id) await openRun(context.run.id);
    showView("controller");
  }));
  byId("sweep-analysis-link").addEventListener("click", () => {
    const analysis = byId("sweep-analysis");
    if (analysis) {
      analysis.open = true;
      analysis.scrollIntoView?.({block: "nearest"});
      analysis.querySelector("summary").focus();
    }
  });
  byId("run").addEventListener("click", () => work(() => submit("run")));
  byId("refresh-workspace").addEventListener("click", () => work(() => refreshWorkspace(true)));
  byId("cancel-run").addEventListener("click", () => work(async () => {
    if (!state.run) return;
    await rpc("cancel_run", { id: state.run.id });
    await openRun(state.run.id);
    await refreshRuns();
  }));
  byId("result-metric").addEventListener("change", event => {
    state.metric = event.currentTarget.value;
    state.analysis = null;
    state.calibration = null;
    renderResults();
  });
  byId("compare-run").addEventListener("change", event => {
    const choice = event.currentTarget.value;
    work(async () => {
      if (choice) {
        const [run, summary] = await Promise.all([
          rpc("get_run", { id: choice }), rpc("compare_runs", { first: state.run.id, second: choice }),
        ]);
        state.compare = { run, summary };
      } else {
        state.compare = null;
      }
      renderResults();
    });
  });
  byId("step-back").addEventListener("click", () => selectEvent(Math.max(0, (state.event ?? 1) - 1)));
  byId("step-next").addEventListener("click", () => selectEvent((state.event ?? -1) + 1));
  byId("save-file").addEventListener("click", () => work(saveSource));
  byId("register-routine").addEventListener("click", () => registerRoutine());
  byId("reload-file").addEventListener("click", () => work(async () => {
    if (state.fileDirty && !window.confirm("Reload and discard unsaved changes to this file?")) return;
    await openSource(state.file.path, null, null, true);
  }));
  editor.addEventListener("input", () => {
    state.fileDirty = editor.value !== state.file?.text.replace(/\r\n?/g, "\n");
    feedback("file-feedback", state.fileDirty ? "Unsaved source edits" : "");
    updateLineNumbers();
    updateButtons();
    renderCompilerOutput();
    queueAutoCompile();
  });
  editor.addEventListener("select", editorPosition);
  editor.addEventListener("click", editorPosition);
  editor.addEventListener("keyup", editorPosition);
  editor.addEventListener("scroll", () => { byId("line-numbers").scrollTop = editor.scrollTop; });
  byId("agent-form").addEventListener("submit", event => {
    event.preventDefault();
    work(() => sendAgent(byId("agent-prompt").value));
  });
  byId("proposal-form").addEventListener("submit", event => {
    event.preventDefault();
    work(async () => {
      const proposal = await rpc("agent_status", { id: byId("proposal-id").value.trim() });
      state.proposal = { ...proposal, applied: proposal.state === "applied" };
      renderAgent();
    });
  });
  window.addEventListener("keydown", event => {
    if (event.key === "Escape") {
      if (!byId("agent-drawer").hidden) showAssistant(false);
      const menu = find(".header-menu[open]");
      if (menu) {
        menu.open = false;
        menu.querySelector("summary").focus();
      }
    }
    if ((event.metaKey || event.ctrlKey) && event.key === "Enter" && state.view === "source") {
      event.preventDefault();
      compileCurrentSource();
      return;
    }
    if (!(event.metaKey || event.ctrlKey) || event.key.toLowerCase() !== "s") return;
    event.preventDefault();
    if (state.view === "source" && state.fileDirty) work(saveSource);
    if (state.view === "experiment" && state.recipeDirty && byId("recipe").reportValidity()) work(saveRecipe);
    if (state.view === "visual") visualEditor?.save();
  });
  window.addEventListener("beforeunload", event => {
    if (state.fileDirty || state.recipeDirty || visualEditor?.dirty) {
      event.preventDefault();
      event.returnValue = "";
    }
  });
  window.addEventListener("focus", () => {
    if (state.workspace) work(detectExternalChanges);
  });
  installGenerator();
  installSplitter(byId("source-resize"), byId("source-split"), false, "--compiler-width");
  installSplitter(byId("builder-resize"), byId("compiler-left"), true, "--builder-height");
  installAppearance();
  updateButtons();
  renderCompilerOutput();
  work(async () => {
    await refreshWorkspace();
    const query = new URLSearchParams(window.location.search);
    const path = query.get("source");
    if (query.get("mode") === "register" && state.files.some(file => file.path === path)) {
      if (!/\.(?:packed|mlirbc)$/i.test(path)) await openSource(path);
      registerRoutine(path);
    }
  });
}

install();
