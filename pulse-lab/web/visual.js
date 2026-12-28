// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { scheduleEvents, showTimeline } from "./charts.js";

const emptyProgram = name => ({version: 2, name, channels: [], parameters: [], operations: []});
const copy = value => JSON.parse(JSON.stringify(value));
const maxHistoryEntries = 40;
const maxHistoryCharacters = 8 * 1024 * 1024;
const sourceLanguages = [
  {value: "python", label: "Python"},
  {value: "mlir", label: "Pulse MLIR"},
];
const sourceLanguageLabel = language => sourceLanguages.find(item => item.value === language)?.label ?? language;
const quickOperations = [
  {kind: "gaussian", mark: "∿", label: "Gaussian"},
  {kind: "square", mark: "⊓", label: "Square"},
  {kind: "measure", mark: "M", label: "Measure"},
  {kind: "wait", mark: "Δ", label: "Delay"},
];
const isReferenceField = field => ["channel", "channels", "scalar", "parameter", "waveform", "measurement", "probe", "pending", "block", "numeric_result"].includes(field.type);
const tileLabels = {
  gaussian_square: "Gaussian square",
  gaussian_area: "Gaussian area",
  drag_area: "DRAG area",
  sync: "Sync",
  schedule_region: "Schedule policy",
  include: "Include block",
  conditional: "Measure branch",
  conditional_logic: "Logic branch",
  leave_if: "Exit repeat",
  classical_submit: "Submit function",
  classical_wait: "Await result",
  classical_compare: "Compare result",
  variable_wait: "Runtime delay",
  move: "Move qudits",
  definition_call: "Call calibration",
  expectation: "Expectation",
};
const arithmetic = new Map([
  ["+", {label: "Add", mark: "+"}], ["-", {label: "Subtract", mark: "−"}],
  ["*", {label: "Multiply", mark: "×"}], ["/", {label: "Divide", mark: "÷"}], ["neg", {label: "Negate", mark: "−"}],
]);

const literalTimed = new Set(["square", "gaussian", "drag", "cosine", "tanh_ramp", "gaussian_square", "wait"]);
const toneChanges = new Set(["frequency", "set_frequency", "phase", "set_phase"]);

export function draftLaneTiming(items, channels, clock, describe, affected) {
  const lanes = new Map(channels.map(channel => [channel.id, {end: 0, delay: undefined}]));
  const waveforms = new Map();
  const events = [];
  const cycles = value => typeof value === "number" && Number.isSafeInteger(Math.round(value * clock))
    ? Math.round(value * clock) : undefined;
  for (const op of items) {
    const profile = describe(op);
    const duration = op.duration_ns ?? profile.fields.find(field => field.name === "duration_ns")?.default;
    if (op.kind === "waveform") {
      if (op.result && literalTimed.has(op.shape)) waveforms.set(op.result, cycles(duration));
      continue;
    }
    if (["waveform_math", "round_period", "expectation"].includes(op.kind)) continue;
    if (op.kind === "sync") {
      const synchronized = (op.channels ?? []).map(channel => lanes.get(channel)).filter(Boolean);
      const end = synchronized.every(lane => lane.end !== undefined) ? Math.max(0, ...synchronized.map(lane => lane.end)) : undefined;
      for (const lane of synchronized) Object.assign(lane, {end, delay: undefined});
      continue;
    }
    const lane = lanes.get(op.channel);
    if (lane && toneChanges.has(op.kind)) {
      lane.delay = undefined;
      continue;
    }
    const literal = literalTimed.has(op.kind);
    const envelope = ["play", "drive_waveform", "measure", "probe"].includes(op.kind);
    const length = literal ? cycles(duration) : envelope ? waveforms.get(op.waveform) : undefined;
    if (lane && length > 0 && lane.end !== undefined && Number.isSafeInteger(lane.end + length)) {
      const priorDelay = lane.delay;
      const width = op.kind === "gaussian_square" ? cycles(op.width_ns ?? 16) : undefined;
      const resizable = literal && typeof duration === "number" && (op.kind !== "gaussian_square" || width !== undefined);
      const start = lane.end;
      events.push({op, start, length, priorDelay, resizable, width, name: profile.label});
      lane.end += length;
      lane.delay = op.kind === "wait" ? {op, start} : undefined;
      continue;
    }
    for (const id of affected(op)) {
      const item = lanes.get(id);
      if (item) Object.assign(item, {end: undefined, delay: undefined});
    }
  }
  return events;
}

export function snappedTiming(event, field, cycles) {
  if (!Number.isSafeInteger(cycles)) throw new Error("Enter a finite time on the controller clock.");
  if (field === "start") return Math.max(event.priorDelay ? event.priorDelay.start + 1 : event.start, cycles);
  if (!event.resizable) return event.length;
  if (event.width === undefined) return Math.max(1, cycles);
  return event.width + 2 * Math.max(1, Math.round((cycles - event.width) / 2));
}

function operationAtSourceLine(line, sourceMap) {
  if (!Number.isSafeInteger(line) || line < 1) return null;
  let operation = null;
  let narrowestSpan = Infinity;
  for (const [id, mapping] of Object.entries(sourceMap ?? {})) {
    const start = Number.isSafeInteger(mapping) ? mapping : mapping?.start_line;
    const end = Number.isSafeInteger(mapping) ? mapping : mapping?.end_line;
    if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || line < start || line > end) continue;
    const span = end - start;
    if (span < narrowestSpan) {
      operation = id;
      narrowestSpan = span;
    } else if (span === narrowestSpan) {
      operation = null;
    }
  }
  return operation;
}

export function recordedVisualOperation(event, run) {
  if (!event || run.stale) return null;
  if (typeof event.operation_id === "string" && event.operation_id) return event.operation_id;
  if (event.visual_source_kind === "unique-input-operation") return null;
  const path = run.visual_source?.source ?? run.recipe?.routine?.source;
  const source = event.source ?? event.location;
  if (!path || (source?.path ?? source?.file) !== path || source?.kind === "unique-input-operation") return null;
  return operationAtSourceLine(source.line, run.visualMap);
}

function isExpression(value) {
  return value !== null && typeof value === "object" && arithmetic.has(value.op);
}

function scalarText(value, depth = 0) {
  if (!isExpression(value)) return value === null || value === undefined || value === "" ? "—" : String(value);
  if (depth >= 8) return "…";
  const format = item => scalarText(item, depth + 1);
  if (value.op === "neg") return "−(" + format(value.value) + ")";
  const plain = format(value.left) + " " + arithmetic.get(value.op).mark + " " + format(value.right);
  return depth ? "(" + plain + ")" : plain;
}

function evaluateScalar(value, parameters, depth = 0) {
  if (typeof value === "number") return value;
  if (typeof value === "string") return parameters.find(parameter => parameter.name === value)?.default;
  if (!isExpression(value) || depth >= 8) return undefined;
  const evaluate = operand => evaluateScalar(operand, parameters, depth + 1);
  if (value.op === "neg") return -evaluate(value.value);
  const left = evaluate(value.left);
  const right = evaluate(value.right);
  if (left === undefined || right === undefined) return undefined;
  if (value.op === "+") return left + right;
  if (value.op === "-") return left - right;
  if (value.op === "*") return left * right;
  return left / right;
}

function expressionUnits(value, parameters, depth = 0) {
  if (typeof value === "string") {
    const unit = parameters.find(parameter => parameter.name === value)?.unit;
    return unit ? [unit] : [];
  }
  if (!isExpression(value) || depth >= 8) return [];
  return (value.op === "neg" ? [value.value] : [value.left, value.right]).flatMap(operand => expressionUnits(operand, parameters, depth + 1));
}

function firstOperand(value) {
  return isExpression(value) ? firstOperand(value.op === "neg" ? value.value : value.left) : value;
}

function mapScalarNames(value, replace, depth = 0) {
  if (typeof value === "string") return replace(value);
  if (!isExpression(value) || depth >= 8) return value;
  const sub = operand => mapScalarNames(operand, replace, depth + 1);
  return value.op === "neg" ? {op: value.op, value: sub(value.value)} : {op: value.op, left: sub(value.left), right: sub(value.right)};
}

function node(tag, css, text) {
  const result = document.createElement(tag);
  if (css) result.className = css;
  if (text !== undefined) result.textContent = text;
  return result;
}

function control(text, callback, css = "button small") {
  const result = node("button", css, text);
  result.type = "button";
  result.addEventListener("click", callback);
  return result;
}

function nameOf(item) {
  return item?.label || item?.name || item?.id || item?.kind;
}

function slug(text) {
  const result = text.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "");
  return /^[a-z]/.test(result) ? result : "pulse_" + (result || "routine");
}

function byValue(options, value) {
  return options.find(item => item.value === value);
}

function dropdown(values, value, title, change) {
  const select = node("select");
  select.setAttribute("aria-label", title);
  values.forEach(item => select.add(new Option(item.label, item.value)));
  if (value !== null && value !== undefined && !byValue(values, String(value))) {
    select.add(new Option(String(value) + " · unavailable", String(value)));
  }
  select.value = value ?? "";
  select.addEventListener("change", () => change(select.value));
  return select;
}

function textField(parent, label, value, change, options = {}) {
  const wrapper = node("label", "visual-field", label);
  const field = node(options.multiline ? "textarea" : "input");
  field.value = value ?? "";
  field.spellcheck = false;
  if (options.multiline) field.rows = options.rows ?? 3;
  if (options.number) {
    field.type = "number";
    field.step = options.integer ? "1" : "any";
    if (options.min !== undefined) field.min = options.min;
    if (options.max !== undefined) field.max = options.max;
  }
  if (options.placeholder) field.placeholder = options.placeholder;
  field.addEventListener(options.event || "change", () => {
    field.setCustomValidity("");
    if (!field.reportValidity()) return;
    try {
      change(options.number ? (field.value === "" ? null : field.valueAsNumber) : field.value);
    } catch (error) {
      field.setCustomValidity(error.message);
      field.reportValidity();
    }
  });
  wrapper.append(field);
  parent.append(wrapper);
  return field;
}

function selectionField(parent, label, items, value, callback) {
  const wrapper = node("label", "visual-field", label);
  wrapper.append(dropdown(items, value, label, callback));
  parent.append(wrapper);
}

function noValue(label = "Select…") {
  return {value: "", label};
}

function fieldText(value) {
  if (value === null || value === undefined) return "—";
  if (Array.isArray(value)) return value.join(", ");
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

function choose(options, value, fallback) {
  return value || options.find(item => item.value)?.value || fallback;
}

export function installVisualEditor(root, hooks) {
  const {
    rpc, files, refresh, openSource, registerRoutine, recipes, openRun, status, activeProgram,
    onUseSource, onCompiled, onSaved, graphRoutines, visualContext, graphHistory,
  } = hooks;
  const languages = hooks.languages ? sourceLanguages.filter(item => hooks.languages.includes(item.value)) : sourceLanguages;
  let catalog;
  let profiles;
  let pendingCatalog;
  let counter = 0;
  let refreshFlag = false;
  let phase = "";
  let generationRequest = 0;
  let openRequest = 0;
  let disconnectWaveform = null;
  let disconnectSamplePreview = null;
  let embedded = false;
  let dragged = null;
  let clearDropMarker = () => {};
  const history = [];
  let historyIndex = -1;
  let historySession;
  let historyStatus;
  let currentDraft = null;
  let savedDraft = null;
  const state = {
    program: null, saved: null, draftPath: "", dirty: false, language: languages[0].value, selected: null, scope: "root",
    browse: "operation", preview: null, previewKey: null, emitted: null, run: null, scheduleSelected: null,
    filter: "", collapsed: new Set(), libraryPath: "", libraryAlias: "",
    gridScope: "root", placing: null, outlineOpen: false, inspectorOpen: false, outputTab: "source",
    boardView: "steps", timingClock: null, lastCompileClock: null,
  };
  const title = node("h2", "", "Pulse program");
  const identityLine = node("p", "visual-identity-line quiet");
  const location = node("span", "visual-graph-path mono");
  const draftStatus = node("span", "visual-draft-status");
  identityLine.append(location, draftStatus);
  const actions = node("div", "view-actions");
  const historyActions = node("div", "visual-history-actions");
  historyActions.setAttribute("role", "group");
  historyActions.setAttribute("aria-label", "Edit history");
  const undo = control("Undo", () => restoreDraft(-1));
  const redo = control("Redo", () => restoreDraft(1));
  undo.title = "Undo graph edit (Ctrl or Command + Z)";
  redo.title = "Redo graph edit (Ctrl or Command + Shift + Z)";
  undo.setAttribute("aria-keyshortcuts", "Control+Z Meta+Z");
  redo.setAttribute("aria-keyshortcuts", "Control+Shift+Z Meta+Shift+Z Control+Y");
  historyActions.append(undo, redo);
  const viewHead = node("header", "view-header visual-toolbar");
  const heading = node("div", "visual-toolbar-heading");
  const identity = node("div", "visual-graph-identity");
  identity.append(title, identityLine);
  heading.append(identity, historyActions);
  viewHead.append(heading, actions);
  const flash = node("p", "visual-feedback inline-status");
  flash.setAttribute("role", "status");
  flash.hidden = true;
  const workspace = node("div", "visual-workspace");
  const lanes = node("section", "panel visual-lanes");
  const programArea = node("div", "visual-program-area");
  const programBoard = node("section", "panel visual-sequence");
  const inspector = node("section", "panel visual-inspector");
  inspector.id = "visual-inspector";
  inspector.setAttribute("aria-label", "Pulse inspector");
  const builder = node("div", "visual-builder");
  builder.append(lanes, programBoard);
  programArea.append(builder, inspector);
  const output = node("section", "panel visual-output");
  const outputDisclosure = node("details", "visual-output-disclosure");
  const outputSummary = node("summary");
  const outputLabel = node("span", "visual-output-label", "Generated source");
  outputSummary.append(outputLabel, node("span", "visual-output-back", "Back to sequence"));
  outputDisclosure.append(outputSummary);
  const hiddenPalette = node("section", "visual-palette");
  hiddenPalette.id = "visual-palette";
  hiddenPalette.setAttribute("aria-label", "Operation palette");
  hiddenPalette.hidden = true;
  const dialog = node("dialog", "visual-dialog");
  workspace.append(programArea, output);
  root.replaceChildren(viewHead, flash, workspace, dialog);
  root.addEventListener("keydown", handleShortcuts);

  function setEmbedded(value) {
    if (embedded === value) return;
    embedded = value;
    root.classList.toggle("visual-embedded", embedded);
    if (embedded) {
      workspace.prepend(outputDisclosure);
      outputDisclosure.append(output);
    } else {
      workspace.append(output);
      outputDisclosure.remove();
    }
    render();
  }

  function revealOutput() {
    if (embedded) {
      outputDisclosure.open = true;
      window.scrollTo(0, 0);
    } else output.scrollIntoView?.({block: "nearest"});
  }

  function id(prefix) {
    return prefix + "_" + Date.now().toString(36) + "_" + (++counter).toString(36);
  }

  function header(text, right) {
    const result = node("header", "panel-header");
    result.append(node("h3", "", text));
    if (right) result.append(right);
    return result;
  }

  function report(message, error = false) {
    flash.textContent = message;
    flash.hidden = !message;
    flash.dataset.error = String(error);
  }

  function message(error) {
    return error instanceof Error ? error.message : String(error);
  }

  async function perform(text, action) {
    if (phase) return;
    phase = text;
    renderTop();
    if (state.boardView === "timing") renderLanes();
    try {
      await action();
    } catch (error) {
      report(message(error), true);
    } finally {
      phase = "";
      renderTop();
      if (state.boardView === "timing") renderLanes();
    }
  }

  function defaultChannel(kind, carrier = 0) {
    const schema = profiles.channels.get(kind);
    const used = new Set(state.program.channels.map(channel => channel.id));
    const label = kind === "drive" ? "d" : kind === "readout" ? "r" : kind + "_";
    let name = label + carrier;
    for (let i = 2; used.has(name); i++) name = label + carrier + "_" + i;
    const fields = Object.fromEntries((schema?.fields ?? []).filter(field => field.default !== undefined)
      .map(field => [field.name, copy(field.default)]));
    if (schema?.fields?.some(field => field.name === "carrier")) fields.carrier = carrier;
    return { ...fields, id: name, kind };
  }

  function regions(operation) {
    const declared = operationProfile(operation).regions ?? [];
    if (declared.length) return declared;
    return ["body", "else_body"].filter(region => Array.isArray(operation[region]))
      .map(region => ({name: region, label: region === "else_body" ? "Else" : "Body"}));
  }

  function operationProfile(operation) {
    return profiles.operations.get(operation.kind) ?? {kind: operation.kind, label: operation.kind, family: "Additional", fields: []};
  }

  function activeProfile() {
    return state.program.profile ?? catalog.profiles?.[0]?.id ?? "stable";
  }

  function enumerateOperations(items = state.program.operations, parent = null, region = null) {
    return items.flatMap((op, index) => [{op, items, index, parent, region}, ...regions(op).flatMap(section =>
      enumerateOperations(op[section.name] ?? [], op, section.name))]);
  }

  function selectedOperation() {
    return enumerateOperations().find(item => item.op.id === state.selected);
  }

  function scopeKey(owner, region) {
    return owner ? owner.id + ":" + region : "root";
  }

  function scopeDetails(scope, operations = enumerateOperations(), rootItems = state.program.operations) {
    const divider = scope.lastIndexOf(":");
    if (divider !== -1) {
      const owner = operations.find(item => item.op.id === scope.slice(0, divider));
      const region = owner && regions(owner.op).find(group => group.name === scope.slice(divider + 1));
      if (region) return {key: scope, owner, region, items: owner.op[region.name] ?? []};
    }
    return {key: "root", items: rootItems};
  }

  function scopeOptions() {
    function choices(items, path = []) {
      return items.flatMap((op, index) => regions(op).flatMap(region => {
        const nodePath = [...path, (index + 1) + " " + operationProfile(op).label, region.label];
        return [{value: scopeKey(op, region.name), label: nodePath.join(" / ")}, ...choices(op[region.name] ?? [], nodePath)];
      }));
    }
    return [{value: "root", label: "Sequence"}, ...choices(state.program.operations)];
  }

  function insertOperation(profile, scope, index, channel, validate = false) {
    if (state.snapshot || phase) return;
    const op = initializeOperation(profile);
    const field = profile.fields.find(item => item.type === "channel");
    if (channel && field) op[field.name] = channel.id;
    const program = validate ? copy(state.program) : state.program;
    const context = scopeDetails(scope, enumerateOperations(program.operations), program.operations);
    const items = context.owner ? context.owner.op[context.region.name] ??= [] : context.items;
    items.splice(index ?? items.length, 0, op);
    if (validate) {
      const location = channel ? " on " + channel.id : "";
      commitPlacement(program, context.key, op.id, "Placed " + profile.label + location + ".", true);
    } else {
      selectPlacement(context.key, op.id, true);
    }
  }

  function selectPlacement(scope, operation, added = false) {
    if (added) hiddenPalette.hidden = true;
    state.placing = null;
    state.gridScope = scope;
    state.selected = operation;
    state.inspectorOpen = true;
    state.browse = "operation";
    dirty();
    focusSelected();
  }

  function commitPlacement(program, scope, operation, success, added = false) {
    const previous = state.program;
    const before = key();
    void perform("Checking operation placement…", async () => {
      const preview = await rpc("generate_visual", {language: state.language, program});
      if (state.snapshot || state.program !== previous || key() !== before) return;
      state.program = program;
      state.preview = preview;
      state.previewKey = key();
      state.sourceTarget ||= preview.suggested_path;
      selectPlacement(scope, operation, added);
      report(success);
    });
  }

  function initializeOperation(profile) {
    const op = {id: id("op"), kind: profile.kind};
    for (const field of profile.fields ?? []) {
      if (field.type === "channel") {
        const matching = channelOptions(field).filter(item => item.value);
        if (matching.length && !byValue(matching, field.default)) op[field.name] = matching[0].value;
        else if (field.default !== undefined) op[field.name] = copy(field.default);
      } else if (field.type === "channels" && field.default?.length === 0) {
        op[field.name] = channelOptions(field).filter(item => item.value).map(item => item.value);
      } else if (field.type === "block") {
        op[field.name] = Object.keys(state.program.blocks ?? {})[0] ?? "";
      } else if (field.default !== undefined && !(field.type === "transition" && field.optional)) {
        op[field.name] = copy(field.default);
      }
      if (field.output && typeof op[field.name] === "string") {
        const used = new Set(enumerateOperations().flatMap(({op: prior}) => producedResults(prior).map(result => result.name)));
        const base = op[field.name];
        for (let index = 2; used.has(op[field.name]); index++) op[field.name] = base + "_" + index;
      }
    }
    if (op.kind === "expectation") op.metric = nextObservationMetric(op.metric);
    for (const region of profile.regions ?? []) op[region.name] = [];
    if (op.kind === "include") configureBlock(op, op.block);
    return op;
  }

  function blockProgram(alias) {
    const record = state.program.blocks?.[alias];
    return record?.program ?? record ?? null;
  }

  function configureBlock(op, alias) {
    const external = blockProgram(alias);
    const declared = external?.channels ?? [];
    const bindings = {channels: {}, parameters: {}};
    for (const formal of declared) {
      const matching = state.program.channels.filter(channel => channel.kind === formal.kind);
      const chosen = matching.find(channel => channel.id === formal.id) ?? matching.find(channel =>
        channel.carrier !== undefined && channel.carrier === formal.carrier);
      if (chosen || matching.length === 1) bindings.channels[formal.id] = (chosen ?? matching[0]).id;
    }
    Object.assign(op, {block: alias, bindings, outputs: {}});
  }

  function producedResults(op) {
    if (op.kind === "include") {
      const ports = blockProgram(op.block)?.exports ?? {};
      return Object.entries(op.outputs ?? {}).filter(([port, name]) => ports[port] && name)
        .map(([port, name]) => ({name, type: ports[port].type}));
    }
    if (op.kind === "classical_submit" && op.reply === "none") return [];
    if (op.kind === "definition_call") return (op.results ?? []).filter(Boolean).map(name => ({name, type: "measurement"}));
    if (op.kind === "classical_wait") {
      const submit = enumerateOperations().find(item => item.op.kind === "classical_submit" && item.op.result === op.call)?.op;
      const reply = submit?.reply;
      const type = reply === "float" || reply === "integer" ? "numeric_result" : "decision";
      return [{name: op.result, type}, {name: op.in_time_result, type: "decision"}].filter(result => result.name);
    }
    return operationProfile(op).fields.filter(field => field.output && op[field.name]).map(field => ({
      name: op[field.name], type: field.produces ?? field.result_type ?? operationProfile(op).produces,
    }));
  }

  function channelOptions(field) {
    const channels = state.program.channels.filter(ch =>
      (!field.channel_kinds?.length || field.channel_kinds.includes(ch.kind)) && (!field.unnamed || !ch.line));
    return [noValue(field.optional ? "None" : "Select channel…"), ...channels.map(ch => ({value: ch.id, label: ch.id + " · " + (profiles.channels.get(ch.kind)?.label || ch.kind)}))];
  }

  function referenceOptions(field, owner) {
    if (field.type === "channel" || field.type === "channels") return channelOptions(field);
    if (field.type === "parameter") {
      return [noValue("Select parameter…"), ...state.program.parameters.map(parameter => ({value: parameter.name, label: parameter.name}))];
    }
    if (field.type === "block") {
      return [noValue("Select a pinned block…"), ...Object.entries(state.program.blocks ?? {}).map(([alias, item]) => ({
        value: alias, label: alias + " · " + ((item.program ?? item).label || (item.program ?? item).name),
      }))];
    }
    const visible = function search(items, inherited) {
      const scope = [...inherited];
      for (const op of items) {
        if (op === owner) return scope;
        for (const region of regions(op)) {
          const found = search(op[region.name] ?? [], scope);
          if (found) return found;
        }
        scope.push(op);
      }
      return null;
    }(state.program.operations, []) ?? [];
    const choices = [];
    for (const op of visible) {
      for (const output of producedResults(op)) {
        const matches = output.type === field.type || field.type === "measurement" && !field.exclude_decisions && output.type === "decision";
        if (matches) choices.push({value: output.name, label: output.name + " · " + operationProfile(op).label});
      }
    }
    return [noValue("Select " + field.type + "…"), ...choices];
  }

  function draft() {
    return {program: JSON.stringify(state.program), path: state.draftPath, selected: state.selected, scope: state.gridScope};
  }

  function sameDraft(left, right) {
    return left?.program === right?.program && left?.path === right?.path;
  }

  function resetHistory() {
    savedDraft = currentDraft = draft();
    state.dirty = false;
    if (graphHistory) {
      historySession = id("history");
      historyStatus = null;
      graphHistory.reset(historySession);
    } else {
      history.splice(0, history.length, savedDraft);
      historyIndex = 0;
    }
  }

  function graphChanged() {
    state.dirty = !sameDraft(currentDraft, savedDraft);
    if (state.run) state.run.stale = true;
  }

  function dirty(redraw = true) {
    const next = draft();
    if (!sameDraft(currentDraft, next)) {
      const before = currentDraft;
      currentDraft = next;
      graphChanged();
      if (graphHistory) graphHistory.record(historySession, before, next);
      else {
        history.splice(historyIndex + 1, history.length, next);
        while (history.length > 2 && (history.length > maxHistoryEntries ||
          history.reduce((length, entry) => length + entry.program.length, 0) > maxHistoryCharacters)) history.shift();
        historyIndex = history.length - 1;
      }
    }
    if (redraw) render();
    else renderTop();
  }

  function restoreDraft(offset) {
    if (state.snapshot || phase || dialog.open) return false;
    if (graphHistory) return graphHistory.move(historySession, offset);
    const next = history[historyIndex + offset];
    if (!next) return false;
    historyIndex += offset;
    applyDraft(next);
    report(offset < 0 ? "Undid graph edit." : "Redid graph edit.");
    return true;
  }

  function applyDraft(next) {
    const focused = document.activeElement;
    const timing = focused?.dataset.timingControl;
    Object.assign(currentDraft, {selected: state.selected, scope: state.gridScope});
    currentDraft = next;
    state.program = JSON.parse(next.program);
    state.draftPath = next.path;
    const selected = selectedOperation() ?? enumerateOperations().find(item => item.op.id === next.selected);
    state.selected = selected?.op.id ?? null;
    state.gridScope = selected ? scopeKey(selected.parent, selected.region) : scopeDetails(next.scope).key;
    state.scope = scopeDetails(state.scope).key;
    state.placing = null;
    graphChanged();
    render();
    if (focused === undo || focused === redo) {
      (focused.disabled ? (focused === undo ? redo : undo) : focused).focus({preventScroll: true});
    } else if (timing) {
      (Array.from(lanes.querySelectorAll("[data-timing-control]")).find(control =>
        control.dataset.timingControl === timing && control.dataset.operation === state.selected) ??
        lanes.querySelector("[data-timing-control]:not(:disabled)") ?? lanes.querySelector(".visual-add-operation"))?.focus({preventScroll: true});
    } else if (focused?.closest("[data-visual-operation]")) {
      if (selected) focusSelected();
      else lanes.querySelector(".visual-add-operation:not(:disabled)")?.focus({preventScroll: true});
    }
    return true;
  }

  function restoreSharedDraft(session, next) {
    return Boolean(graphHistory && session === historySession && next && !state.snapshot && !phase && !dialog.open && applyDraft(next));
  }

  function setSharedHistory(session, next) {
    if (session !== historySession) return;
    const focused = document.activeElement;
    historyStatus = next;
    renderTop();
    if ((focused === undo || focused === redo) && focused.disabled) {
      (focused === undo ? redo : undo).focus({preventScroll: true});
    }
  }

  function focusSelected() {
    const tile = Array.from(lanes.querySelectorAll("[data-visual-operation]")).find(item => item.dataset.visualOperation === state.selected);
    tile?.focus({preventScroll: true});
    tile?.scrollIntoView?.({block: "nearest", inline: "nearest"});
  }

  function selectOperation(op, {focus = false, browse = "operation"} = {}) {
    const item = enumerateOperations().find(entry => entry.op === op);
    state.gridScope = scopeKey(item?.parent, item?.region);
    state.placing = null;
    state.selected = op.id;
    state.inspectorOpen = true;
    state.browse = browse;
    render();
    if (focus) focusSelected();
  }

  function move(item, offset) {
    const index = item.index + offset;
    if (index < 0 || index >= item.items.length) return;
    moveOperation(item, offset > 0 ? index + 1 : index);
  }

  function moveOperation(item, insertion, binding) {
    if (state.snapshot || phase) return;
    const index = insertion > item.index ? insertion - 1 : insertion;
    if (index === item.index && !binding) return;
    const program = copy(state.program);
    const selected = enumerateOperations(program.operations).find(entry => entry.op.id === item.op.id);
    if (!selected) return;
    selected.items.splice(selected.index, 1);
    if (binding) selected.op[binding.field] = binding.channel.id;
    selected.items.splice(index, 0, selected.op);
    const location = binding ? " on " + binding.channel.id : "";
    commitPlacement(program, scopeKey(item.parent, item.region), item.op.id,
      "Moved " + operationProfile(item.op).label + " to step " + (index + 1) + location + ".");
  }

  function duplicate(item) {
    const result = copy(item.op);
    const suffix = id("v").slice(-6);
    const definitions = new Map();
    const descendants = enumerateOperations([result]);
    for (const {op} of descendants) {
      op.id = id("op");
      if (op.kind === "expectation") op.metric = nextObservationMetric(op.metric);
      for (const field of operationProfile(op).fields) {
        if (field.output && typeof op[field.name] === "string") {
          definitions.set(op[field.name], op[field.name] + "_" + suffix);
          op[field.name] = definitions.get(op[field.name]);
        }
      }
      if (op.kind === "include") for (const [port, name] of Object.entries(op.outputs ?? {})) {
        if (!name) continue;
        definitions.set(name, name + "_" + suffix);
        op.outputs[port] = definitions.get(name);
      }
      if (op.kind === "definition_call" && Array.isArray(op.results)) op.results = op.results.map(name => {
        definitions.set(name, name + "_" + suffix);
        return definitions.get(name);
      });
    }
    for (const {op} of descendants) {
      for (const field of operationProfile(op).fields) {
        if (!field.output && isReferenceField(field) && definitions.has(op[field.name])) op[field.name] = definitions.get(op[field.name]);
      }
      if (op.kind === "include") for (const [port, value] of Object.entries(op.bindings?.parameters ?? {})) {
        if (definitions.has(value)) op.bindings.parameters[port] = definitions.get(value);
      }
      if (op.expression) rewriteMeasurements(op.expression, label => definitions.get(label) ?? label);
      if (Array.isArray(op.arguments)) {
        for (const argument of op.arguments) if (Array.isArray(argument.measurements)) {
          argument.measurements = argument.measurements.map(label => definitions.get(label) ?? label);
        }
      }
    }
    item.items.splice(item.index + 1, 0, result);
    state.selected = result.id;
    dirty();
    focusSelected();
  }

  function removeOperation(item) {
    item.items.splice(item.index, 1);
    state.selected = item.items[item.index]?.id ?? item.items[item.index - 1]?.id ?? null;
    dirty();
    if (state.selected) focusSelected();
    else lanes.querySelector(".visual-add-operation")?.focus();
  }

  function handleShortcuts(event) {
    if (!profiles) return;
    if (event.key === "Escape" && !hiddenPalette.hidden && hiddenPalette.contains(event.target)) {
      event.preventDefault();
      closePalette();
      return;
    }
    if (event.target.closest("input, textarea, select, [contenteditable]")) return;
    if ((event.ctrlKey || event.metaKey) && !event.altKey) {
      const key = event.key.toLowerCase();
      const offset = key === "z" ? (event.shiftKey ? 1 : -1) : key === "y" && event.ctrlKey ? 1 : 0;
      if (offset && restoreDraft(offset)) {
        event.preventDefault();
        return;
      }
    }
    if (event.key === "Escape" && state.placing) {
      event.preventDefault();
      const kind = state.placing;
      state.placing = null;
      renderLanes();
      lanes.querySelector('[data-quick="' + kind + '"]')?.focus();
      return;
    }
    const item = selectedOperation();
    if (!item || !event.target.closest("[data-visual-operation]")) return;
    if (["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(event.key)) {
      event.preventDefault();
      const offset = event.key === "ArrowRight" || event.key === "ArrowDown" ? 1 : -1;
      if (event.altKey && !state.snapshot) move(item, offset);
      else if (item.items[item.index + offset]) selectOperation(item.items[item.index + offset], {focus: true});
    }
    if (!state.snapshot && (event.key === "Delete" || event.key === "Backspace")) {
      event.preventDefault();
      removeOperation(item);
    }
  }

  function renderTop() {
    historyActions.hidden = !state.program || Boolean(state.snapshot);
    draftStatus.textContent = phase;
    draftStatus.dataset.dirty = String(state.dirty && !phase);
    if (!state.program) {
      title.textContent = embedded ? "Pulse Builder" : "Visual program";
      location.textContent = "";
      actions.replaceChildren();
      return;
    }
    title.textContent = embedded ? "Pulse Builder" : state.program.name || "Untitled pulse program";
    location.textContent = state.draftPath || "New visual program";
    location.title = location.textContent;
    if (!phase) draftStatus.textContent = state.snapshot ? "Recorded" : state.dirty ? "Unsaved edits" : state.saved ? "Saved" : "New draft";
    const changeLanguage = dropdown(languages, state.language,
      "Generate source language", language => {
        state.language = language;
        state.preview = null;
        state.previewKey = null;
        state.sourceTarget = null;
        state.emitted = null;
        state.compileRecipe = null;
        state.run = null;
        render();
      });
    const create = control("New", () => newProgram());
    const save = control("Save program", () => perform("Saving program…", saveProgram), "button");
    const preview = control("Preview source", () => perform("Generating source…", generate), "button primary");
    save.disabled = Boolean(phase) || Boolean(state.snapshot) || !state.dirty && Boolean(state.saved);
    create.disabled = Boolean(phase);
    preview.disabled = Boolean(phase);
    changeLanguage.disabled = Boolean(phase);
    undo.disabled = Boolean(phase) || (graphHistory ? !historyStatus?.canUndo : historyIndex <= 0);
    redo.disabled = Boolean(phase) || (graphHistory ? !historyStatus?.canRedo : historyIndex >= history.length - 1);
    if (graphHistory) {
      undo.title = historyStatus?.undoLabel ? `Undo ${historyStatus.undoLabel}` : "Undo";
      redo.title = historyStatus?.redoLabel ? `Redo ${historyStatus.redoLabel}` : "Redo";
    }
    actions.replaceChildren(create, changeLanguage, save, preview);
    if (!state.snapshot && graphRoutines?.() && state.saved) {
      const register = control("Register graph", () => registerRoutine(state.saved.path, {
        kind: "visual", language: state.language,
      }));
      register.disabled = Boolean(phase);
      const compile = control("Compile graph", () => perform("Compiling visual recipe…", compileGraph));
      compile.disabled = Boolean(phase);
      actions.append(register, compile);
    }
    if (state.snapshot) actions.append(control("Fork recorded program", () => {
      const program = copy(state.program);
      prepareProgram(program.name + "_fork");
      state.program = {...program, name: program.name + "_fork"};
      state.selected = state.program.operations[0]?.id ?? null;
      resetHistory();
      render();
    }));
  }

  function render() {
    renderTop();
    if (!state.program || !profiles) return;
    renderLanes();
    renderSequence();
    renderInspector();
    renderOutput();
    if (!hiddenPalette.hidden) renderPalette();
    if (state.snapshot) {
      for (const item of workspace.querySelectorAll("input, select, textarea, .visual-mini-actions button:not(.link-button), .visual-definition .link-button, .visual-region-header button")) item.disabled = true;
    }
  }

  function operationChannels(op, channels) {
    const fields = operationProfile(op).fields;
    return channels.filter(ch => {
      const carrier = op.kind === "definition_call" ? op.carriers?.indexOf(ch.carrier) ?? -1 : -1;
      return (carrier >= 0 && op.qudit_lines?.[carrier]?.[ch.kind]) ||
        (op.kind === "include" && Object.values(op.bindings?.channels ?? {}).includes(ch.id)) ||
        fields.some(field => (field.type === "channel" && op[field.name] === ch.id) ||
          (field.type === "channels" && op[field.name]?.includes(ch.id)));
    });
  }

  function openGridScope(key, operation = null) {
    state.selected = operation;
    state.gridScope = key;
    state.placing = null;
    state.browse = "operation";
    state.inspectorOpen = Boolean(operation);
    render();
    if (operation) focusSelected();
    else (lanes.querySelector(".visual-add-operation:not(:disabled)") ?? lanes.querySelector(".visual-crumb"))?.focus();
  }

  function timingContextKey() {
    return JSON.stringify([state.language, state.saved?.path, visualContext?.(state.saved?.path)?.recipe_path]);
  }

  async function resolveTimingClock() {
    const key = timingContextKey();
    const request = {key, pending: true};
    state.timingClock = request;
    const path = visualContext?.(state.saved?.path)?.recipe_path;
    const compiled = state.lastCompileClock?.key === key ? state.lastCompileClock.clock : undefined;
    let clock;
    try {
      if (path) {
        const {recipe} = await rpc("read_recipe", {path});
        const options = recipe.routine?.options ?? {};
        const language = options.language ?? state.language;
        const profile = language === "mlir" ? options.target_profile : options.system_file ?? options.target_json;
        if (options.control_composition) clock = compiled;
        else if (profile) {
          const file = await rpc("read_file", {path: profile});
          clock = JSON.parse(file.text).clock_ghz ?? compiled;
        } else clock = options.clock_ghz ?? compiled ?? (language === "mlir" ? 2 : undefined);
      } else clock = compiled ?? (state.language === "mlir" ? 2 : undefined);
    } catch { clock = compiled; }
    if (state.timingClock !== request || timingContextKey() !== key) return;
    state.timingClock = {key, clock: Number.isFinite(clock) && clock > 0 ? clock : undefined};
    if (state.boardView === "timing") renderLanes();
  }

  function affectedTimingChannels(op, channels) {
    const used = operationChannels(op, channels).map(channel => channel.id);
    for (const region of regions(op)) {
      for (const child of op[region.name] ?? []) used.push(...affectedTimingChannels(child, channels));
    }
    if (op.kind === "move" || op.kind === "include" && !used.length) return channels.map(channel => channel.id);
    return used;
  }

  function updateTiming(context, row, field, next, clock, focus) {
    if (state.snapshot || phase || scopeDetails(context.key).items !== context.items) return;
    if (field === "start" ? next === row.start : next === row.length) return;
    if (field === "duration") {
      row.op.duration_ns = next / clock;
    } else if (row.priorDelay) {
      row.priorDelay.op.duration_ns = (next - row.priorDelay.start) / clock;
    } else {
      const index = context.items.indexOf(row.op);
      if (index < 0) return;
      const wait = initializeOperation(profiles.operations.get("wait"));
      context.items.splice(index, 0, {...wait, channel: row.op.channel, duration_ns: (next - row.start) / clock});
    }
    state.selected = row.op.id;
    dirty();
    Array.from(lanes.querySelectorAll("[data-timing-control]")).find(control =>
      control.dataset.timingControl === focus && control.dataset.operation === row.op.id)?.focus({preventScroll: true});
  }

  function renderTiming(context, channels) {
    const view = node("div", "visual-timing");
    const {clock, pending} = state.timingClock?.key === timingContextKey() ? state.timingClock : {};
    if (!clock) {
      view.append(node("p", "inline-status", pending ? "Reading the target clock…" : "Compile the selected experiment or attach a target profile to use its clock."));
      return view;
    }
    const rows = draftLaneTiming(context.items, channels, clock, operationProfile, op => affectedTimingChannels(op, channels));
    if (!rows.length) {
      view.append(node("p", "inline-status", "Add a pulse with a literal duration to edit its timing here."));
      return view;
    }
    const chart = node("div");
    const controls = node("div", "visual-timing-controls");
    const selected = rows.findIndex(row => row.op.id === state.selected);
    const active = Math.max(0, selected);
    const editable = !state.snapshot && !phase;
    const tip = editable ? "Drag a pulse to move its start. Drag its end to resize. Use the fields for exact values." : "Recorded timing preview";
    view.append(node("p", "quiet visual-timing-hint", `${clock} GHz · ${context.owner ? "Region timing" : "Draft timing"} · ${tip}`), chart, controls);
    const current = rows[active];
    const original = (row, field) => field === "start" ? row.start : row.length;
    const editableField = (row, field) => editable && (field === "start" || row.resizable);
    const commit = (row, field, value, focus) => updateTiming(context, row, field, snappedTiming(row, field, value), clock, focus);
    for (const [field, label] of [["start", "Start (ns)"], ["duration", "Duration (ns)"]]) {
      const input = textField(controls, label, original(current, field) / clock, value => {
        if (!Number.isFinite(value) || value < 0) throw new Error("Enter a nonnegative time in nanoseconds.");
        const snapped = snappedTiming(current, field, Math.round(value * clock));
        input.value = snapped / clock;
        commit(current, field, snapped, `field-${field}`);
      }, {number: true, min: 0});
      input.disabled = !editableField(current, field);
      input.dataset.timingControl = `field-${field}`;
      input.dataset.operation = current.op.id;
      input.addEventListener("keydown", key => {
        if (key.key === "Enter") { key.preventDefault(); input.blur(); }
        if (key.key === "Escape") { input.value = original(current, field) / clock; input.setCustomValidity(""); }
      });
    }
    const events = rows.map(({op, start, length, name}, index) => ({
      index, name, kind: op.kind, lane: op.channel, start: start / clock, duration: length / clock, unit: "ns",
    }));
    const extent = Math.max(...events.map(event => event.start + event.duration)) * 1.25;
    showTimeline(chart, events, active, index => selectOperation(rows[index].op), {extent, decorate: (event, bar, track, total, tier) => {
      const row = rows[event.index];
      bar.dataset.operation = row.op.id;
      if (!editable) return;
      bar.dataset.timingControl = "start";
      const handle = row.resizable ? control("", () => {}, "visual-timing-handle") : null;
      const percent = value => `${100 * value / (clock * total)}%`;
      function preview(start, length) {
        bar.style.setProperty("--event-start", percent(start));
        bar.style.setProperty("--event-span", percent(length));
        if (handle) handle.style.setProperty("--event-start", percent(start + length));
      }
      if (handle) {
        handle.setAttribute("aria-label", `Resize ${row.name} on ${event.lane}`);
        handle.title = "Drag to resize; arrow keys change the duration by one cycle";
        handle.dataset.timingControl = "duration";
        handle.dataset.operation = row.op.id;
        handle.style.setProperty("--event-tier", tier);
        track.append(handle);
        preview(row.start, row.length);
      }
      for (const [control, field] of [[bar, "start"], [handle, "duration"]]) {
        if (!control) continue;
        let gesture;
        control.addEventListener("pointerdown", pointer => {
          if (pointer.button !== 0 || !pointer.isPrimary) return;
          gesture = {id: pointer.pointerId, x: pointer.clientX, width: track.getBoundingClientRect().width, value: original(row, field)};
          control.setPointerCapture(pointer.pointerId);
        });
        control.addEventListener("pointermove", pointer => {
          if (gesture?.id !== pointer.pointerId || !gesture.width) return;
          const delta = pointer.clientX - gesture.x;
          if (!gesture.moved && Math.abs(delta) < 3) return;
          gesture.moved = true;
          gesture.value = snappedTiming(row, field, original(row, field) + Math.round(delta * total * clock / gesture.width));
          preview(field === "start" ? gesture.value : row.start, field === "duration" ? gesture.value : row.length);
        });
        control.addEventListener("pointerup", pointer => {
          if (gesture?.id !== pointer.pointerId) return;
          const {moved, value} = gesture;
          gesture = undefined;
          if (!moved) return;
          control.addEventListener("click", click => click.stopImmediatePropagation(), {capture: true, once: true});
          commit(row, field, value, field);
        });
        const cancel = () => {
          if (!gesture) return;
          gesture = undefined;
          preview(row.start, row.length);
        };
        control.addEventListener("pointercancel", cancel);
        control.addEventListener("lostpointercapture", cancel);
        control.addEventListener("keydown", key => {
          if (key.key !== "ArrowLeft" && key.key !== "ArrowRight" || key.altKey || key.ctrlKey || key.metaKey) return;
          key.preventDefault();
          key.stopPropagation();
          commit(row, field, original(row, field) + (key.key === "ArrowRight" ? 1 : -1) * (key.shiftKey ? 10 : 1), field);
        });
      }
    }});
    return view;
  }

  function channelFields(profile) {
    return profile.fields.filter(field => field.type === "channel" || field.type === "channels");
  }

  function acceptsChannel(field, channel) {
    return (!field.channel_kinds?.length || field.channel_kinds.includes(channel.kind)) && (!field.unnamed || !channel.line);
  }

  function resetDrag() {
    dragged?.element.classList.remove("visual-drag-source");
    dragged = null;
    clearDropMarker();
  }

  function enableDrag(element, source) {
    element.draggable = true;
    element.addEventListener("dragstart", event => {
      if (state.snapshot || phase || !event.dataTransfer) {
        event.preventDefault();
        return;
      }
      resetDrag();
      dragged = {...source, element, scope: state.gridScope, program: state.program};
      event.dataTransfer.effectAllowed = source.operation ? "move" : "copy";
      event.dataTransfer.setData("application/x-pulse-operation", source.profile.label);
      element.classList.add("visual-drag-source");
    });
    element.addEventListener("dragend", resetDrag);
  }

  function dropBinding(source, channel) {
    const fields = channelFields(source.profile);
    const field = fields.length === 1 && fields[0].type === "channel" ? fields[0] : null;
    if (!source.operation) {
      if (!channel) return fields.length ? null : {};
      return field && acceptsChannel(field, channel) ? {channel} : null;
    }
    if (!channel) return source.channels.length ? null : {};
    if (source.channels.includes(channel)) return {};
    if (!field || source.channels.length !== 1 || !acceptsChannel(field, channel)) return null;
    return {channel, field: field.name};
  }

  function watchDrops(strip, grid, context, channels, stepCount, footer) {
    const marker = node("div", "visual-drop-marker");
    marker.setAttribute("aria-hidden", "true");
    grid.append(marker);
    const hint = node("span", "visual-drop-hint");
    hint.setAttribute("role", "status");
    footer.append(hint);
    clearDropMarker = () => {
      marker.hidden = true;
      hint.textContent = "";
      hint.hidden = true;
    };
    clearDropMarker();

    function target(event) {
      if (!dragged || dragged.program !== state.program || dragged.scope !== context.key || state.snapshot || phase) return null;
      const corner = grid.querySelector(".visual-grid-corner").getBoundingClientRect();
      const firstLane = grid.querySelector(".visual-lane-name").getBoundingClientRect();
      const bounds = grid.getBoundingClientRect();
      const x = event.clientX - bounds.left - corner.width;
      const stepWidth = (bounds.width - corner.width) / stepCount;
      if (event.clientX < corner.right || event.clientY < corner.bottom || x < 0 || x >= stepWidth * stepCount) return null;
      const lane = Math.floor((event.clientY - firstLane.top) / firstLane.height);
      if (lane < 0 || lane > channels.length) return null;
      const channel = channels[lane];
      const binding = dropBinding(dragged, channel);
      if (!binding) return null;
      const index = Math.min(context.items.length, Math.floor(x / stepWidth + 0.5));
      return {binding, channel, index, lane};
    }

    strip.addEventListener("dragover", event => {
      const slot = target(event);
      if (!slot) {
        clearDropMarker();
        return;
      }
      event.preventDefault();
      event.dataTransfer.dropEffect = dragged.operation ? "move" : "copy";
      marker.style.gridRow = (slot.lane + 2) + " / span 1";
      marker.style.gridColumn = (Math.min(slot.index, stepCount - 1) + 2) + " / span 1";
      marker.dataset.after = String(slot.index === stepCount);
      marker.hidden = false;
      const where = slot.index === context.items.length ? " at end" : " before step " + (slot.index + 1);
      const label = (dragged.operation ? "Move " : "Place ") + dragged.profile.label + where + " · " + (slot.channel?.id ?? "Control");
      if (hint.textContent !== label) hint.textContent = label;
      hint.hidden = false;
    });
    strip.addEventListener("dragleave", event => {
      if (!strip.contains(event.relatedTarget)) clearDropMarker();
    });
    strip.addEventListener("drop", event => {
      const slot = target(event);
      if (!slot) return;
      event.preventDefault();
      const source = dragged;
      resetDrag();
      if (source.operation) {
        const item = enumerateOperations().find(entry => entry.op === source.operation);
        if (item) moveOperation(item, slot.index, slot.binding.field ? slot.binding : undefined);
      } else {
        insertOperation(source.profile, context.key, slot.index, slot.binding.channel, true);
      }
    });
  }

  function renderGridBreadcrumb(context, operations) {
    const breadcrumb = node("nav", "visual-breadcrumb");
    breadcrumb.setAttribute("aria-label", "Sequence location");
    const parts = [];
    for (let current = context; current.owner; current = scopeDetails(scopeKey(current.owner.parent, current.owner.region), operations)) {
      parts.unshift({
        key: current.key,
        label: operationProfile(current.owner.op).label + " / " + current.region.label,
        exit: current.owner.op.id,
      });
    }
    parts.unshift({key: "root", label: "Sequence"});
    parts.forEach((part, index) => {
      if (index) breadcrumb.append(node("span", "visual-crumb-divider", "›"));
      if (part.key === context.key) {
        const label = node("h3", "", part.label);
        label.setAttribute("aria-current", "location");
        breadcrumb.append(label);
      } else {
        breadcrumb.append(control(part.label, () => openGridScope(part.key, parts[index + 1]?.exit), "visual-crumb"));
      }
    });
    return breadcrumb;
  }

  function renderLanes() {
    resetDrag();
    clearDropMarker = () => {};
    const prior = lanes.querySelector(".visual-channel-strip");
    const operations = enumerateOperations();
    const context = scopeDetails(state.gridScope, operations);
    state.gridScope = context.key;
    const channels = state.program.channels;
    const placing = profiles.operations.get(state.placing);
    const placementField = placing?.fields.find(field => field.type === "channel");
    const accepts = channel => placementField && acceptsChannel(placementField, channel);
    const laneFor = new Map(channels.map((channel, index) => [channel, index + 2]));
    const byStep = context.items.map(op => ({op, channels: operationChannels(op, channels)}));
    const rowCount = channels.length + 1;
    const stepCount = Math.max(context.items.length + Number(Boolean(placing)), 5);
    const toolbar = header("", node("div", "visual-board-actions"));
    toolbar.classList.add("visual-board-header");
    toolbar.firstElementChild.replaceWith(renderGridBreadcrumb(context, operations));
    const boardActions = toolbar.lastElementChild;
    const addChannel = control("Edit channels", () => openInspector("channels"), "button small subtle");
    const toggle = control("Inspector", () => {
      if (!state.inspectorOpen) openInspector(state.browse);
      else {
        state.inspectorOpen = false;
        renderInspector();
      }
    }, "button small subtle visual-inspector-toggle");
    toggle.setAttribute("aria-controls", inspector.id);
    toggle.setAttribute("aria-expanded", String(state.inspectorOpen));
    const add = control("Add operation", () => {
      if (state.boardView === "timing") {
        state.boardView = "steps";
        renderLanes();
      }
      showPalette(context.key);
    }, "button small visual-add-operation");
    add.disabled = Boolean(state.snapshot);
    add.setAttribute("aria-expanded", String(!hiddenPalette.hidden));
    add.setAttribute("aria-controls", hiddenPalette.id);
    boardActions.append(toggle, addChannel, add);

    const quickBar = node("div", "visual-quickbar");
    quickBar.setAttribute("aria-label", "Quick operations");
    const editingTime = !embedded && !state.snapshot && state.boardView === "timing";
    if (!embedded && !state.snapshot) {
      const modes = node("div", "visual-board-modes");
      modes.setAttribute("role", "group");
      modes.setAttribute("aria-label", "Program view");
      for (const [value, name] of [["steps", "Steps"], ["timing", "Timing"]]) {
        const mode = control(name, () => {
          state.boardView = value;
          state.placing = null;
          hiddenPalette.hidden = true;
          if (value === "timing") void resolveTimingClock();
          renderLanes();
          lanes.querySelector(`[data-board-view="${value}"]`)?.focus({preventScroll: true});
        }, "button small subtle");
        mode.dataset.boardView = value;
        mode.setAttribute("aria-pressed", String(state.boardView === value));
        modes.append(mode);
      }
      quickBar.append(modes);
    }
    if (embedded && !state.snapshot && !editingTime) quickBar.append(node("span", "visual-tool-label", "Pulses"));
    if (!state.snapshot && !editingTime) for (const entry of quickOperations) {
      const profile = profiles.operations.get(entry.kind);
      if (!profile) continue;
      const pick = control(entry.label, () => {
        state.placing = state.placing === entry.kind ? null : entry.kind;
        hiddenPalette.hidden = true;
        renderLanes();
        lanes.querySelector('[data-quick="' + entry.kind + '"]')?.focus();
      }, "visual-quick");
      const mark = node("span", "visual-quick-mark", entry.mark);
      mark.setAttribute("aria-hidden", "true");
      pick.prepend(mark);
      pick.title = profile.label + " · drag to the grid or choose a channel and step";
      pick.dataset.quick = entry.kind;
      pick.dataset.family = profile.family ?? "";
      pick.setAttribute("aria-pressed", String(state.placing === entry.kind));
      enableDrag(pick, {profile});
      quickBar.append(pick);
    }
    const hint = node("p", "visual-grid-hint", placing
      ? channels.some(accepts) ? "Choose a lane and step · Esc to cancel" : "Add a compatible channel to place " + placing.label.toLowerCase() + "."
      : "Steps are in program order");
    hint.setAttribute("aria-live", "polite");
    if (embedded) {
      quickBar.append(boardActions);
      toolbar.hidden = context.key === "root";
      hint.hidden = !placing;
    }
    if (editingTime) {
      const clockKey = timingContextKey();
      if (state.timingClock?.key !== clockKey) {
        state.timingClock = {key: clockKey, pending: true};
        queueMicrotask(() => { if (state.boardView === "timing" && timingContextKey() === clockKey) void resolveTimingClock(); });
      }
      lanes.replaceChildren(toolbar, quickBar, hiddenPalette, renderTiming(context, channels));
      return;
    }
    quickBar.append(hint);

    const channelStrip = node("div", "visual-channel-strip");
    channelStrip.dataset.scope = context.key;
    channelStrip.dataset.placing = String(Boolean(placing));
    const grid = node("div", "visual-wire-grid");
    grid.style.setProperty("--visual-steps", stepCount);
    grid.style.setProperty("--visual-rows", rowCount);
    grid.append(node("div", "visual-grid-corner", "Channel"));
    for (let index = 0; index < stepCount; index++) {
      const axis = node("span", "visual-grid-step", String(index + 1).padStart(2, "0"));
      const guide = node("span", "visual-grid-guide");
      guide.setAttribute("aria-hidden", "true");
      axis.style.gridColumn = guide.style.gridColumn = index + 2;
      axis.dataset.filled = String(index < context.items.length);
      grid.append(guide, axis);
    }
    const controlLane = {id: "Control", kind: "control"};
    for (const channel of [...channels, controlLane]) {
      const row = node("div", "visual-lane");
      const number = laneFor.get(channel) ?? rowCount + 1;
      row.style.setProperty("--visual-row", number);
      const isControl = channel === controlLane;
      const label = isControl ? node("span", "visual-lane-name")
        : control("", () => openInspector("channels"), "visual-lane-name");
      label.append(node("span", "visual-lane-id", channel.id));
      label.dataset.family = channel.kind;
      const members = channel.kind === "broadcast_drive" && Array.isArray(channel.carriers)
        ? channel.carriers.map(carrier => "q" + carrier).join(", ") : "";
      const detail = members ? "Broadcast drive · " + members
        : channel.carrier === undefined ? channel.kind : channel.kind + " · q" + channel.carrier;
      label.title = isControl ? "Operations without a channel" : channel.id + " · " + detail;
      if (!isControl) label.append(node("small", "", detail));
      row.append(label, node("div", "visual-lane-wire"));
      byStep.forEach(({op, channels}, index) => {
        if (isControl ? channels.length : !channels.includes(channel)) return;
        const profile = operationProfile(op);
        const tile = control("", () => selectOperation(op, {focus: true}), "visual-lane-tile");
        const tileLabel = op.kind === "calibrated_gate" && op.gate ? op.gate
          : Object.hasOwn(tileLabels, op.kind) ? tileLabels[op.kind] : profile.label;
        tile.append(node("span", "visual-tile-label", tileLabel));
        const summary = operationShort(op, profile);
        tile.dataset.visualOperation = op.id;
        tile.dataset.family = profile.family ?? "";
        tile.style.gridColumn = index + 2;
        tile.setAttribute("aria-pressed", String(op.id === state.selected));
        tile.setAttribute("aria-label", profile.label + " · " + channel.id + " · step " + (index + 1));
        tile.title = [profile.label, summary].filter(Boolean).join(" · ");
        if (!state.snapshot) enableDrag(tile, {profile, operation: op, channels});
        if (regions(op).length) {
          const arrow = node("span", "visual-tile-region", "›");
          arrow.setAttribute("aria-hidden", "true");
          tile.append(arrow);
        }
        row.append(tile);
      });
      if (accepts(channel)) {
        for (let index = 0; index <= byStep.length; index++) {
          const occupied = byStep[index]?.channels.includes(channel);
          const place = control("+", () => insertOperation(placing, context.key, index, channel), "visual-place");
          place.style.gridColumn = index + 2;
          place.dataset.occupied = String(Boolean(occupied));
          place.dataset.family = placing.family ?? "";
          const where = index === byStep.length ? "at end" : "before step " + (index + 1);
          place.title = "Place " + placing.label + " on " + channel.id + " " + where;
          place.setAttribute("aria-label", place.title);
          row.append(place);
        }
      }
      grid.append(row);
    }
    byStep.forEach(({op, channels}, index) => {
      if (channels.length < 2) return;
      const spine = node("span", "visual-wire-spine");
      spine.dataset.family = operationProfile(op).family ?? "";
      spine.style.gridColumn = index + 2;
      spine.style.gridRow = laneFor.get(channels[0]) + " / " + (laneFor.get(channels.at(-1)) + 1);
      spine.setAttribute("aria-hidden", "true");
      grid.append(spine);
    });
    channelStrip.append(grid);
    const footer = node("div", "visual-board-footer");
    const count = context.items.length;
    if (embedded) footer.append(node("span", "quiet", channels.length + (channels.length === 1 ? " channel" : " channels")));
    footer.append(node("span", "quiet", count ? count + (count === 1 ? " operation" : " operations")
      : state.snapshot ? "No operations" : "Choose a quick operation or open the operation palette."));
    if (!state.snapshot) watchDrops(channelStrip, grid, context, channels, stepCount, footer);
    lanes.replaceChildren(toolbar, quickBar, hiddenPalette, channelStrip, footer);
    if (prior?.dataset.scope === context.key) {
      channelStrip.scrollLeft = prior.scrollLeft;
      channelStrip.scrollTop = prior.scrollTop;
    }
  }

  function operationShort(op, profile) {
    if (op.kind === "include") return op.block ? [op.block, ...Object.values(op.bindings?.channels ?? {})].join(" · ") : "Select a saved block";
    if (op.kind === "definition_call") return [op.definition, ...(op.carriers ?? []).map(carrier => "q" + carrier)].join(" · ");
    if (op.kind === "expectation") return [op.metric, op.operator, "q" + op.carrier].join(" · ");
    const channel = profile.fields.find(field => field.type === "channel")?.name;
    const amplitude = op.duration_ns !== undefined ? scalarText(op.duration_ns) + " ns" : null;
    const condition = op.condition ? "on " + fieldText(op.condition) : null;
    const value = op.result || op.gate || condition || amplitude;
    const transition = Array.isArray(op.transition) ? op.transition.join(" → ") : null;
    return [channel && op[channel], transition, value].filter(Boolean).join(" · ");
  }

  function renderOperationList(items) {
    const list = node("ol", "visual-op-list");
    for (const [index, op] of items.entries()) {
      const profile = operationProfile(op);
      const item = node("li", "visual-op-item");
      const row = node("div", "visual-op-line");
      const label = control(profile.label, () => selectOperation(op, {focus: true}), "visual-op-name");
      label.dataset.visualOperation = op.id;
      label.dataset.family = profile.family ?? "";
      label.setAttribute("aria-pressed", String(op.id === state.selected));
      const summary = operationShort(op, profile);
      if (summary) label.append(node("small", "mono", summary));
      row.append(node("span", "visual-outline-index", String(index + 1).padStart(2, "0")), label);
      const groups = regions(op);
      const collapsed = state.collapsed.has(op.id);
      if (groups.length) {
        const collapse = control(collapsed ? "▸" : "▾", () => {
          if (collapsed) state.collapsed.delete(op.id);
          else state.collapsed.add(op.id);
          render();
        }, "button small subtle visual-expander");
        collapse.setAttribute("aria-label", (collapsed ? "Expand " : "Collapse ") + profile.label);
        collapse.setAttribute("aria-expanded", String(!collapsed));
        row.prepend(collapse);
      }
      item.append(row);
      if (!collapsed) {
        for (const group of groups) {
          const body = node("section", "visual-region");
          const groupHead = node("div", "visual-region-header");
          groupHead.append(node("b", "", group.label), control("Add here", () => showPalette(op.id + ":" + group.name), "link-button"));
          const child = op[group.name] ?? [];
          body.append(groupHead, child.length ? renderOperationList(child) : node("p", "quiet visual-region-empty", "No operations"));
          item.append(body);
        }
      }
      list.append(item);
    }
    return list;
  }

  function renderSequence() {
    const outline = node("details", "visual-outline");
    outline.open = state.outlineOpen;
    outline.addEventListener("toggle", () => { state.outlineOpen = outline.open; });
    const sequence = state.program.operations.length ? renderOperationList(state.program.operations) : node("p", "quiet visual-empty", "No operations");
    outline.append(node("summary", "", "Sequence outline"), sequence);
    programBoard.replaceChildren(outline);
  }

  function showPalette(scope) {
    if (state.snapshot) return;
    state.scope = scope;
    state.filter = "";
    state.placing = null;
    hiddenPalette.hidden = false;
    renderLanes();
    renderPalette();
    hiddenPalette.querySelector("input")?.focus();
  }

  function closePalette() {
    hiddenPalette.hidden = true;
    renderLanes();
    lanes.querySelector(".visual-add-operation")?.focus();
  }

  function renderPalette() {
    const close = control("Close", closePalette, "button small subtle");
    const filters = node("div", "visual-palette-filters");
    textField(filters, "Find operations", state.filter, value => { state.filter = value; fill(); }, {event: "input", placeholder: "e.g. gaussian, loop, readout"});
    const scopes = scopeOptions();
    selectionField(filters, "Insert in", scopes, choose(scopes, state.scope, "root"), value => {
      state.scope = value;
      fill();
    });
    const results = node("div", "visual-palette-results");
    results.setAttribute("aria-live", "polite");
    function fill() {
      const groups = new Map();
      for (const profile of catalog.operations) {
        if (!(profile.label + " " + profile.kind + " " + profile.family).toLowerCase().includes(state.filter.trim().toLowerCase())) continue;
        const key = profile.family ?? "Operations";
        if (!groups.has(key)) groups.set(key, []);
        groups.get(key).push(profile);
      }
      const sections = Array.from(groups, ([family, profiles]) => {
        const group = node("section", "visual-operation-group");
        const body = node("div", "visual-palette-grid");
        for (const profile of profiles) {
          const button = control(profile.label, () => insertOperation(profile, state.scope), "button small visual-palette-item");
          button.dataset.family = profile.family ?? "";
          const required = profile.requires_profile;
          const unavailable = required && activeProfile() !== required;
          const wrongScope = profile.root_only && state.scope !== "root";
          button.disabled = Boolean(unavailable || wrongScope);
          button.title = unavailable
            ? "Requires " + (catalog.profiles.find(entry => entry.id === required)?.label ?? required) + ". Set the compiler profile in File."
            : wrongScope ? "Add this operation directly to the main sequence." : profile.description || profile.label;
          const lanes = channelFields(profile);
          if (!button.disabled && (!profile.root_only || state.gridScope === "root") &&
              (lanes.length === 0 || lanes.length === 1 && lanes[0].type === "channel")) {
            button.title += " · Drag to the grid or select to insert.";
            enableDrag(button, {profile});
          }
          if (unavailable) button.append(node("small", "quiet", " · requires .35"));
          body.append(button);
        }
        group.append(node("h4", "quiet", family), body);
        return group;
      });
      results.replaceChildren(...(sections.length ? sections : [node("p", "quiet", "No operations match.")]));
    }
    fill();
    hiddenPalette.replaceChildren(header("Operation palette", close), filters, results);
  }

  function fieldVisible(field, values) {
    return Object.entries(field.show_when ?? {}).every(([key, allowed]) => allowed.includes(values[key]));
  }

  function choicesFor(field) {
    return (field.choices ?? []).map(value => typeof value === "object" ?
      {value: String(value.value ?? value.id), label: nameOf(value) || String(value.value)} : {value: String(value), label: String(value)});
  }

  function rewriteMeasurements(expression, rename) {
    if (!expression || typeof expression !== "object") return;
    if (Object.hasOwn(expression, "measurement")) expression.measurement = rename(expression.measurement);
    if (expression.not) rewriteMeasurements(expression.not, rename);
    for (const group of [expression.all, expression.any]) {
      if (Array.isArray(group)) for (const term of group) rewriteMeasurements(term, rename);
    }
  }

  function renderPredicate(owner, value, change) {
    const choices = referenceOptions({type: "measurement"}, owner);
    const operators = [{value: "measurement", label: "Measurement is set"}, {value: "all", label: "All of"},
      {value: "any", label: "Any of"}, {value: "not", label: "Invert"}];
    const leaf = () => ({measurement: choices.find(item => item.value)?.value ?? ""});
    function renderTerm(expression, update, depth, remove) {
      const term = node("div", "visual-predicate-term");
      const op = Object.keys(expression ?? {})[0] || "measurement";
      const types = depth >= 7 ? operators.slice(0, 1) : operators;
      selectionField(term, depth ? "Term" : "Condition", types, op, selected => {
        if (selected === "measurement") update(leaf());
        else if (selected === "not") update({not: expression || leaf()});
        else update({[selected]: [expression || leaf()]});
      });
      if (op === "measurement") {
        selectionField(term, "Measurement", choices, expression?.measurement ?? "", label => update({measurement: label}));
      } else if (op === "not") {
        term.append(renderTerm(expression.not, item => update({not: item}), depth + 1));
      } else if (op === "all" || op === "any") {
        const items = Array.isArray(expression[op]) ? expression[op] : [];
        items.forEach((sub, index) => term.append(renderTerm(sub, item => update({[op]: items.map((old, i) => i === index ? item : old)}), depth + 1,
          items.length > 1 ? () => update({[op]: items.filter((_, i) => i !== index)}) : null)));
        if (items.length < 16) term.append(control("Add term", () => update({[op]: [...items, leaf()]}), "link-button"));
      }
      if (remove) term.append(control("Remove term", remove, "link-button"));
      return term;
    }
    return renderTerm(value || leaf(), change, 0);
  }

  function renderWireArguments(owner, value, change) {
    const group = node("fieldset", "visual-field visual-structured");
    group.append(node("legend", "", "Wire arguments"));
    const argumentsList = Array.isArray(value) ? value : [];
    const modes = [{value: "bits", label: "Measurement bits"}, {value: "float", label: "Float"}, {value: "integer", label: "Integer"}];
    const measurements = referenceOptions({type: "measurement", exclude_decisions: true}, owner);
    const firstMeasurement = measurements.find(item => item.value)?.value ?? "";
    const newArgument = type => type === "bits" ? {type, measurements: [firstMeasurement]} : {type, value: 0};
    if (!argumentsList.length) group.append(node("span", "quiet", "No arguments"));
    argumentsList.forEach((argument, index) => {
      const row = node("div", "visual-wire-argument");
      const update = replacement => change(argumentsList.map((old, i) => i === index ? replacement : old));
      selectionField(row, "Argument " + (index + 1), modes, argument.type, value => update(newArgument(value)));
      if (argument.type === "bits") {
        const bits = Array.isArray(argument.measurements) ? argument.measurements : [];
        bits.forEach((name, position) => {
          const bit = node("div", "visual-wire-bit");
          selectionField(bit, "Bit " + (position + 1), measurements, name, value =>
            update({...argument, measurements: bits.map((old, i) => i === position ? value : old)}));
          if (bits.length > 1) bit.append(control("Remove bit", () => update({...argument, measurements: bits.filter((_, i) => i !== position)}), "link-button"));
          row.append(bit);
        });
        if (bits.length < 128) row.append(control("Add bit", () => update({...argument, measurements: [...bits, firstMeasurement]}), "link-button"));
      } else {
        renderScalar(row, "Number or parameter", argument.value, {integer: argument.type === "integer"}, value => update({...argument, value}));
      }
      row.append(control("Remove argument", () => change(argumentsList.filter((_, i) => i !== index)), "link-button"));
      group.append(row);
    });
    if (argumentsList.length < 32) group.append(control("Add argument", () => change([...argumentsList, newArgument("bits")]), "link-button"));
    return group;
  }

  function renderDiscriminatorLevels(field, value, change) {
    const fieldset = node("fieldset", "visual-field visual-structured");
    fieldset.append(node("legend", "", field.label));
    const rows = Array.isArray(value) ? value : [];
    rows.forEach((coefficients, index) => {
      const label = "Level " + index;
      const row = node("div", "visual-structured-row");
      row.setAttribute("role", "group");
      row.setAttribute("aria-label", label);
      const heading = node("div", "visual-coefficient-heading");
      heading.append(node("strong", "", label));
      if (rows.length > field.min_rows) {
        const remove = control("Remove", () => change(rows.filter((_, i) => i !== index)), "link-button");
        remove.setAttribute("aria-label", "Remove level " + index);
        heading.append(remove);
      }
      row.append(heading);
      ["I", "Q", "Bias"].forEach((name, column) => {
        renderScalar(row, name, coefficients[column], {compact: true}, replacement => {
          const revised = coefficients.map((coefficient, i) => i === column ? replacement : coefficient);
          change(rows.map((old, i) => i === index ? revised : old));
        });
      });
      fieldset.append(row);
    });
    const add = control("Add level", () => change([...rows, [0, 0, 0]]), "link-button");
    add.disabled = rows.length >= field.max_rows;
    fieldset.append(add);
    return fieldset;
  }

  function renderMoveRows(field, value, change) {
    const fieldset = node("fieldset", "visual-field visual-structured");
    fieldset.append(node("legend", "", field.label));
    const rows = Array.isArray(value) ? value : [];
    rows.forEach((raw, index) => {
      const row = node("div", "visual-structured-row");
      [["carrier", "Qudit"], ["from", "From site"], ["to", "To site"]].forEach(([key, name]) => {
        textField(row, name + " " + (index + 1), raw[key], replacement => {
          change(rows.map((old, i) => i === index ? {...raw, [key]: replacement} : old));
        }, {number: true, integer: true, min: 0});
      });
      row.append(control("Remove row", () => change(rows.filter((_, i) => i !== index)), "link-button"));
      fieldset.append(row);
    });
    fieldset.append(control("Add row", () => change([...rows, {carrier: 0, from: 0, to: 1}]), "link-button"));
    return fieldset;
  }

  function renderScalar(parent, label, current, spec, change) {
    const unit = spec.unit || "";
    const integer = spec.integer || unit === "cycles";
    const parameters = state.program.parameters;
    const fitParameters = (unit, whole) => parameters.filter(parameter => (parameter.unit || "") === unit && (!whole || parameter.type === "integer"));
    const input = node("div", "visual-scalar-field");
    parent.append(input);

    function simple(target, name, value, expectedUnit, limits, commit) {
      const choices = fitParameters(expectedUnit, integer);
      const entered = textField(target, name, value, raw => {
        const trimmed = raw.trim();
        if (!trimmed && limits.optional) { commit(null); return; }
        const numeric = Number(trimmed);
        if (trimmed && Number.isFinite(numeric)) {
          if (integer && !Number.isSafeInteger(numeric)) throw new Error(name + " must be a whole number.");
          if (limits.min !== undefined && (limits.exclusive_min ? numeric <= limits.min : numeric < limits.min)) {
            throw new Error(name + " must be " + (limits.exclusive_min ? "greater than " : "at least ") + limits.min + ".");
          }
          if (limits.max !== undefined && numeric > limits.max) throw new Error(name + " must be at most " + limits.max + ".");
          commit(numeric);
        } else {
          if (!choices.some(parameter => parameter.name === trimmed)) throw new Error("Choose a compatible declared parameter or enter a finite number.");
          commit(trimmed);
        }
      });
      if (choices.length) {
        const suggestions = node("datalist");
        suggestions.id = id("scalar_params");
        for (const parameter of choices) suggestions.append(new Option(parameter.name, parameter.name));
        entered.parentElement.append(suggestions);
        entered.setAttribute("list", suggestions.id);
      }
    }

    function builder(value, expectedUnit, caption, depth, update) {
      const term = node("fieldset", "visual-expression-term");
      term.append(node("legend", "", caption + (expectedUnit ? " · " + expectedUnit : "")));
      const raw = isExpression(value) ? value.op : "value";
      const binary = op => !["value", "neg"].includes(op);
      const operatorChoices = [{value: "value", label: "Number or parameter"}, ...Array.from(arithmetic, ([key, info]) => ({value: key, label: info.label}))]
        .filter(item => !integer || item.value !== "/");
      selectionField(term, "Expression operator for " + caption, depth >= 8 ? operatorChoices.slice(0, 1) : operatorChoices, raw, operator => {
        const left = raw === "value" ? value : raw === "neg" ? value.value : value.left;
        if (operator === "value") {
          const leaf = firstOperand(left);
          update(leaf ?? 0);
        } else if (operator === "neg") {
          update({op: "neg", value: raw === "value" ? left : value});
        } else {
          const right = binary(raw) ? value.right : operator === "*" || operator === "/" ? 1 : 0;
          update({op: operator, left: left ?? 0, right});
        }
      });
      if (raw === "value") simple(term, caption + " value", value, expectedUnit, {}, update);
      else if (raw === "neg" && depth < 8) term.append(builder(value.value, expectedUnit, "Operand", depth + 1, replacement => update({op: "neg", value: replacement})));
      else if (depth < 8) {
        const unitsRight = new Set(expressionUnits(value.right, parameters));
        const rightIsDimensional = raw === "*" && expectedUnit && unitsRight.size === 1 && unitsRight.has(expectedUnit);
        const unitLeft = rightIsDimensional ? "" : expectedUnit;
        const unitRight = raw === "/" || raw === "*" && !rightIsDimensional ? "" : expectedUnit;
        const children = node("div", "visual-expression-operands");
        children.append(builder(value.left, unitLeft, "Left operand", depth + 1, replacement => update({...value, left: replacement})),
          builder(value.right, unitRight, "Right operand", depth + 1, replacement => update({...value, right: replacement})));
        term.append(children);
        if (raw === "*" || raw === "+") term.append(control("Swap operands", () => update({op: raw, left: value.right, right: value.left}), "link-button"));
      }
      return term;
    }

    if (!isExpression(current)) {
      simple(input, label, current, unit, spec, change);
      const start = current === "" || current === null || current === undefined ? spec.default ?? 0 : current;
      const configure = control(spec.compact ? "ƒx" : "Build expression", () => change({op: "+", left: start, right: 0}), "link-button visual-expression-toggle");
      configure.setAttribute("aria-label", "Build expression for " + label);
      input.append(configure);
      return;
    }
    const expression = node("section", "visual-expression");
    expression.setAttribute("aria-label", "Expression for " + label);
    expression.append(node("b", "visual-port-heading", label), node("output", "visual-equation mono", scalarText(current)));
    const result = evaluateScalar(current, parameters);
    if (Number.isFinite(result)) expression.append(node("small", "quiet", "Default value · " + Number(result.toPrecision(8)) + (unit ? " " + unit : "")));
    else if (result !== undefined) expression.append(node("small", "error-text", "The expression has no finite value at these defaults."));
    expression.append(builder(current, unit, "Result", 0, change));
    input.append(expression);
  }

  function renderSampleSequence(parent, owner, current, change) {
    const container = node("section", "visual-sample-editor");
    const existing = Array.isArray(current) ? current : [];
    const maximum = Number(owner.sample_rate_ghz) > 0 ? 250 : 252;
    const field = node("label", "visual-field", "Samples (CSV or whitespace)");
    const editor = node("textarea");
    editor.rows = 3;
    editor.spellcheck = false;
    editor.placeholder = "0, 0.06, 0.06, 0";
    editor.value = existing.join(", ");
    field.append(editor);
    const meter = node("small", "quiet visual-sample-meter");
    meter.setAttribute("role", "status");
    const thumbnail = node("div", "visual-sample-trace");
    const actions = node("div", "visual-mini-actions");
    const uploader = node("input");
    uploader.type = "file";
    uploader.accept = ".csv,.txt,.dat,text/plain,text/csv";
    uploader.hidden = true;
    uploader.setAttribute("aria-label", "Waveform sample CSV file");
    let parsed = null;
    const apply = control("Apply samples", () => { if (parsed) change(parsed); });
    const importFile = control("Import CSV", () => uploader.click());
    actions.append(importFile, apply);
    container.append(field, meter, thumbnail, actions, uploader);
    parent.append(container);

    function parse() {
      const lines = editor.value.trim().split(/\r?\n/);
      if (/^(?:samples?|amplitude|value)$/i.test(lines[0]?.trim())) lines.shift();
      const values = lines.join("\n").trim().split(/[\s;,]+/).filter(Boolean);
      if (!values.length) throw new Error("Enter at least one sample.");
      if (values.length > maximum) throw new Error("This waveform supports at most " + maximum + " samples at the selected sample rate.");
      return values.map((raw, index) => {
        const number = Number(raw);
        if (!/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/.test(raw) || !Number.isFinite(number)) {
          throw new Error("Sample " + (index + 1) + " is not a finite decimal number.");
        }
        return number;
      });
    }

    function renderPreview() {
      disconnectSamplePreview?.();
      disconnectSamplePreview = null;
      try {
        parsed = parse();
        meter.textContent = parsed.length + (parsed.length === 1 ? " sample" : " samples") + " · maximum " + maximum;
        meter.classList.remove("error-text");
        apply.disabled = JSON.stringify(existing) === JSON.stringify(parsed);
        const preview = envelopePreview({...owner, samples: parsed});
        if (preview) {
          thumbnail.replaceChildren(preview.figure);
          disconnectSamplePreview = preview.connect();
        }
      } catch (error) {
        parsed = null;
        meter.textContent = message(error);
        meter.classList.add("error-text");
        apply.disabled = true;
        thumbnail.replaceChildren();
      }
    }

    editor.addEventListener("input", renderPreview);
    editor.addEventListener("keydown", event => {
      if ((event.ctrlKey || event.metaKey) && event.key === "Enter") { event.preventDefault(); apply.click(); }
    });
    uploader.addEventListener("change", async () => {
      const file = uploader.files?.[0];
      if (!file) return;
      try {
        if (file.size > 32768) throw new Error("Choose a CSV file under 32 KB for this waveform.");
        const text = await file.text();
        if (!container.isConnected) return;
        editor.value = text.replace(/^\uFEFF/, "");
        renderPreview();
        editor.focus();
      } catch (error) {
        meter.textContent = message(error);
        meter.classList.add("error-text");
      } finally {
        uploader.value = "";
      }
    });
    renderPreview();
  }

  function renderTransition(parent, field, owner, current, change) {
    const channel = state.program.channels.find(item => item.id === owner.channel);
    const permitted = channel?.kind === "drive" && !channel.line;
    const levels = Array.isArray(current) ? current : null;
    if (!permitted && !levels) return;
    if (field.optional) {
      selectionField(parent, field.label, [
        {value: "", label: "Channel default"},
        {value: "transition", label: "Specify transition levels"},
      ], levels ? "transition" : "", mode => change(mode ? [0, 1] : null));
    }
    if (!levels) return;
    if (!permitted) {
      parent.append(node("p", "quiet", field.optional
        ? "Choose the channel default or select an unnamed drive channel."
        : "Select an unnamed drive channel to set the transition."));
      return;
    }
    const pair = node("div", "visual-transition-levels");
    const update = (index, value) => {
      if (value === null) throw new Error("Enter a transition level.");
      const next = [...levels];
      next[index] = value;
      change(next);
    };
    textField(pair, "Lower level", levels[0], value => update(0, value),
      {number: true, integer: true, min: 0, max: levels[1] - 1}).setAttribute("aria-label", "Lower level");
    textField(pair, "Upper level", levels[1], value => update(1, value),
      {number: true, integer: true, min: levels[0] + 1, max: 127}).setAttribute("aria-label", "Upper level");
    if (field.optional) parent.append(pair);
    else {
      const group = node("fieldset", "visual-field visual-channel-choice");
      group.append(node("legend", "", field.label), pair);
      parent.append(group);
    }
  }

  function renderField(parent, field, owner, change) {
    if (!fieldVisible(field, owner)) return;
    const current = Object.hasOwn(owner, field.name) ? owner[field.name] : field.default ?? "";
    const name = field.label + (field.unit ? " (" + field.unit + ")" : "");
    const read = value => change(value === "" && field.optional ? null : value);
    if (field.type === "choice") {
      selectionField(parent, name, choicesFor(field), current, read);
    } else if (field.type === "transition") {
      renderTransition(parent, field, owner, current, change);
    } else if (field.type === "channels") {
      const group = node("fieldset", "visual-field visual-channel-choice");
      group.append(node("legend", "", name));
      for (const item of channelOptions(field).filter(choice => choice.value)) {
        const line = node("label", "visual-checkbox");
        const box = node("input");
        box.type = "checkbox";
        box.checked = (current ?? []).includes(item.value);
        box.addEventListener("change", () => {
          const next = new Set(current);
          if (box.checked) next.add(item.value);
          else next.delete(item.value);
          change([...next]);
        });
        line.append(box, node("span", "", item.label));
        group.append(line);
      }
      parent.append(group);
    } else if (field.type === "boolean") {
      const label = node("label", "visual-field visual-checkbox");
      const box = node("input");
      box.type = "checkbox";
      box.checked = Boolean(current);
      box.addEventListener("change", () => change(box.checked));
      label.append(box, node("span", "", name));
      parent.append(label);
    } else if (field.type === "json") {
      if (field.editor === "coefficient_rows") { parent.append(renderDiscriminatorLevels(field, current, change)); return; }
      if (field.name === "expression") { parent.append(renderPredicate(owner, current, change)); return; }
      if (field.name === "arguments" && owner.kind === "classical_submit") { parent.append(renderWireArguments(owner, current, change)); return; }
      if (field.name === "samples" && owner.kind === "waveform") { renderSampleSequence(parent, owner, current, change); return; }
      if (field.name === "moves") { parent.append(renderMoveRows(field, current, change)); return; }
      textField(parent, name, current === "" ? "" : JSON.stringify(current), value => {
        try { change(value.trim() ? JSON.parse(value) : null); }
        catch (error) { throw new Error("Enter valid JSON. " + message(error)); }
      }, {multiline: true, rows: 2});
    } else if (field.type === "scalar") {
      renderScalar(parent, name, current, field, change);
    } else if (isReferenceField(field) && !field.output) {
      const options = referenceOptions(field, owner);
      if (field.type === "channel" || options.length > 1) {
        selectionField(parent, name, options, current === null ? "" : String(current), read);
      } else {
        textField(parent, name, current, read, {placeholder: "Defined earlier in the sequence"});
      }
    } else {
      textField(parent, name, current, read, {number: field.type === "integer" || field.type === "number",
        integer: field.type === "integer", min: field.min, max: field.max, multiline: field.type === "code"});
    }
  }

  function idChange(value, collection, current, type) {
    const name = value.trim();
    if (!/^[A-Za-z][A-Za-z0-9_]*$/.test(name)) throw new Error(type + " names start with a letter and use letters, digits, and underscores.");
    if (collection.some(item => item !== current && (item.id ?? item.name) === name)) throw new Error(type + " name already exists.");
    return name;
  }

  function rewriteReferences(previous, next, types) {
    let count = 0;
    const renameScalar = value => mapScalarNames(value, name => {
      if (name !== previous) return name;
      count++;
      return next ?? name;
    });
    for (const {op} of enumerateOperations()) {
      for (const field of operationProfile(op).fields) {
        if (field.output || !types.includes(field.type)) continue;
        const value = op[field.name];
        if (field.type === "scalar" && isExpression(value)) {
          const replacement = renameScalar(value);
          if (next !== null) op[field.name] = replacement;
        } else if (value === previous) {
          count++;
          if (next !== null) op[field.name] = next;
        } else if (Array.isArray(value) && value.includes(previous)) {
          count++;
          if (next !== null) op[field.name] = value.map(item => item === previous ? next : item);
        }
      }
      if (types.includes("measurement") && op.expression) rewriteMeasurements(op.expression, value => {
        if (value !== previous) return value;
        count++;
        return next ?? value;
      });
      if (Array.isArray(op.arguments)) for (const argument of op.arguments) {
        if (types.includes("measurement") && Array.isArray(argument.measurements)) {
          argument.measurements = argument.measurements.map(value => {
            if (value !== previous) return value;
            count++;
            return next ?? value;
          });
        }
        if (types.includes("scalar") && Object.hasOwn(argument, "value")) {
          const replacement = renameScalar(argument.value);
          if (next !== null) argument.value = replacement;
        }
      }
      if (op.kind === "include") for (const group of ["channels", "parameters"]) {
        if (group === "channels" && !types.includes("channel") || group === "parameters" && !types.includes("scalar")) continue;
        for (const [port, value] of Object.entries(op.bindings?.[group] ?? {})) {
          if (group === "parameters") {
            const replacement = renameScalar(value);
            if (next !== null) op.bindings[group][port] = replacement;
          } else if (value === previous) {
            count++;
            if (next !== null) op.bindings[group][port] = next;
          }
        }
      }
      if (types.includes("scalar") && Array.isArray(op.levels)) {
        const replacement = op.levels.map(row => Array.isArray(row) ? row.map(renameScalar) : row);
        if (next !== null) op.levels = replacement;
      }
    }
    if (types.some(type => ["measurement", "decision", "waveform", "probe"].includes(type))) {
      for (const port of Object.values(state.program.exports ?? {})) {
        if (port.value !== previous) continue;
        count++;
        if (next !== null) port.value = next;
      }
    }
    return count;
  }

  function nextObservationMetric(name) {
    const used = new Set(enumerateOperations().filter(({op}) => op.kind === "expectation").map(({op}) => op.metric));
    let metric = name;
    for (let index = 2; used.has(metric); index++) metric = name.slice(0, 74) + "_" + index;
    return metric;
  }

  function editOperation(field, op, value) {
    if (op.kind === "expectation" && field.name === "metric") {
      value = idChange(value, [], null, "Metric");
      if (value.length > 80) throw new Error("Use a metric name of at most 80 characters.");
      if (value === "population" || value === "simulated_duration_ns" ||
          enumerateOperations().some(({op: item}) => item !== op && item.kind === "expectation" && item.metric === value)) {
        throw new Error("That metric name is already used.");
      }
    }
    if (field.output && field.type === "identifier") {
      if (typeof value === "string") {
        value = idChange(value, [], null, "Result");
        const duplicate = enumerateOperations().some(({op: item}) => item !== op && producedResults(item).some(result => result.name === value));
        if (duplicate || op.kind === "classical_wait" && [op.result, op.in_time_result].includes(value) && op[field.name] !== value) {
          throw new Error("Another output already uses that result name.");
        }
      }
      const previous = op[field.name];
      const type = producedResults(op).find(result => result.name === previous)?.type ?? field.produces ?? field.result_type ?? operationProfile(op).produces;
      if (type && previous) {
        const references = rewriteReferences(previous, value, type === "decision" ? ["decision", "measurement"] : [type]);
        if (references && !value) throw new Error("Change the operations that still use " + previous + " before deleting this result.");
      }
    }
    if (field.type === "transition" && value === null) delete op[field.name];
    else op[field.name] = value;
    dirty();
  }

  function envelopePreview(op) {
    const type = op.kind === "waveform" ? op.shape : op.kind;
    if (!["gaussian", "square", "samples"].includes(type)) return null;
    const number = raw => evaluateScalar(raw, state.program.parameters);
    const defaults = Object.fromEntries(operationProfile(op).fields.map(field => [field.name, field.default]));
    const values = {...defaults, ...op};
    const duration = number(values.duration_ns);
    const amplitude = number(values.amplitude);
    const sigma = number(values.sigma_ns);
    let trace;
    let tEnd;
    let scale;
    if (type === "samples") {
      if (!Array.isArray(values.samples) || !values.samples.every(Number.isFinite) || !values.samples.length) return null;
      const input = values.samples;
      trace = input.length <= 2048 ? input : Array.from({length: 2048}, (_, index) => input[Math.round(index * (input.length - 1) / 2047)]);
      tEnd = Number(values.sample_rate_ghz) > 0 ? (input.length - 1) / values.sample_rate_ghz : input.length - 1;
      scale = Number(values.sample_rate_ghz) > 0 ? "ns" : "samples";
    } else {
      if (!(duration > 0) || !Number.isFinite(amplitude) || type === "gaussian" && !(sigma > 0)) return null;
      tEnd = duration;
      scale = "ns";
      trace = Array.from({length: 96}, (_, i) => {
        const distance = i * duration / 95 - duration / 2;
        return type === "square" ? amplitude : amplitude * Math.exp(-0.5 * (distance / sigma) ** 2);
      });
    }
    const figure = node("figure", "visual-envelope");
    const summary = type === "samples" ? "Input envelope samples" : "Envelope sketch at parameter defaults";
    figure.append(node("figcaption", "quiet", summary));
    const canvas = node("canvas");
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", summary + ", " + type + ", " + fieldText(tEnd) + " " + scale + ".");
    figure.append(canvas);
    return {figure, connect() {
      function draw() {
        if (!canvas.clientWidth || !canvas.clientHeight) return;
        const ratio = Math.min(window.devicePixelRatio || 1, 2);
        const width = canvas.clientWidth;
        const height = canvas.clientHeight;
        canvas.width = Math.ceil(width * ratio);
        canvas.height = Math.ceil(height * ratio);
        const ctx = canvas.getContext("2d");
        if (!ctx) return;
        ctx.scale(ratio, ratio);
        const style = getComputedStyle(canvas);
        const extent = Math.max(1e-6, ...trace.map(Math.abs));
        const baseline = (height - 20) / 2;
        const x = index => 5 + (width - 10) * index / Math.max(trace.length - 1, 1);
        const y = value => baseline - (baseline - 5) * value / extent;
        ctx.strokeStyle = style.getPropertyValue("--border-active").trim();
        ctx.beginPath(); ctx.moveTo(5, baseline); ctx.lineTo(width - 5, baseline); ctx.stroke();
        ctx.strokeStyle = style.getPropertyValue("--blue").trim();
        ctx.lineWidth = 1.75;
        ctx.beginPath();
        trace.forEach((value, index) => index ? ctx.lineTo(x(index), y(value)) : ctx.moveTo(x(index), y(value)));
        ctx.stroke();
        if (trace.length === 1) {
          ctx.fillStyle = ctx.strokeStyle;
          ctx.fillRect(x(0) - 1, y(trace[0]) - 1, 3, 3);
        }
        ctx.font = '10px monospace';
        ctx.fillStyle = style.getPropertyValue("--dim").trim();
        ctx.fillText("0", 5, height - 4);
        const label = Number(tEnd.toFixed(3)) + " " + scale;
        ctx.textAlign = "right";
        ctx.fillText(label, width - 5, height - 4);
      }
      const observer = new ResizeObserver(draw);
      observer.observe(canvas);
      draw();
      return () => observer.disconnect();
    }};
  }

  function renderOperationInspector(target) {
    const item = selectedOperation();
    if (!item) {
      target.append(node("p", "quiet visual-empty", "Select a block on the channel grid to edit its properties."));
      return;
    }
    const {op} = item;
    const profile = operationProfile(op);
    const heading = node("h4", "visual-operation-title", profile.label);
    heading.dataset.family = profile.family ?? "";
    const summary = operationShort(op, profile);
    if (summary) heading.append(node("small", "quiet mono", summary));
    if (profile.description) heading.title = profile.description;
    const fields = node("div", "visual-fields");
    if (op.kind === "include") renderBlockBindings(fields, op);
    else if (op.kind === "definition_call") renderDefinitionBindings(fields, op);
    else for (const field of profile.fields ?? []) renderField(fields, field, op, value => editOperation(field, op, value));
    if (!fields.children.length) fields.append(node("p", "quiet", "No parameters for this operation."));
    const view = op.kind === "waveform" && op.shape === "samples" ? null : envelopePreview(op);
    const toolbar = node("div", "visual-mini-actions");
    const up = control("Move up", () => move(item, -1));
    const down = control("Move down", () => move(item, 1));
    up.title = "Move earlier · Alt+←";
    down.title = "Move later · Alt+→";
    up.disabled = item.index === 0;
    down.disabled = item.index === item.items.length - 1;
    toolbar.append(up, down, control("Duplicate", () => duplicate(item)), control("Delete", () => removeOperation(item), "button small subtle"));
    if (state.preview?.source_map?.[op.id]) toolbar.append(control("Show source", () => focusSource(op.id), "link-button"));
    target.append(heading);
    if (profile.note) target.append(node("p", "quiet", profile.note));
    const groups = regions(op);
    if (groups.length) {
      const sections = node("nav", "visual-region-links");
      sections.setAttribute("aria-label", "Nested regions");
      for (const region of groups) {
        const items = op[region.name] ?? [];
        const enter = control(region.label + " →", () => openGridScope(scopeKey(op, region.name), items[0]?.id), "button small");
        enter.title = region.label + " · " + items.length + (items.length === 1 ? " operation" : " operations");
        sections.append(enter);
      }
      target.append(sections);
    }
    target.append(fields, ...[view?.figure, toolbar].filter(Boolean));
    return view;
  }

  function renderDefinitionBindings(target, op) {
    const schema = operationProfile(op);
    renderField(target, schema.fields.find(field => field.name === "definition"), op, value => editOperation(schema.fields[0], op, value));
    const carriers = op.carriers ?? [];
    const lines = op.qudit_lines ?? [];
    const placement = node("fieldset", "visual-field visual-structured");
    placement.append(node("legend", "", "Definition placements in argument order"));
    carriers.forEach((carrier, index) => {
      const row = node("div", "visual-wire-argument");
      textField(row, "Qudit " + (index + 1), carrier, value => {
        if (!Number.isInteger(value) || carriers.some((other, i) => i !== index && other === value)) throw new Error("Use a distinct qudit index.");
        op.carriers[index] = value;
        dirty();
      }, {number: true, integer: true, min: 0});
      for (const kind of ["drive", "readout"]) {
        renderField(row, {name: kind, label: "Uses " + kind, type: "boolean"}, lines[index] ?? {}, value => {
          op.qudit_lines[index] = {...lines[index], [kind]: value};
          dirty();
        });
      }
      if (carriers.length > 1) row.append(control("Remove qudit", () => {
        carriers.splice(index, 1);
        lines.splice(index, 1);
        op.coupling_lines = (op.coupling_lines ?? []).filter(pair => !pair.includes(index)).map(pair => pair.map(value => value > index ? value - 1 : value));
        dirty();
      }, "link-button"));
      placement.append(row);
    });
    placement.append(control("Add qudit", () => {
      let carrier = 0;
      while (carriers.includes(carrier)) carrier++;
      carriers.push(carrier);
      lines.push({drive: true, readout: false});
      dirty();
    }, "link-button"));
    target.append(placement);

    const coupling = node("fieldset", "visual-field visual-structured");
    coupling.append(node("legend", "", "Coupling line placements"));
    const pairs = op.coupling_lines ?? [];
    pairs.forEach((pair, index) => {
      const row = node("div", "visual-wire-argument");
      carriers.forEach((carrier, position) => renderField(row, {name: "carrier", label: "Include qudit " + carrier, type: "boolean"},
        {carrier: pair.includes(position)}, flag => {
          if (!flag && pair.length === 1) throw new Error("A coupling line needs at least one qudit.");
          op.coupling_lines[index] = flag ? [...pair, position].sort((a, b) => a - b) : pair.filter(value => value !== position);
          dirty();
        }));
      row.append(control("Remove coupling", () => { pairs.splice(index, 1); dirty(); }, "link-button"));
      coupling.append(row);
    });
    coupling.append(control("Add coupling", () => { pairs.push(carriers.map((_, index) => index).slice(0, 2)); op.coupling_lines = pairs; dirty(); }, "link-button"));
    target.append(coupling);

    const argumentsGroup = node("fieldset", "visual-field visual-structured");
    argumentsGroup.append(node("legend", "", "Typed named arguments"));
    const values = op.arguments ?? [];
    values.forEach((argument, index) => {
      const row = node("div", "visual-wire-argument");
      textField(row, "Argument name", argument.name, value => {
        argument.name = idChange(value, values, argument, "Argument"); dirty();
      });
      selectionField(row, "Argument type", [{value: "float", label: "Float"}, {value: "integer", label: "Integer"}], argument.type, value => {
        argument.type = value;
        if (value === "integer" && typeof argument.value === "number") argument.value = Math.trunc(argument.value);
        dirty();
      });
      textField(row, "Unit", argument.unit, value => { argument.unit = value.trim(); dirty(); });
      renderScalar(row, "Value or parameter", argument.value, {unit: argument.unit, integer: argument.type === "integer"}, value => {
        argument.value = value;
        dirty();
      });
      row.append(control("Remove argument", () => { values.splice(index, 1); dirty(); }, "link-button"));
      argumentsGroup.append(row);
    });
    argumentsGroup.append(control("Add argument", () => {
      let name = "argument";
      for (let index = 2; values.some(argument => argument.name === name); index++) name = "argument_" + index;
      values.push({name, type: "float", value: 0}); op.arguments = values; dirty();
    }, "link-button"));
    target.append(argumentsGroup);

    const results = node("fieldset", "visual-field visual-structured");
    results.append(node("legend", "", "Definition readouts"));
    const names = op.results ?? [];
    textField(results, "Readout count", op.readouts, value => {
      if (value === null || value < names.length) throw new Error("Remove result names before reducing the readout count.");
      op.readouts = value;
      dirty();
    }, {number: true, integer: true, min: 0, max: 128});
    names.forEach((name, index) => textField(results, "Measurement " + (index + 1), name, raw => {
      const value = idChange(raw, [], null, "Output");
      if (value === name) return;
      if (enumerateOperations().some(({op: item}) => producedResults(item).some(result => result.name === value))) throw new Error("That result name already exists in this program.");
      rewriteReferences(name, value, ["measurement"]);
      names[index] = value;
      dirty();
    }));
    if (names.length < op.readouts) results.append(control("Name next output", () => {
      const taken = new Set(enumerateOperations().flatMap(({op}) => producedResults(op).map(result => result.name)));
      let name = "target_result";
      for (let index = 2; taken.has(name); index++) name = "target_result_" + index;
      names.push(name);
      op.results = names;
      dirty();
    }, "link-button"));
    if (names.length) results.append(control("Remove last output", () => {
      if (rewriteReferences(names.at(-1), null, ["measurement"])) { report("Change operations that still use the output before removing it.", true); return; }
      names.pop(); dirty();
    }, "link-button"));
    target.append(results);
  }

  function renderBlockBindings(target, op) {
    selectionField(target, "Pinned block", referenceOptions({type: "block"}, op), op.block, value => {
      configureBlock(op, value);
      dirty();
    });
    const block = blockProgram(op.block);
    if (!block) {
      target.append(node("p", "quiet", "Attach a saved visual program from the library."));
      return;
    }
    const description = node("p", "quiet", block.label || block.name);
    target.append(description);
    const binding = (group, port, value) => {
      op.bindings ??= {channels: {}, parameters: {}};
      op.bindings[group] ??= {};
      if (value === null || value === "") delete op.bindings[group][port];
      else op.bindings[group][port] = value;
      dirty();
    };
    if (block.channels?.length) target.append(node("b", "visual-port-heading", "Channel ports"));
    for (const port of block.channels ?? []) {
      selectionField(target, port.id + " · " + (profiles.channels.get(port.kind)?.label || port.kind), channelOptions({channel_kinds: [port.kind]}),
        op.bindings?.channels?.[port.id] || "", value => binding("channels", port.id, value));
    }
    if (block.parameters?.length) target.append(node("b", "visual-port-heading", "Parameter bindings"));
    for (const parameter of block.parameters ?? []) {
      const label = parameter.name + (parameter.unit ? " (" + parameter.unit + ")" : "");
      const offered = state.program.parameters.filter(param => (parameter.unit || "") === (param.unit || "") &&
        (parameter.type !== "integer" || param.type === "integer"));
      const current = op.bindings?.parameters?.[parameter.name];
      const suggested = offered.find(param => param.name === current);
      const mode = current === null || current === undefined ? "default" : suggested || typeof current === "string" ? "parameter" : "literal";
      selectionField(target, label + " binding", [{value: "default", label: "Block default · " + fieldText(parameter.default)},
        {value: "literal", label: "Fixed value"}, ...(offered.length ? [{value: "parameter", label: "Caller parameter"}] : [])], mode, value => {
        const take = value === "default" ? null : value === "parameter" ? offered[0]?.name : parameter.default;
        binding("parameters", parameter.name, take ?? null);
      });
      if (mode === "literal") renderScalar(target, label, current, {unit: parameter.unit, integer: parameter.type === "integer"}, value => binding("parameters", parameter.name, value));
      if (mode === "parameter") selectionField(target, label, offered.map(param => ({value: param.name, label: param.name})), current,
        value => binding("parameters", parameter.name, value));
    }
    const exports = Object.entries(block.exports ?? {});
    if (exports.length) target.append(node("b", "visual-port-heading", "Results available to caller"));
    for (const [port, output] of exports) {
      textField(target, port + " · " + output.type, op.outputs?.[port] ?? "", raw => {
        op.outputs ??= {};
        const previous = op.outputs[port];
        const value = raw.trim() ? idChange(raw, [], null, "Output") : null;
        if (value && enumerateOperations().some(({op: entry}) => producedResults(entry).some(result => result.name === value && result.name !== previous))) {
          throw new Error("That result name already exists in this program.");
        }
        if (previous && previous !== value) {
          const types = output.type === "decision" ? ["decision", "measurement"] : [output.type];
          if (rewriteReferences(previous, value, types) && !value) throw new Error("Change the operations that still use " + previous + " before clearing this output.");
        }
        if (value) op.outputs[port] = value;
        else delete op.outputs[port];
        dirty();
      }, {placeholder: "Leave blank to keep internal"});
    }
  }

  function availableExports() {
    return state.program.operations.flatMap(producedResults).filter(item => ["measurement", "decision", "waveform", "probe"].includes(item.type));
  }

  function renderExports(container) {
    const area = node("section", "visual-definition");
    area.append(node("h4", "", "Exports from this program"));
    const values = availableExports();
    for (const [port, exported] of Object.entries(state.program.exports ?? {})) {
      const row = node("div", "visual-fields visual-export-row");
      textField(row, "Port name", port, raw => {
        const label = idChange(raw, Object.keys(state.program.exports).filter(name => name !== port).map(name => ({name})), null, "Port");
        if (port === label) return;
        state.program.exports[label] = exported;
        delete state.program.exports[port];
        dirty();
      });
      const ports = values.map(item => ({value: item.name, label: item.name + " · " + item.type}));
      selectionField(row, "Result", [noValue(), ...ports], exported.value, value => {
        const type = values.find(item => item.name === value)?.type;
        if (!type) return;
        state.program.exports[port] = {type, value};
        dirty();
      });
      row.append(control("Remove export", () => { delete state.program.exports[port]; dirty(); }, "link-button"));
      area.append(row);
    }
    if (!values.length) area.append(node("p", "quiet", "Define a waveform, probe, measurement, or decision in the main sequence to export it."));
    else area.append(control("Add export", () => {
      state.program.exports ??= {};
      let name = "result";
      for (let i = 2; Object.hasOwn(state.program.exports, name); i++) name = "result_" + i;
      const [first] = values;
      state.program.exports[name] = {type: first.type, value: first.name};
      dirty();
    }));
    container.append(area);
  }

  function renderLibrary(target) {
    const filesystem = files().filter(file => file.path.endsWith(".pulse.json") && file.path !== state.saved?.path);
    const picker = node("section", "visual-definition");
    picker.append(node("h4", "", "Attach reusable block"), node("p", "quiet", "The block is copied from one saved revision and expanded into this sequence at compilation."));
    const file = filesystem.find(item => item.path === state.libraryPath) ?? filesystem[0];
    if (file) {
      state.libraryPath = file.path;
      selectionField(picker, "Saved visual program", filesystem.map(item => ({value: item.path, label: item.path})), file.path,
        value => { state.libraryPath = value; state.libraryAlias = ""; renderInspector(); });
      const suggested = slug(file.path.split("/").at(-1).replace(/\.pulse\.json$/, ""));
      textField(picker, "Block alias", state.libraryAlias, value => { state.libraryAlias = value; }, {event: "input", placeholder: suggested});
      picker.append(control("Pin saved revision", () => perform("Pinning visual block…", async () => {
        const current = state.program;
        const phasePath = state.libraryPath;
        const taken = Object.keys(current.blocks ?? {});
        let alias = state.libraryAlias.trim() || suggested;
        if (!state.libraryAlias.trim()) for (let i = 2; taken.includes(alias); i++) alias = suggested + "_" + i;
        alias = idChange(alias, taken.map(name => ({name})), null, "Block alias");
        const pinned = await rpc("read_visual", {path: phasePath});
        if (state.program !== current) throw new Error("The visual program changed while reading the saved block.");
        current.blocks ??= {};
        current.blocks[alias] = {program: copy(pinned.program), origin: {path: pinned.path, revision: pinned.revision}};
        state.libraryAlias = "";
        report("Pinned " + alias + " from revision " + pinned.revision.slice(0, 12) + ".");
        dirty();
      })));
    } else picker.append(node("p", "quiet", "Save another visual program to attach it here."));
    target.append(picker);

    for (const [alias, pinned] of Object.entries(state.program.blocks ?? {})) {
      const card = node("section", "visual-definition");
      const block = pinned.program ?? pinned;
      card.append(node("h4", "", alias), node("p", "quiet", block.label || block.name));
      if (pinned.origin?.path) card.append(node("p", "quiet mono", pinned.origin.path + " · " + String(pinned.origin.revision ?? "").slice(0, 12)));
      else card.append(node("p", "quiet", "Embedded block"));
      const ports = node("div", "visual-port-summary");
      for (const channel of block.channels ?? []) ports.append(node("span", "", channel.id + " · " + channel.kind));
      for (const [port, result] of Object.entries(block.exports ?? {})) ports.append(node("span", "", port + " · " + result.type));
      card.append(ports);
      const actions = node("div", "visual-mini-actions");
      actions.append(control("Insert block", () => {
        const profile = profiles.operations.get("include");
        if (!profile) throw new Error("This compiler profile does not support reusable blocks.");
        const op = initializeOperation(profile);
        configureBlock(op, alias);
        state.program.operations.push(op);
        selectOperation(op);
        dirty();
      }));
      const uses = enumerateOperations().filter(({op}) => op.kind === "include" && op.block === alias).length;
      const remove = control("Remove pinned block", () => { delete state.program.blocks[alias]; dirty(); }, "link-button");
      remove.disabled = Boolean(uses);
      actions.append(remove);
      if (uses) actions.append(node("span", "quiet", uses + (uses === 1 ? " inclusion" : " inclusions")));
      card.append(actions);
      target.append(card);
    }
    renderExports(target);
  }

  function renderChannels(target) {
    const group = node("div", "visual-editor-group");
    for (const ch of state.program.channels) {
      const section = node("section", "visual-definition");
      section.dataset.family = ch.kind;
      const title = node("h4", "", ch.id);
      title.append(node("small", "quiet", profiles.channels.get(ch.kind)?.label || ch.kind));
      const fields = node("div", "visual-fields");
      textField(fields, "Channel ID", ch.id, label => {
        label = idChange(label, state.program.channels, ch, "Channel");
        rewriteReferences(ch.id, label, ["channel", "channels"]);
        ch.id = label;
        dirty();
      });
      for (const field of profiles.channels.get(ch.kind)?.fields ?? []) {
        const update = value => { ch[field.name] = value; dirty(); };
        if (ch.kind === "broadcast_drive" && field.name === "carriers") renderBroadcastMembers(fields, ch.carriers, update);
        else renderField(fields, field, ch, update);
      }
      const remove = control("Remove channel", () => {
        if (rewriteReferences(ch.id, null, ["channel", "channels"])) {
          report("Change the operations that still use " + ch.id + " before removing it.", true);
          return;
        }
        state.program.channels = state.program.channels.filter(item => item !== ch);
        dirty();
      }, "link-button");
      section.append(title, fields, remove);
      group.append(section);
    }
    if (!group.children.length) group.append(node("p", "quiet", "No declared channels."));
    const picker = dropdown(catalog.channels.map(ch => ({value: ch.kind, label: ch.label})), catalog.channels[0]?.kind, "Channel type", () => {});
    const footer = node("div", "visual-mini-actions");
    footer.append(picker, control("Add channel", () => {
      state.program.channels.push(defaultChannel(picker.value));
      dirty();
    }));
    target.append(group, footer);
  }

  function renderBroadcastMembers(parent, value, update) {
    const members = Array.isArray(value) ? value : [];
    const group = node("fieldset", "visual-field visual-channel-choice visual-broadcast-members");
    group.append(node("legend", "", "Member qudits"));
    members.forEach((member, index) => {
      const row = node("div", "visual-broadcast-member");
      textField(row, "Qudit " + (index + 1), member, next => {
        if (!Number.isSafeInteger(next)) throw new Error("Enter a whole qudit ID.");
        if (members.some((other, position) => index !== position && other === next)) throw new Error("Each qudit must be distinct.");
        update(members.map((other, position) => position === index ? next : other));
      }, {number: true, integer: true, min: 0, max: 1_000_000});
      const remove = control("Remove", () => update(members.filter((_member, position) => position !== index)), "link-button");
      remove.disabled = members.length <= 2;
      remove.setAttribute("aria-label", `Remove qudit ${member}`);
      row.append(remove);
      group.append(row);
    });
    group.append(control("Add qudit", () => {
      const used = new Set(members);
      let next = 0;
      while (used.has(next)) next++;
      update([...members, next]);
    }));
    parent.append(group);
  }

  function renderParameters(target) {
    const group = node("div", "visual-editor-group");
    for (const param of state.program.parameters) {
      const block = node("section", "visual-definition");
      block.append(node("h4", "", param.name));
      const fields = node("div", "visual-fields");
      textField(fields, "Parameter name", param.name, label => {
        label = idChange(label, state.program.parameters, param, "Parameter");
        rewriteReferences(param.name, label, ["scalar", "parameter"]);
        param.name = label;
        dirty();
      });
      selectionField(fields, "Type", catalog.parameter_types.map(type => ({value: type.id, label: type.label})), param.type, value => {
        param.type = value;
        if (value === "integer") param.default = Math.trunc(param.default);
        dirty();
      });
      textField(fields, "Unit", param.unit, value => { param.unit = value; dirty(); });
      textField(fields, "Default value", param.default, value => {
        if (!Number.isFinite(value)) throw new Error("Use a finite default value.");
        param.default = value;
        dirty();
      }, {number: true, integer: param.type === "integer"});
      block.append(fields, control("Remove parameter", () => {
        if (rewriteReferences(param.name, null, ["scalar", "parameter"])) {
          report("Change the operations that still use " + param.name + " before removing it.", true);
          return;
        }
        state.program.parameters = state.program.parameters.filter(item => item !== param);
        dirty();
      }, "link-button"));
      group.append(block);
    }
    if (!group.children.length) group.append(node("p", "quiet", "Declare scalar parameters to bind operation fields to recipe sweeps."));
    target.append(group, control("Add parameter", () => {
      const taken = new Set(state.program.parameters.map(parameter => parameter.name));
      let name = "amplitude";
      for (let i = 2; taken.has(name); i++) name = "parameter_" + i;
      state.program.parameters.push({name, type: "float", unit: "", default: 0.16});
      dirty();
    }));
  }

  function renderSettings(target) {
    const fields = node("div", "visual-fields");
    textField(fields, "Routine name", state.program.name, label => {
      label = idChange(label, [], null, "Routine");
      state.program.name = label;
      if (!state.saved) state.draftPath = "routines/" + label + ".pulse.json";
      dirty();
    });
    textField(fields, "Visual file path", state.draftPath, value => {
      value = value.trim();
      if (!value.endsWith(".pulse.json")) throw new Error("Visual files use the .pulse.json extension.");
      state.draftPath = value;
      dirty(false);
    });
    if (catalog.profiles?.length) selectionField(fields, "Compiler profile", catalog.profiles.map(profile => ({value: profile.id, label: profile.label})), activeProfile(), value => {
      if (value === catalog.profiles[0].id) delete state.program.profile;
      else state.program.profile = value;
      const unavailable = enumerateOperations().filter(({op}) => operationProfile(op).requires_profile && operationProfile(op).requires_profile !== activeProfile());
      if (unavailable.length) report("This program still contains " + unavailable.length + " operation(s) requiring another compiler profile.", true);
      dirty();
    });
    target.append(fields);
    if (state.saved) target.append(control("Reload saved program", () => open(state.saved.path, {force: true}), "button small"));
  }

  function openInspector(view) {
    state.browse = view;
    state.inspectorOpen = true;
    renderInspector();
    const toggle = lanes.querySelector(".visual-inspector-toggle");
    if (toggle?.getClientRects().length) inspector.scrollIntoView?.({block: "nearest"});
  }

  function renderInspector() {
    inspector.dataset.open = String(state.inspectorOpen);
    lanes.querySelector(".visual-inspector-toggle")?.setAttribute("aria-expanded", String(state.inspectorOpen));
    disconnectWaveform?.();
    disconnectWaveform = null;
    disconnectSamplePreview?.();
    disconnectSamplePreview = null;
    const tabs = node("nav", "tabs visual-inspector-tabs");
    tabs.setAttribute("aria-label", "Visual program details");
    const panel = node("div", "visual-inspector-body");
    for (const [value, label] of [["operation", "Operation"], ["channels", "Channels"], ["parameters", "Parameters"], ["library", "Library"], ["settings", "File"]]) {
      const tab = control(label, () => { state.browse = value; renderInspector(); }, "");
      tab.setAttribute("aria-pressed", String(state.browse === value));
      tabs.append(tab);
    }
    let wave;
    if (state.browse === "channels") renderChannels(panel);
    else if (state.browse === "parameters") renderParameters(panel);
    else if (state.browse === "library") renderLibrary(panel);
    else if (state.browse === "settings") renderSettings(panel);
    else wave = renderOperationInspector(panel);
    inspector.replaceChildren(tabs, panel);
    if (wave) disconnectWaveform = wave.connect();
    if (state.snapshot) for (const item of panel.querySelectorAll("input, select, textarea, button:not(.visual-region-links button, .visual-mini-actions .link-button)")) item.disabled = true;
  }

  function key() {
    return JSON.stringify([state.language, state.program, visualContext?.(state.saved?.path)?.recipe_path]);
  }

  function mappingFor(id) {
    const mapping = state.preview?.source_map?.[id];
    if (Number.isFinite(mapping)) return {start_line: mapping, end_line: mapping};
    return mapping;
  }

  function focusSource(operationId) {
    if (state.outputTab !== "source") {
      state.outputTab = "source";
      renderOutput();
    }
    const span = mappingFor(operationId);
    if (!span) return;
    const line = output.querySelector('[data-line="' + Number(span.start_line) + '"]');
    if (!line) return;
    if (embedded) outputDisclosure.open = true;
    line.focus();
    line.scrollIntoView?.({block: "nearest"});
  }

  function renderSource(text, map) {
    const source = node("div", "visual-code");
    source.setAttribute("aria-label", "Generated source lines");
    const selected = mappingFor(state.selected);
    const lines = text.replace(/\n$/, "").split("\n");
    lines.forEach((line, index) => {
      const number = index + 1;
      const operation = operationAtSourceLine(number, map);
      const marker = operation ? control(String(number), () => {
        const op = enumerateOperations().find(item => item.op.id === operation)?.op;
        if (op) selectOperation(op);
        focusSource(operation);
      }, "visual-code-marker") : node("span", "visual-code-marker", String(number));
      if (operation) marker.setAttribute("aria-label", "Select operation at generated line " + number);
      const row = node("div", "visual-code-line");
      row.dataset.line = number;
      row.tabIndex = -1;
      if (selected && number >= selected.start_line && number <= selected.end_line) row.dataset.selected = "true";
      row.append(marker, node("code", "", line || " "));
      source.append(row);
    });
    return source;
  }

  function renderNativeSchedule(target) {
    const run = state.run;
    const schedule = run?.schedule ?? run?.results?.[0]?.schedule;
    if (!run || !schedule) return;
    const graph = node("div", "visual-native-schedule");
    const events = scheduleEvents(schedule);
    const options = control("Open recorded run", () => openRun(run.id), "link-button");
    const label = run.stale ? "Recorded schedule · earlier program revision" : "Recorded schedule · " + (schedule.duration_ns ?? "—") + " ns";
    graph.append(header(label, options));
    const timeline = node("div");
    graph.append(timeline);
    showTimeline(timeline, events, state.scheduleSelected, index => {
      state.scheduleSelected = index;
      const event = events.find(item => item.index === index)?.event;
      const mapped = recordedVisualOperation(event, run);
      const op = mapped ? enumerateOperations().find(item => item.op.id === mapped)?.op : null;
      if (op) selectOperation(op);
      else renderOutput();
    });
    const selected = events.find(item => item.index === state.scheduleSelected);
    if (selected) graph.append(node("p", "inline-status mono", selected.name + " · " + selected.lane + " · " + fieldText(selected.start) + " " + selected.unit));
    target.append(graph);
  }

  function renderOutput() {
    const schedule = !embedded ? state.run?.schedule ?? state.run?.results?.[0]?.schedule : undefined;
    outputLabel.textContent = schedule ? "Generated source & schedule" : "Generated source";
    const tabs = node("nav", "tabs visual-output-tabs");
    tabs.setAttribute("aria-label", "Compiler output");
    const body = node("div", "visual-output-body");
    if (!state.preview) {
      body.append(node("p", "visual-output-empty quiet", `Preview the sequence to generate ${sourceLanguageLabel(state.language)} source.`));
    } else {
      const outdated = state.previewKey !== key();
      if (outdated) body.append(node("p", "inline-status", "Preview is from an earlier program draft."));
      body.append(renderSource(state.preview.text, state.preview.source_map));
      const buttons = node("div", "visual-output-actions");
      const use = embedded && onUseSource ? control("Use in editor", () => {
        perform("Preparing editor draft…", async () => {
          if (state.snapshot || state.previewKey !== key() || !files().some(file => file.path === state.sourceTarget)) return;
          const loaded = await onUseSource({
            text: state.preview.text,
            language: state.language,
            path: state.sourceTarget,
            sourceMap: state.preview.source_map,
          });
          if (loaded) {
            outputDisclosure.open = false;
            state.inspectorOpen = false;
            renderInspector();
          }
        });
      }) : null;
      function updateDraftAction() {
        if (!use) return;
        use.hidden = !files().some(file => file.path === state.sourceTarget);
        use.disabled = state.snapshot || state.previewKey !== key();
      }
      const pathname = textField(buttons, "Generated source path", state.sourceTarget, value => {
        state.sourceTarget = value.trim();
        updateDraftAction();
      }, {event: "input"});
      pathname.autocomplete = "off";
      const review = control("Review source write", () => perform("Reviewing generated source…", reviewSource));
      review.disabled = outdated || Boolean(state.snapshot);
      if (use) {
        use.title = "Place the generated source in the working editor as an unsaved draft";
        updateDraftAction();
        buttons.append(use);
      }
      buttons.append(review);
      if (state.emitted) {
        const emittedCurrent = state.emitted.programKey === key();
        buttons.append(control("Open source file", () => openSource(state.emitted.path), "link-button"),
          control("Register experiment", () => registerRoutine(state.emitted.path, state.emitted), "button small"));
        const picker = dropdown([noValue("Find recipe for source"), ...recipes().map(recipe => ({value: recipe.path, label: recipe.name || recipe.path}))],
          state.compileRecipe, "Experiment to compile", value => { state.compileRecipe = value; });
        const compile = control("Compile saved recipe", () => perform("Compiling through " + state.language + "…", compileSaved));
        compile.disabled = outdated || !emittedCurrent || state.emitted.language !== state.language;
        buttons.append(picker, compile);
        if (!emittedCurrent) body.append(node("p", "inline-status", "Review and write the latest generated source before compiling this draft."));
      }
      body.append(buttons);
    }
    const scheduled = node("div", "visual-output-schedule");
    if (schedule) renderNativeSchedule(scheduled);
    const useSchedule = Boolean(schedule && (state.outputTab === "schedule" || !state.preview));
    body.hidden = useSchedule;
    scheduled.hidden = !useSchedule;
    for (const [key, label, active, available] of [
      ["source", `${sourceLanguageLabel(state.language)} source`, !useSchedule, true],
      ["schedule", "Compiled schedule", useSchedule, schedule],
    ]) {
      if (!available) continue;
      const tab = control(label, () => {
        state.outputTab = key;
        renderOutput();
        output.querySelector('[data-output="' + key + '"]')?.focus();
      }, "");
      tab.dataset.output = key;
      tab.setAttribute("aria-pressed", String(active));
      tabs.append(tab);
    }
    output.replaceChildren(tabs, body, scheduled);
  }

  async function generate({passive = false} = {}) {
    const request = ++generationRequest;
    const program = state.program;
    const activeKey = key();
    const hasCurrentPreview = state.preview && state.previewKey === activeKey;
    const openedBeforeGeneration = embedded && (outputDisclosure.open || hasCurrentPreview);
    if (!passive && hasCurrentPreview) {
      state.outputTab = "source";
      renderOutput();
      revealOutput();
    }
    const graph = state.saved?.path;
    const context = visualContext?.(graph);
    const preview = await rpc("generate_visual", {language: state.language, program: copy(program),
      ...(context?.recipe_path ? {...context, graph_path: graph} : {})});
    if (request !== generationRequest || program !== state.program || key() !== activeKey) {
      if (passive) return;
      throw new Error("The program changed during generation. Refresh the source preview.");
    }
    state.preview = preview;
    state.previewKey = activeKey;
    state.sourceTarget ||= preview.suggested_path;
    if (!passive && !state.emitted && state.saved && !state.snapshot && !state.dirty && files().some(file => file.path === state.sourceTarget)) {
      const review = await rpc("visual_diff", {path: state.saved.path, revision: state.saved.revision, language: state.language, source: state.sourceTarget, ...context});
      if (request === generationRequest && state.program === program && key() === activeKey && review.linked && review.current_revision && !review.diff) {
        state.emitted = {...review, revision: review.current_revision, language: state.language, programKey: activeKey};
      }
    }
    state.outputTab = "source";
    if (!passive) report("Generated source for " + state.language + ".");
    renderOutput();
    if (!passive && !openedBeforeGeneration && request === generationRequest && state.program === program && key() === activeKey) {
      revealOutput();
    }
  }

  async function saveProgram() {
    if (state.snapshot) throw new Error("Fork the recorded program before saving edits.");
    const path = state.draftPath || "routines/" + slug(state.program.name) + ".pulse.json";
    const current = state.saved?.path === path ? state.saved.revision : null;
    const before = draft();
    const checkpoint = savedDraft;
    const saved = await rpc("save_visual", {path, program: JSON.parse(before.program), revision: current});
    onSaved?.({path: saved.path || path, revision: saved.revision});
    if (savedDraft !== checkpoint) {
      await refresh();
      return saved;
    }
    state.saved = saved;
    savedDraft = {...before, path: saved.path || path};
    if (state.draftPath === before.path) state.draftPath = savedDraft.path;
    Object.assign(currentDraft, draft());
    state.dirty = !sameDraft(currentDraft, savedDraft);
    report("Saved " + path + ".");
    await refresh();
    renderTop();
    return saved;
  }

  function dialogClose() {
    if (dialog.close) dialog.close();
    else dialog.removeAttribute("open");
  }

  function showDiff(review, save) {
    const title = node("h3", "", "Review generated source");
    title.id = "visual-diff-title";
    dialog.setAttribute("aria-labelledby", title.id);
    const description = node("p", "quiet mono", review.path);
    const diff = node("pre", "visual-diff");
    for (const line of String(review.diff || "No source text changes.").split("\n")) {
      diff.append(node("span", line.startsWith("+") ? "diff-add" : line.startsWith("-") ? "diff-remove" : "", line + "\n"));
    }
    const buttons = node("div", "view-actions");
    const submit = control(review.current_revision ? "Update generated source" : "Create source file", () => {
      dialogClose();
      perform("Writing reviewed source…", save);
    }, "button primary");
    buttons.append(control("Cancel", dialogClose), submit);
    const differentOwner = review.current_revision && !review.linked;
    const impact = differentOwner ? node("p", "quiet", "This working file has edits outside the saved visual program. Review the whole diff before updating the file.") : null;
    dialog.replaceChildren(...[title, description, impact, diff, buttons].filter(Boolean));
    if (dialog.showModal) dialog.showModal();
    else dialog.setAttribute("open", "");
    submit.focus();
  }

  async function reviewSource() {
    if (state.previewKey !== key()) throw new Error("Generate a preview for this program revision first.");
    const before = key();
    const language = state.language;
    if (!state.saved || state.dirty) await saveProgram();
    if (key() !== before) throw new Error("The program changed while preparing the source write.");
    const requested = {path: state.saved.path, revision: state.saved.revision, language,
      source: state.sourceTarget || state.preview.suggested_path, ...visualContext?.(state.saved.path)};
    const review = await rpc("visual_diff", requested);
    showDiff(review, async () => {
      if (key() !== before) throw new Error("The program changed after reviewing the diff.");
      const emitted = await rpc("materialize_visual", {...requested, source_revision: review.current_revision ?? null,
        ...(review.target_revision ? {target_revision: review.target_revision} : {})});
      state.emitted = {...emitted, language, programKey: before};
      state.sourceTarget = emitted.path;
      report("Wrote " + emitted.path + ".");
      await refresh();
      renderOutput();
    });
  }

  async function compileSaved() {
    if (!state.emitted?.path || state.emitted.programKey !== key()) throw new Error("Write the current generated source before compiling.");
    const compiledKey = key();
    let recipe;
    if (state.compileRecipe) {
      recipe = await rpc("read_recipe", {path: state.compileRecipe});
      if (recipe.recipe?.routine?.source !== state.emitted.path) throw new Error("Choose an experiment registered against " + state.emitted.path + ".");
    } else {
      for (const item of recipes()) {
        const candidate = await rpc("read_recipe", {path: item.path});
        if (candidate.recipe?.routine?.source === state.emitted.path) { recipe = candidate; break; }
      }
    }
    if (!recipe) throw new Error("Register an experiment for the generated source first.");
    const currentSource = await rpc("read_file", {path: state.emitted.path});
    if (currentSource.revision !== state.emitted.revision) throw new Error("The generated source has newer edits. Review the current source diff or compile from Experiment.");
    const submitted = await rpc("submit", {path: recipe.path, revision: recipe.revision, action: "compile", point_index: 0});
    await finishCompile(submitted, state.emitted.source_map ?? state.preview?.source_map, compiledKey);
  }

  async function compileGraph() {
    const path = state.saved?.path;
    if (!path) throw new Error("Save the visual program before compiling it.");
    await refresh();
    const matching = recipes().filter(recipe => recipe.kind === "visual" && recipe.source === path);
    if (!matching.length) throw new Error("Register the graph as an experiment first.");
    if (matching.length > 1) {
      showGraphRecipes(matching);
      return;
    }
    await submitGraph(matching[0].path);
  }

  function showGraphRecipes(choices) {
    const title = node("h3", "", "Compile visual experiment");
    title.id = "visual-compile-title";
    dialog.setAttribute("aria-labelledby", title.id);
    const picker = dropdown(choices.map(item => ({value: item.path, label: item.name})), choices[0].path,
      "Visual experiment", () => {});
    const compile = control("Compile first sweep point", () => {
      dialogClose();
      perform("Compiling visual recipe…", () => submitGraph(picker.value));
    }, "button primary");
    dialog.replaceChildren(title, picker, control("Cancel", dialogClose), compile);
    if (dialog.showModal) dialog.showModal();
    else dialog.setAttribute("open", "");
    picker.focus();
  }

  async function submitGraph(recipePath) {
    const saved = state.saved;
    const expected = key();
    const recipe = await rpc("read_recipe", {path: recipePath});
    if (recipe.recipe?.routine?.kind !== "visual" || recipe.recipe.routine.source !== saved.path || expected !== key()) {
      throw new Error("Choose an experiment for this graph and compile the current revision.");
    }
    const params = {path: recipe.path, revision: recipe.revision, point_index: 0};
    const submitted = state.dirty
      ? await rpc("compile_source", {...params, source: saved.path, source_revision: saved.revision, text: JSON.stringify(state.program)})
      : await rpc("submit", {...params, action: "compile"});
    await finishCompile(submitted, null, expected);
  }

  async function finishCompile(submitted, sourceMap, compiledKey) {
    let run = submitted;
    while (["queued", "running", "pending"].includes(run.status)) {
      await new Promise(resolve => setTimeout(resolve, 400));
      run = await rpc("get_run", {id: run.id});
    }
    if (run.status !== "succeeded") {
      await onCompiled?.(run);
      throw new Error(run.error?.message ?? run.error ?? "Compilation " + run.status + ".");
    }
    if (!sourceMap && run.visual_source) sourceMap = (await rpc("read_run_visual", {id: run.id})).source_map;
    state.run = {...run, visualMap: sourceMap, stale: compiledKey !== key()};
    const clock = run.schedule?.clock_ghz ?? run.results?.[0]?.schedule?.clock_ghz;
    if (!state.run.stale && Number.isFinite(clock)) state.lastCompileClock = {key: timingContextKey(), clock};
    state.scheduleSelected = null;
    state.outputTab = "schedule";
    renderOutput();
    if (state.boardView === "timing") void resolveTimingClock();
    if (!embedded) revealOutput();
    report("Recorded compile " + String(run.id).slice(0, 12) + ".");
    await refresh();
    await onCompiled?.(run);
  }

  function prepareProgram(name) {
    openRequest++;
    state.program = emptyProgram(name);
    state.saved = null;
    state.snapshot = null;
    state.draftPath = "routines/" + name + ".pulse.json";
    state.dirty = false;
    state.selected = null;
    state.scope = "root";
    state.gridScope = "root";
    state.placing = null;
    state.boardView = "steps";
    state.timingClock = null;
    state.outlineOpen = false;
    state.inspectorOpen = false;
    state.outputTab = "source";
    state.browse = "operation";
    state.preview = null;
    state.previewKey = null;
    state.sourceTarget = null;
    state.emitted = null;
    state.run = null;
    state.compileRecipe = null;
    state.collapsed.clear();
    state.libraryPath = "";
    state.libraryAlias = "";
    outputDisclosure.open = false;
    hiddenPalette.hidden = true;
    hiddenPalette.replaceChildren();
  }

  function newProgram() {
    if (state.dirty && !window.confirm("Discard unsaved visual program edits?")) return;
    prepareProgram("pulse_routine");
    if (profiles.channels.has("drive")) state.program.channels.push(defaultChannel("drive"));
    resetHistory();
    report("");
    render();
  }

  async function ensureCatalog() {
    if (catalog) return;
    if (pendingCatalog) return pendingCatalog;
    pendingCatalog = rpc("visual_catalog").then(result => {
      const typed = {waveform: "waveform", waveform_math: "waveform", measure: "measurement", probe: "probe", acquire: "measurement",
        classical_submit: "pending", classical_wait: "decision", classical_compare: "decision"};
      for (const op of result.operations) {
        if (typed[op.kind]) {
          for (const field of op.fields) {
            if (field.name === "result") Object.assign(field, {output: true, produces: typed[op.kind]});
            if (field.name === "in_time_result") Object.assign(field, {output: true, produces: "decision"});
          }
        }
      }
      catalog = result;
      profiles = {channels: new Map(catalog.channels.map(ch => [ch.kind, ch])), operations: new Map(catalog.operations.map(op => [op.kind, op]))};
      const driveWaveform = profiles.operations.get("drive_waveform");
      if (driveWaveform) profiles.operations.set("play", driveWaveform);
    }).finally(() => { pendingCatalog = null; });
    return pendingCatalog;
  }

  async function present() {
    try {
      await ensureCatalog();
      if (!state.program) {
        const active = activeProgram?.();
        const programs = files().filter(file => file.path.endsWith(".pulse.json"));
        const linked = programs.find(file => file.path === active?.path);
        const first = linked ?? programs[0];
        if (linked && languages.some(item => item.value === active.language)) state.language = active.language;
        if (first) await open(first.path);
        else newProgram();
      } else {
        render();
      }
    } catch (error) {
      report(message(error), true);
    }
  }

  async function open(path, {force = false, snapshot = null, operation = null, run = null, current} = {}) {
    const request = ++openRequest;
    if (!snapshot && !state.snapshot && state.saved?.path === path && !force) { render(); return; }
    if (state.dirty && !window.confirm("Discard unsaved visual program edits?")) return;
    const previousProgram = JSON.stringify(state.program);
    await ensureCatalog();
    const saved = snapshot ? await rpc("read_run_visual", {id: snapshot}) : await rpc("read_visual", {path});
    const capturedSource = snapshot && saved.source
      ? await rpc("read_snapshot_file", {id: snapshot, path: saved.source})
      : null;
    if (request !== openRequest || (current && !current())) return;
    if (state.dirty && JSON.stringify(state.program) !== previousProgram) {
      report("The graph changed while opening another program. Save your edits before switching.", true);
      return;
    }
    prepareProgram(saved.program.name);
    state.saved = saved;
    state.snapshot = snapshot;
    state.program = copy(saved.program);
    state.draftPath = saved.path;
    const recorded = operation && enumerateOperations().some(item => item.op.id === operation);
    state.selected = recorded ? operation : state.program.operations[0]?.id ?? null;
    if (recorded) {
      const item = selectedOperation();
      state.gridScope = scopeKey(item?.parent, item?.region);
    }
    resetHistory();
    if (snapshot) {
      if (capturedSource) {
        state.language = saved.language ?? state.language;
        state.preview = {text: capturedSource.text, source_map: saved.source_map};
        state.previewKey = key();
      }
      if (run) state.run = {...run, visualMap: saved.source_map};
      report("Recorded visual program · " + snapshot.slice(0, 12));
    }
    else report("");
    render();
    if (!snapshot && state.program.operations.length) generate({passive: true}).catch(() => {});
  }

  async function detectChanges() {
    if (!state.saved || state.snapshot || refreshFlag || phase) return;
    const request = openRequest;
    const current = state.saved;
    refreshFlag = true;
    try {
      const saved = await rpc("read_visual", {path: current.path});
      if (request !== openRequest || current !== state.saved || phase) return;
      if (saved.revision !== current.revision) {
        if (state.dirty) report("The visual file changed on disk. Keep this draft or reload the saved file before continuing.", true);
        else await open(saved.path, {force: true});
      }
    } catch (error) {
      report(message(error), true);
    } finally {
      refreshFlag = false;
    }
  }

  return {present, open, detectChanges, setEmbedded, setSharedHistory, restoreSharedDraft,
    get path() { return state.saved?.path; }, get dirty() { return state.dirty; },
    get snapshot() { return state.snapshot; },
    save() { if (profiles && state.program && state.dirty) perform("Saving program…", saveProgram); }};
}
