// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { formatValue, scheduleEvents } from "./charts.js";
import { hideMlirLocations } from "./mlir-locations.js";
import { waveformViewer } from "./waveforms.js";

const pageSize = 1_200;
const maxPageCharacters = 96_000;
const maxLineWidth = 4_000;
const activePhases = new Set(["pending", "queued", "running", "cancel_requested", "cancelling"]);
const failedPhases = new Set(["failed", "error", "cancelled", "canceled"]);
const knownArtifacts = new Map([
  ["scheduled_mlir", ["Scheduled MLIR", "ir"]],
  ["pulse", ["Pulse MLIR", "ir"]],
  ["qop", ["QOP MLIR", "ir"]],
  ["cudm", ["CuDM MLIR", "ir"]],
  ["llvm", ["LLVM IR", "ir"]],
  ["controller", ["Controller JSON", "json"]],
]);
const mlirArtifacts = new Set(["captured_mlir", "scheduled_mlir", "pulse", "qop", "cudm"]);
const filters = [
  ["comments", "Comments"],
  ["directives", "Directives"],
  ["blanks", "Blanks"],
  ["labels", "Labels"],
];
const traceName = "@schedule-trace";
const legacyPythonBanner = /^(?:\/\/ (?:Python (?:source|device|import) SHA-256 [a-f0-9]{64}[^\r\n]*|Captured Python source SHA-256 [a-f0-9]{64}|CUDA-Q Pulse Python capture, CPython [^\r\n]*, packed schema [\d.]+)\r?\n)+/;

function node(tag, classes, text) {
  const element = document.createElement(tag);
  if (classes) element.className = classes;
  if (text !== undefined) element.textContent = text;
  return element;
}

function action(label, handler, classes = "button small") {
  const button = node("button", classes, label);
  button.type = "button";
  button.addEventListener("click", handler);
  return button;
}

function artifactChoices(artifacts, schedule) {
  const choices = new Map();
  for (const item of artifacts) {
    const name = item.name ?? item.path ?? item.id;
    if (!name || choices.has(name)) continue;
    const filename = (item.path ?? name).split("/").at(-1);
    if (name === "schedule" || filename === "schedule.json") continue;
    const mlir = mlirArtifacts.has(name) || /\.mlir$/i.test(filename);
    const format = /\.json$/i.test(filename) ? "json" : mlir || /\.(ll|qasm|asm)$/i.test(filename) ? "ir" : "text";
    const [label, kind] = knownArtifacts.get(name) ?? [filename, format];
    choices.set(name, { name, label, kind, mlir: kind === "ir" && mlir });
  }
  if (schedule) choices.set(traceName, { name: traceName, label: "Schedule trace", kind: "trace", local: true });
  const rank = name => {
    if (name === traceName) return knownArtifacts.size + 1;
    const index = Array.from(knownArtifacts.keys()).indexOf(name);
    return index < 0 ? knownArtifacts.size : index;
  };
  return [...choices.values()].sort((a, b) => rank(a.name) - rank(b.name));
}

function messageText(value) {
  if (value == null) return "";
  if (typeof value === "string") return value;
  return typeof value.message === "string" ? value.message : JSON.stringify(value);
}

function runDuration(run) {
  if (run?.action !== "compile" || !run.started_at || !run.finished_at) return "";
  const elapsed = Date.parse(run.finished_at) - Date.parse(run.started_at);
  if (!Number.isFinite(elapsed) || elapsed < 0) return "";
  return elapsed < 1_000 ? `${elapsed} ms` : `${formatValue(elapsed / 1_000, 3)} s`;
}

function sourceLocation(path, line, run) {
  const lineNumber = Number(line);
  if (typeof path !== "string" || !path || !Number.isSafeInteger(lineNumber) || lineNumber < 1 || !run?.id) return null;
  const source = run.recipe?.routine?.source;
  if (source && (path === source || path.endsWith("/" + source))) return { path: source, line: lineNumber, runId: run.id };
  if (path.startsWith("/") || path.includes("\\") || path.includes("://") || path.split("/").includes("..") || path.startsWith("<")) return null;
  return { path, line: lineNumber, runId: run.id };
}

function lineLocation(text, aliases, run) {
  const location = text.match(/\bloc\("((?:[^"\\]|\\.)+)":(\d+):\d+\)/);
  if (location) return sourceLocation(location[1], location[2], run);
  const alias = text.match(/\bloc\((#[\w.$-]+)\)/)?.[1];
  return alias ? aliases.get(alias) ?? null : null;
}

function codeLines(source, kind, run, mlir) {
  const lines = source.split(/\r?\n/);
  if (lines.length > 1 && lines.at(-1) === "") lines.pop();
  const aliases = new Map();
  if (kind === "ir") {
    for (const text of lines) {
      const alias = text.match(/^\s*(#[\w.$-]+)\s*=\s*loc\("/)?.[1];
      if (alias) aliases.set(alias, lineLocation(text, aliases, run));
    }
  }
  return lines.flatMap((original, index) => {
    const text = mlir ? hideMlirLocations(original) : original;
    if (text === null) return [];
    const line = text.trim();
    let tag = "";
    if (!line) tag = "blanks";
    else if (kind !== "json") {
      if (/^(\/\/|;|#(?:\s|$))/.test(line)) tag = "comments";
      else if (/^(#[\w.$-]+\s*=|\.[\w.$-]+\s)/.test(line)) tag = "directives";
      else if (/^\^?[\w.$-]+(?:\([^)]*\))?\s*:(?:\s*(?:\/\/.*)?$)/.test(line)) tag = "labels";
    }
    return [{ number: index + 1, text, tag, location: kind === "ir" ? lineLocation(original, aliases, run) : null }];
  });
}

function traceLines(schedule, run) {
  return scheduleEvents(schedule).map(({ event, index, name, lane, timed, start, duration, unit }) => {
    const location = event.source ?? event.location;
    const path = typeof location === "string" ? location : location?.path ?? location?.file;
    const at = timed ? `${formatValue(start)} ${unit}` : "Untimed";
    const size = duration ? ` +${formatValue(duration)} ${unit}` : "";
    return {
      number: index + 1,
      text: `${(at + size).padEnd(24)} ${lane.padEnd(21)} ${name}`,
      location: sourceLocation(path, location?.line ?? event.source_line, run),
    };
  });
}

const tokens = {
  json: /"(?:[^"\\]|\\.)*"|\b(?:true|false|null)\b|[+-]?\b\d+(?:\.\d+)?(?:e[+-]?\d+)?\b/gi,
  ir: /"(?:[^"\\]|\\.)*"|(?:\/\/|;|#\s).*|[%@^!#][\w.$-]+|[+-]?\b\d+(?:\.\d+)?(?:e[+-]?\d+)?\b|\b(?:module|attributes|return|loc|[A-Za-z_]\w*\.[\w.]+)\b/gi,
  trace: /\b\d+(?:\.\d+)?\b|\bUntimed\b|\b(?:ns|ticks|cycles)\b/g,
};

function tokenClass(value, suffix, kind) {
  if (/^(\/\/|;|#\s)/.test(value)) return "comment";
  if (value.startsWith('"')) return kind === "json" && /^\s*:/.test(suffix) ? "keyword" : "string";
  if (/^[+-]?\d/.test(value)) return "number";
  if (/^[@%]/.test(value)) return "symbol";
  if (/^[!#^]/.test(value)) return "type";
  return "keyword";
}

function highlighted(target, text, kind, plain) {
  const bounded = text.slice(0, maxLineWidth);
  const expression = tokens[kind];
  if (!expression || plain) target.textContent = bounded;
  else {
    let offset = 0;
    for (const match of bounded.matchAll(expression)) {
      const start = match.index;
      const value = match[0];
      target.append(bounded.slice(offset, start));
      offset = start + value.length;
      target.append(node("span", "compiler-token-" + tokenClass(value, bounded.slice(offset), kind), value));
    }
    target.append(bounded.slice(offset));
  }
  if (text.length > maxLineWidth) target.append(node("span", "compiler-token-comment", " …"));
}

async function copyText(text) {
  if (!globalThis.navigator?.clipboard?.writeText) return false;
  try {
    await globalThis.navigator.clipboard.writeText(text);
    return true;
  } catch {
    return false;
  }
}

function downloadLink(artifact) {
  if (!artifact?.downloadUrl) return null;
  let url;
  try {
    url = new URL(artifact.downloadUrl, window.location.href);
  } catch {
    return null;
  }
  if (url.origin !== window.location.origin || url.pathname !== "/artifact") return null;
  const link = node("a", "button small", "Download");
  link.href = url.href;
  link.download = "";
  return link;
}

export function installCompilerOutput(root, { readArtifact, openSourceLine } = {}) {
  const toolbar = node("div", "compiler-output-toolbar");
  const selector = node("select", "compiler-format");
  selector.setAttribute("aria-label", "Compiler output format");
  const filterGroup = node("div", "compiler-output-filters");
  filterGroup.setAttribute("role", "group");
  filterGroup.setAttribute("aria-label", "Hide output lines");
  filterGroup.append(node("span", "compiler-filter-heading", "Filter"));
  const controls = new Map();
  for (const [key, text] of filters) {
    const label = node("label", "compiler-filter");
    const checkbox = node("input");
    checkbox.type = "checkbox";
    checkbox.setAttribute("aria-label", "Hide " + (key === "blanks" ? "blank lines" : text.toLowerCase()));
    checkbox.addEventListener("change", () => {
      page = 0;
      render(true);
    });
    label.append(checkbox, document.createTextNode(text));
    filterGroup.append(label);
    controls.set(key, checkbox);
  }
  const stateLabel = node("span", "compiler-output-status");
  stateLabel.setAttribute("role", "status");
  toolbar.append(selector, filterGroup, stateLabel);

  const diagnostics = node("details", "compiler-output-diagnostics");
  const summary = node("summary");
  const messages = node("ul", "diagnostic-list");
  diagnostics.append(summary, messages);
  const noticeList = node("div", "compiler-output-notices");
  const body = node("div", "compiler-output-body");
  const actions = node("div", "compiler-output-actions");
  const feedback = node("span", "quiet");
  feedback.setAttribute("aria-live", "polite");
  const provenance = node("span", "compiler-output-provenance");
  const copy = action("Copy", async () => {
    const text = activeText;
    if (text !== null) feedback.textContent = await copyText(text)
      ? "Copied"
      : "Select the output or download the original artifact.";
  });
  copy.title = "Copy the full output";
  actions.append(copy, feedback, provenance);
  root.replaceChildren(toolbar, diagnostics, noticeList, body, actions);

  let state = {};
  let formats = [];
  let preferred = null;
  let selected = null;
  let contextKey = "";
  let cache = new Map();
  let labels = "";
  let diagnosticLabels = "";
  let noticeLabels = "";
  let lastRendering = [];
  let page = 0;
  let activeText = null;

  selector.addEventListener("change", () => {
    preferred = selector.value;
    selected = formats.find(item => item.name === preferred) ?? null;
    page = 0;
    render();
    load();
  });

  function load() {
    const name = selected?.name;
    if (!state.visible || !name || selected.local || !state.run?.id || cache.has(name) || !readArtifact) return;
    const current = cache;
    const runId = state.run.id;
    const pointIndex = state.pointIndex;
    current.set(name, { pending: true });
    render();
    Promise.resolve().then(() => readArtifact(name, { runId, pointIndex })).then(artifact => {
      current.set(name, { artifact });
      if (current === cache && selected?.name === name) render();
    }, error => {
      current.set(name, { error: messageText(error) || "The recorded artifact could not be opened." });
      if (current === cache && selected?.name === name) render();
    });
  }

  function update(next) {
    state = { visible: true, artifacts: [], diagnostics: [], notices: [], ...next };
    const key = JSON.stringify([state.run?.id, state.pointIndex]);
    if (key !== contextKey) {
      contextKey = key;
      cache = new Map();
      page = 0;
    }
    formats = artifactChoices(state.artifacts, state.schedule);
    const choice = formats.find(item => item.name === preferred) ?? formats[0] ?? null;
    if (choice?.name !== selected?.name) page = 0;
    selected = choice;
    const formatLabels = JSON.stringify(formats.map(item => [item.name, item.label]));
    if (formatLabels !== labels) {
      labels = formatLabels;
      selector.replaceChildren(...(formats.length ? formats.map(item => new Option(item.label, item.name)) : [new Option("No compiler output", "")]));
    }
    selector.disabled = !formats.length;
    selector.value = selected?.name ?? "";

    const label = state.status ?? state.run?.status;
    const phase = state.run?.action === "compile" || state.previous ? "Compile" : "Run";
    const timing = state.previous ? "" : runDuration(state.run);
    const running = activePhases.has(label);
    const failed = failedPhases.has(label);
    const outcome = label && label !== "succeeded"
      ? label.replaceAll("_", " ")
      : state.run ? (phase === "Compile" ? "Compiled" : "Recorded") : "";
    const status = [running || failed ? phase + " " + outcome : outcome, timing].filter(Boolean).join(" · ");
    if (status !== stateLabel.textContent) stateLabel.textContent = status;
    stateLabel.dataset.phase = running ? "active" : failed ? "failed" : state.run ? "recorded" : "";
    stateLabel.hidden = !status;
    const origin = state.run ? [
      state.run.recipe?.name,
      String(state.run.id ?? "").slice(0, 12),
      Number.isInteger(state.pointIndex) ? "Point " + (state.pointIndex + 1) : "",
    ].filter(Boolean).join(" · ") : "";
    if (origin !== provenance.textContent) provenance.textContent = origin;
    provenance.hidden = !origin;

    const list = new Map();
    for (const diagnostic of state.diagnostics) {
      const message = messageText(diagnostic);
      if (message) list.set(message, diagnostic?.level ?? diagnostic?.severity ?? "");
    }
    const reported = messageText(state.error);
    if (reported) list.set(reported, "error");
    const currentLabels = JSON.stringify([...list]);
    if (currentLabels !== diagnosticLabels) {
      diagnosticLabels = currentLabels;
      summary.textContent = `Diagnostics (${list.size})`;
      messages.replaceChildren(...[...list].map(([message, level]) => {
        const item = node("li");
        if (level) {
          const severity = node("span", "compiler-diagnostic-level", level);
          severity.dataset.level = level;
          item.append(severity);
        }
        item.append(document.createTextNode(message));
        return item;
      }));
      diagnostics.hidden = !list.size;
      if (failed && list.size) diagnostics.open = true;
    }
    const notices = [...new Set([...(state.previous ? ["Showing the last successful compilation."] : []), ...state.notices].filter(Boolean))];
    const currentNotices = JSON.stringify(notices);
    if (currentNotices !== noticeLabels) {
      noticeLabels = currentNotices;
      noticeList.replaceChildren(...notices.map(item => node("p", "inline-status", item)));
      noticeList.hidden = !notices.length;
    }
    render();
    load();
  }

  function content(lines, kind) {
    const filtered = lines.filter(({ tag }) => !tag || !controls.get(tag)?.checked || controls.get(tag)?.disabled);
    if (!filtered.length) {
      body.append(node("p", "compiler-output-placeholder", lines.length ? "No lines match the filters." : "This output is empty."));
      return;
    }
    const starts = [0];
    let characters = 0;
    let linesInPage = 0;
    for (const [index, line] of filtered.entries()) {
      const lineWidth = Math.min(line.text.length, maxLineWidth);
      if (linesInPage === pageSize || characters + lineWidth > maxPageCharacters) {
        starts.push(index);
        characters = 0;
        linesInPage = 0;
      }
      characters += lineWidth;
      linesInPage++;
    }
    const count = starts.length;
    page = Math.min(page, count - 1);
    const offset = starts[page];
    const end = starts[page + 1] ?? filtered.length;
    const frame = node("pre", "compiler-output-code");
    frame.tabIndex = 0;
    frame.setAttribute("aria-label", selected.label);
    const code = node("code", "compiler-output-lines");
    code.style.setProperty("--line-digits", String(lines.at(-1).number).length);
    let shortened = false;
    for (const line of filtered.slice(offset, end)) {
      const row = node("span", "compiler-output-line");
      const source = line.location && openSourceLine;
      const index = source
        ? action(line.number, () => openSourceLine(line.location), "compiler-line-number compiler-line-link")
        : node("span", "compiler-line-number", line.number);
      if (source) {
        index.title = `Open recorded source ${line.location.path}:${line.location.line}`;
        index.setAttribute("aria-label", index.title);
      } else index.setAttribute("aria-hidden", "true");
      const label = node("span", "compiler-line-text");
      if (line.tag === "comments") label.classList.add("compiler-token-comment");
      highlighted(label, line.text, kind, line.tag === "comments");
      row.append(index, label, "\n");
      code.append(row);
      shortened ||= line.text.length > maxLineWidth;
    }
    frame.append(code);
    body.append(frame);
    if (count > 1 || shortened) {
      const pager = node("div", "compiler-output-page");
      if (shortened) pager.append(node("span", "quiet", "Long lines are shortened in the preview."));
      if (count > 1) {
        const previous = action("Previous", () => changePage(-1, "previous"));
        const next = action("Next", () => changePage(1, "next"));
        previous.dataset.page = "previous";
        next.dataset.page = "next";
        previous.disabled = !page;
        next.disabled = page === count - 1;
        pager.append(previous, node("span", "quiet", `${offset + 1}–${end} of ${filtered.length} lines`), next);
      }
      body.append(pager);
    }
  }

  function changePage(delta, direction) {
    page += delta;
    render(true);
    const same = body.querySelector(`[data-page="${direction}"]:not(:disabled)`);
    (same ?? body.querySelector(".compiler-output-code"))?.focus();
  }

  function render(force = false) {
    for (const [key, control] of controls) {
      control.disabled = !selected || selected.kind === "trace" || (selected.kind === "json" && key !== "blanks");
    }
    const record = cache.get(selected?.name);
    const parts = [
      contextKey, selected?.name, record, selected?.local ? state.schedule : null,
      selected?.name === "controller" ? state.event : null,
      !selected ? state.status : "", !selected ? messageText(state.error) : "",
    ];
    if (!force && lastRendering.length === parts.length && parts.every((part, index) => part === lastRendering[index])) return;
    lastRendering = parts;
    body.replaceChildren();
    body.setAttribute("aria-busy", String(Boolean(record?.pending)));
    feedback.textContent = "";
    activeText = null;
    for (const link of actions.querySelectorAll("a")) link.remove();
    const artifact = record?.artifact;
    const download = downloadLink(artifact);
    if (download) actions.insertBefore(download, feedback);

    if (!selected) {
      const error = messageText(state.error);
      const label = error || (activePhases.has(state.status) ? "Compilation is in progress." : "Compile a routine to see its output.");
      const placeholder = node("p", "compiler-output-placeholder", label);
      if (error) placeholder.classList.add("error-text");
      body.append(placeholder);
    } else if (selected.kind === "trace") {
      const lines = traceLines(state.schedule, state.run);
      activeText = lines.map(line => line.text).join("\n");
      content(lines, "trace");
    } else if (artifact && !["download", "base64"].includes(artifact.encoding)) {
      const value = artifact.text ?? artifact.content ?? "";
      const text = typeof value === "string" ? value : JSON.stringify(value, null, 2);
      activeText = selected.kind === "ir" ? text.replace(legacyPythonBanner, "") : text;
      if (selected.name === "controller") {
        let program = null;
        try { program = JSON.parse(activeText); } catch { /* Keep showing the recorded file. */ }
        const waveform = program && waveformViewer(program, state.event);
        if (waveform) {
          const preview = node("details", "compiler-output-envelope");
          preview.append(node("summary", "", "Waveform preview"), waveform);
          body.append(preview);
        }
      }
      content(codeLines(activeText, selected.kind, state.run, selected.mlir), selected.kind);
    } else if (artifact) {
      const size = Number.isFinite(artifact.size) ? ` · ${artifact.size.toLocaleString()} bytes` : "";
      body.append(node("p", "compiler-output-placeholder", `Download the original artifact${size}.`));
    } else if (record?.error) {
      const retry = action("Retry", () => {
        cache.delete(selected.name);
        load();
      });
      const message = node("div", "compiler-output-placeholder");
      message.append(node("p", "error-text", record.error), retry);
      body.append(message);
    } else {
      body.append(node("p", "compiler-output-placeholder", state.visible ? "Loading recorded artifact…" : "Select the Compiler view to read this artifact."));
    }
    copy.hidden = activeText === null;
    actions.hidden = activeText === null && !download && provenance.hidden;
  }

  update({ visible: false });
  return { update };
}
