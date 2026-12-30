// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { PulseRpcError } from "../rpc";
import { utf8ByteLength } from "../utf8";
import { browserVisualOperations, browserVisualShapes, generateBrowserVisual } from "./visualMlir";
import { migrateKinds } from "./visualVocabulary";

export const graphExtension = ".pulse.json";
export const sourceLinkPath = (path: string) => path + ".pulsemap.json";
export type VisualEmission = ReturnType<typeof generateBrowserVisual>;
type VisualProgram = Record<string, unknown> & { name: string };

export interface VisualLink {
  version: 1;
  path: string;
  revision: string;
  source: string;
  source_revision: string;
  language: "mlir";
  program: Record<string, unknown>;
  source_map: VisualEmission["source_map"];
}

function object(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function graphError(message: string, code: string): never {
  throw new PulseRpcError(message, code);
}

export function encodeGraph(program: unknown): { program: VisualProgram; text: string } {
  if (!object(program) || program.version !== 2) graphError("The visual program must declare version 2.", "visual_version");
  if (typeof program.name !== "string" || !program.name.trim() || program.name.length > 120) {
    graphError("Give the visual program a name of up to 120 characters.", "visual_name");
  }
  for (const field of ["channels", "parameters", "operations"]) {
    const rows = program[field];
    if (rows !== undefined && (!Array.isArray(rows) || rows.some(row => !object(row)))) {
      graphError(`Visual program ${field} must be a list of objects.`, "visual_shape");
    }
  }
  let text: string;
  let migrated: Record<string, unknown>;
  try {
    migrated = migrateKinds(program);
    text = JSON.stringify(migrated, (_key, value) => {
      if (typeof value === "number" && !Number.isFinite(value)) throw new Error("Nonfinite number");
      return value;
    }, 2) + "\n";
  } catch {
    graphError("The visual program must contain finite JSON values.", "visual_shape");
  }
  if (utf8ByteLength(text) > 1024 * 1024) {
    graphError("The visual program exceeds the 1 MiB document limit.", "too_large");
  }
  return { program: migrated as VisualProgram, text };
}

export function parseGraph(text: string) {
  let program: unknown;
  try { program = JSON.parse(text); }
  catch { return graphError("Choose a visual program containing valid JSON.", "visual_shape"); }
  return encodeGraph(program).program;
}

export function emitGraph(language: unknown, program: unknown, options: unknown = {}) {
  if (language !== "mlir") graphError("Choose the Pulse MLIR compiler for this browser visual program.", "unsupported_adapter");
  if (!object(options)) graphError("Choose visual compiler settings.", "visual_shape");
  const checked = encodeGraph(program).program;
  try { return generateBrowserVisual(checked, options); }
  catch (error) { return graphError(error instanceof Error ? error.message : String(error), "visual_compile"); }
}

export function visualLink(emitted: VisualEmission, graph: { path: string; revision: string }, source: { path: string; revision: string }): VisualLink {
  return { version: 1, path: graph.path, revision: graph.revision, source: source.path, source_revision: source.revision,
    language: emitted.language, program: emitted.program, source_map: emitted.source_map };
}

export function matchingVisualLink(text: string, source: { path: string; revision: string }): VisualLink | undefined {
  try {
    const link = JSON.parse(text) as Partial<VisualLink> | null;
    if (link?.version === 1 && link.source === source.path && link.source_revision === source.revision && link.language === "mlir" &&
        typeof link.path === "string" && link.path.endsWith(graphExtension) && typeof link.revision === "string" &&
        object(link.source_map)) {
      return { ...link, program: encodeGraph(link.program).program } as VisualLink;
    }
  } catch { /* An invalid or obsolete map does not describe the saved source. */ }
}

export function unifiedVisualDiff(path: string, before: string, after: string) {
  if (before === after) return "";
  const lines = (text: string) => text.match(/[^\n]*\n|[^\n]+$/g) ?? [];
  const oldLines = lines(before);
  const newLines = lines(after);
  const min = Math.min(oldLines.length, newLines.length);
  let first = 0;
  let last = 0;
  while (first < min && oldLines[first] === newLines[first]) first++;
  while (first + last < min && oldLines[oldLines.length - last - 1] === newLines[newLines.length - last - 1]) last++;
  const start = Math.max(0, first - 3);
  const endContext = Math.min(last, 3);
  const oldChange = oldLines.slice(first, oldLines.length - last);
  const newChange = newLines.slice(first, newLines.length - last);
  const body = [
    ...oldLines.slice(start, first).map(line => " " + line),
    ...oldChange.map(line => "-" + line),
    ...newChange.map(line => "+" + line),
    ...oldLines.slice(oldLines.length - last, oldLines.length - last + endContext).map(line => " " + line),
  ].map(line => line.endsWith("\n") ? line : line + "\n\\ No newline at end of file\n");
  const context = first - start + endContext;
  const range = (count: number) => count ? `${start + 1},${count}` : `${start},0`;
  return `--- a/${path}\n+++ b/${path}\n@@ -${range(oldChange.length + context)} +${range(newChange.length + context)} @@\n` + body.join("");
}

interface VisualCatalog {
  operations: Array<{ kind: string; fields: Array<{ name: string; choices?: unknown[] }> }>;
  channels: Array<{ kind: string; fields: Array<{ name: string }> }>;
}

let catalog: Promise<VisualCatalog> | undefined;
export function browserVisualCatalog() {
  catalog ??= (async () => {
    const base = new URL(import.meta.env.BASE_URL, location.href);
    const response = await fetch(new URL("builder/catalog.json", base));
    if (!response.ok) graphError("The Pulse Builder operation catalog is unavailable.", "visual_catalog");
    const document = await response.json() as VisualCatalog;
    const channels = document.channels.filter(channel => ["drive", "broadcast_drive", "readout", "coupling", "move", "link"].includes(channel.kind))
      .map(channel => ({ ...channel, fields: channel.fields
        .filter(field => field.name !== "line" || !["coupling", "move"].includes(channel.kind))
        .map(field => field.name === "line" ? { ...field, label: "Target line name" }
          : channel.kind === "move" && field.name === "index" ? { ...field, label: "Move line index" } : field) }));
    const operations = document.operations.filter(op => browserVisualOperations.has(op.kind)).map(op => ({
      ...op, fields: op.fields.map(field => field.name === "shape" && field.choices
        ? { ...field, choices: field.choices.filter(choice => typeof choice === "string" && browserVisualShapes.has(choice)) }
        : field),
    }));
    return { ...document, channels, operations };
  })().catch(error => { catalog = undefined; throw error; });
  return catalog;
}
