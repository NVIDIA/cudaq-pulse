// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { utf8ByteLength } from "../utf8";

type SourceLocation = { line: number; column: number; path?: string };
export type PythonTracedOperation = { operation: string; location: SourceLocation | null };
export type PythonMlirLocation = SourceLocation & { outputLine: number };

const operationName = /^\s*(?:%[\w.$#-]+(?::\d+)?(?:\s*,\s*%[\w.$#-]+(?::\d+)?)*\s*=\s*)?((?:pulse|scf|classical|arith)\.[\w_]+)(?=\s|$)/;

// The custom MLIR printer puts a region operation's location after the
// closing brace. Its source link belongs on the operation header.
export function mlirRegionEnds(lines: string[]) {
  const ends = new Map<number, number>();
  const open: { line: number; indent: number }[] = [];
  lines.forEach((text, index) => {
    if (!text.trim() || text.trimStart().startsWith("//")) return;
    const indent = text.length - text.trimStart().length;
    const region = open[open.length - 1];
    if (region && indent === region.indent && /^\s*}\s*else\s*{\s*$/.test(text)) return;
    while (open.length && indent <= open[open.length - 1].indent) {
      const previous = open.pop()!;
      if (indent === previous.indent && /^\s*}(?:\s+loc\(.*\))?\s*$/.test(text)) ends.set(previous.line, index);
    }
    if (/^scf\.(?:if|for)$/.test(operationName.exec(text)?.[1] ?? "") && text.trimEnd().endsWith("{")) {
      open.push({ line: index, indent });
    }
  });
  return ends;
}

export function pythonMlirLocations(text: string, recording: PythonTracedOperation[]): PythonMlirLocation[] {
  const decoded = text.split("\n").flatMap((text, index) => {
    const operation = operationName.exec(text)?.[1];
    return operation ? [{ operation, outputLine: index + 1 }] : [];
  });
  // The packed decoder emits these records in tape order. If the selected
  // operations did not survive one for one, leave that group unlinked.
  const aligned = [false, true].flatMap(arithmetic => {
    const recorded = recording.filter(({ operation }) => operation.startsWith("arith.") === arithmetic);
    const kinds = new Set(recorded.map(row => row.operation));
    const matching = decoded.filter(({ operation }) => kinds.has(operation));
    if (matching.length !== recorded.length || matching.some((row, index) => row.operation !== recorded[index].operation)) return [];
    return matching.flatMap(({ outputLine }, index) => {
      const location = recorded[index].location;
      return location ? [{ ...location, outputLine }] : [];
    });
  });
  return aligned.sort((left, right) => left.outputLine - right.outputLine);
}

export function annotateCapturedPythonMlir(text: string, source: { path: string; text: string }, locations: unknown) {
  if (!Array.isArray(locations) || !locations.length || locations.length > 16384) return;
  const lines = text.split("\n");
  const sourceLines = source.text.split(/\r?\n/);
  const mapped = new Map<number, SourceLocation>();
  const regions = mlirRegionEnds(lines);
  for (const row of locations) {
    if (!row || !Number.isSafeInteger(row.outputLine) || !Number.isSafeInteger(row.line) ||
        !Number.isSafeInteger(row.column) || !operationName.test(lines[row.outputLine - 1] ?? "") ||
        (row.path !== undefined && row.path !== source.path) ||
        row.line < 1 || row.line > sourceLines.length || row.column < 1 ||
        row.column > utf8ByteLength(sourceLines[row.line - 1]) + 1) return;
    const output = row.outputLine - 1;
    const target = regions.get(output) ?? output;
    if (target === output && lines[output].trimEnd().endsWith("{")) continue;
    if (mapped.has(target + 1)) return;
    mapped.set(target + 1, { line: row.line, column: row.column });
  }
  return lines.map((text, index) => {
    const location = mapped.get(index + 1);
    return location ? `${text} loc(${JSON.stringify(source.path)}:${location.line}:${location.column})` : text;
  }).join("\n");
}
