// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

type SourceLocation = { line: number; column: number };
export type PythonTracedOperation = { operation: string; location: SourceLocation | null };
export type PythonMlirLocation = SourceLocation & { outputLine: number };

const operationName = /^\s*(?:%[\w.$#-]+(?::\d+)?(?:\s*,\s*%[\w.$#-]+(?::\d+)?)*\s*=\s*)?(pulse\.[\w_]+)(?=\s|$)/;

export function pythonMlirLocations(text: string, recording: PythonTracedOperation[]): PythonMlirLocation[] {
  const kinds = new Set(recording.map(row => row.operation));
  const decoded = text.split("\n").flatMap((text, index) => {
    const operation = operationName.exec(text)?.[1];
    return operation && kinds.has(operation) ? [{ operation, outputLine: index + 1 }] : [];
  });
  // The packed decoder emits these records in tape order. If the selected
  // operations did not survive that decoding one for one, leave them unlinked.
  if (decoded.length !== recording.length || decoded.some((row, index) => row.operation !== recording[index].operation)) return [];
  return decoded.flatMap(({ outputLine }, index) => {
    const location = recording[index].location;
    return location ? [{ ...location, outputLine }] : [];
  });
}

export function annotateCapturedPythonMlir(text: string, source: { path: string; text: string }, locations: unknown) {
  if (!Array.isArray(locations) || !locations.length || locations.length > 16384) return;
  const lines = text.split("\n");
  const sourceLines = source.text.split(/\r?\n/);
  const mapped = new Map<number, SourceLocation>();
  for (const row of locations) {
    if (!row || !Number.isSafeInteger(row.outputLine) || !Number.isSafeInteger(row.line) ||
        !Number.isSafeInteger(row.column) || !operationName.test(lines[row.outputLine - 1] ?? "") ||
        row.line < 1 || row.line > sourceLines.length || row.column < 1 ||
        row.column > new TextEncoder().encode(sourceLines[row.line - 1]).length + 1 ||
        mapped.has(row.outputLine)) return;
    mapped.set(row.outputLine, { line: row.line, column: row.column });
  }
  return lines.map((text, index) => {
    const location = mapped.get(index + 1);
    return location ? `${text} loc(${JSON.stringify(source.path)}:${location.line}:${location.column})` : text;
  }).join("\n");
}
