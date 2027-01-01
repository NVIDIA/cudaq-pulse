// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

function object(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

export function migrateKinds(program: Record<string, unknown>) {
  // Keep shared definitions and cycles visible to the compiler's existing block validation.
  const graphs = new WeakMap<Record<string, unknown>, Record<string, unknown>>();
  const regions = new WeakMap<unknown[], unknown[]>();

  function migrateRegion(rows: unknown): unknown {
    if (!Array.isArray(rows)) return rows;
    const previous = regions.get(rows);
    if (previous) return previous;
    const migrated: unknown[] = [];
    regions.set(rows, migrated);
    for (const row of rows) {
      if (!object(row)) {
        migrated.push(row);
        continue;
      }
      const operation = { ...row };
      if (operation.kind === "play" || operation.kind === "drive") operation.kind = "drive_waveform";
      for (const key of ["body", "else_body"]) {
        if (key in operation) operation[key] = migrateRegion(operation[key]);
      }
      migrated.push(operation);
    }
    return migrated;
  }

  function migrateGraph(graph: Record<string, unknown>) {
    const previous = graphs.get(graph);
    if (previous) return previous;
    const document = { ...graph };
    graphs.set(graph, document);
    if ("operations" in document) document.operations = migrateRegion(document.operations);
    if (object(document.blocks)) {
      document.blocks = Object.fromEntries(Object.entries(document.blocks).map(([name, block]) => {
        if (!object(block)) return [name, block];
        if ("program" in block) {
          return [name, { ...block, program: object(block.program) ? migrateGraph(block.program) : block.program }];
        }
        return [name, migrateGraph(block)];
      }));
    }
    return document;
  }

  return migrateGraph(program);
}
