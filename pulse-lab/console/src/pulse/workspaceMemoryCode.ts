// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { MemoryCode } from "./detectorSimulation";
import type { Basis } from "./starterDetectors";

export const workspaceMemoryPath = "qec/memory.json";
export type WorkspaceMemoryCode = MemoryCode & { experiment: string; memoryBasis: Basis };

function object(value: unknown): Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Expected an object.");
  return value as Record<string, unknown>;
}

function support(value: unknown, qubits: number, label: string): number[] {
  if (!Array.isArray(value) || !value.length || new Set(value).size !== value.length ||
      value.some(index => !Number.isInteger(index) || index < 0 || index >= qubits)) {
    throw new Error(`${label} must list distinct, zero-based qubit indices.`);
  }
  return value;
}

const anticommutes = (left: number[], right: number[]) =>
  left.filter(qubit => right.includes(qubit)).length % 2 === 1;

export function readWorkspaceMemoryCode(text: string): WorkspaceMemoryCode {
  const fields = object(JSON.parse(text));
  const { version, name, qubits, memory_basis: memoryBasis } = fields;
  if (version !== 1 || typeof name !== "string" || !name.trim() || name.length > 80 ||
      typeof qubits !== "number" || !Number.isInteger(qubits) || qubits < 2 || qubits > 16 ||
      (memoryBasis !== "X" && memoryBasis !== "Z")) {
    throw new Error("Provide version 1, a name, 2–16 data qubits, and an X or Z memory_basis.");
  }
  if (!Array.isArray(fields.checks) || !fields.checks.length || fields.checks.length >= qubits) {
    throw new Error("Provide one or more checks, with fewer checks than data qubits.");
  }
  const ids = new Set<string>();
  const checks = fields.checks.map((item, index): MemoryCode["checks"][number] => {
    const { id, basis, support: indices } = object(item);
    if (typeof id !== "string" || !/^[A-Za-z0-9_-]{1,16}$/.test(id) || ids.has(id) || (basis !== "X" && basis !== "Z")) {
      throw new Error(`Check ${index + 1} needs a unique id and an X or Z basis.`);
    }
    ids.add(id);
    return { id, basis, support: support(indices, qubits, id) };
  });
  const logicalFields = object(fields.logical);
  const logical = { X: support(logicalFields.X, qubits, "Logical X"), Z: support(logicalFields.Z, qubits, "Logical Z") };
  if (!anticommutes(logical.X, logical.Z) ||
      checks.some(check => anticommutes(check.support, logical[check.basis === "X" ? "Z" : "X"]))) {
    throw new Error("Logical X and Z must anticommute with one another and commute with every check.");
  }
  if (checks.some(left => checks.some(right => left.basis !== right.basis && anticommutes(left.support, right.support)))) {
    throw new Error("All stabilizer checks must commute.");
  }
  return { experiment: name.trim(), qubits, checks, logical, memoryBasis };
}
