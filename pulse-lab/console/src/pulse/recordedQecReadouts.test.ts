// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { expect, it } from "vitest";
import { analyzeQecReadouts, recordedReadoutChange } from "./recordedQecReadouts";

const checkA = { readout: 5, qudit: 3 };
const checkB = { readout: 6, qudit: 4 };
const code = {
  version: 1, name: "Phase memory", qubits: 3, memory_basis: "X",
  checks: [{ id: "X01", basis: "X", support: [0, 1] }, { id: "X12", basis: "X", support: [1, 2] }],
  logical: { X: [0], Z: [0, 1, 2] },
};
const rounds = [0, 1].map(round => ({
  X01: { ...checkA, iteration: [round] },
  X12: { ...checkB, iteration: [round] },
}));
const mapping = { version: 1, code, rounds };
const measurements = [
  { ...rounds[0].X01, start_ns: 0, end_ns: 2 },
  { readout: 9, qudit: 7, iteration: [], start_ns: 0, end_ns: 3 },
  { ...rounds[0].X12, start_ns: 2, end_ns: 5 },
  { ...rounds[1].X12, start_ns: 5, end_ns: 7 },
  { ...rounds[1].X01, start_ns: 6, end_ns: 9 },
];
const records = [[0, 9, 1, 1, 1], [1, 9, 1, 0, 1], [0, 9, 1, -1, 1], [1, 9, 0, 2, 1]];
const shots = JSON.stringify({ measurements, records });

it("pairs a check across actual readout identities and counts only complete binary shots", () => {
  const result = analyzeQecReadouts(mapping, shots);
  expect(result.rounds).toEqual([[0, 2], [4, 3]]);
  expect(result.completeShots).toBe(2);
  expect(result.changeCounts).toEqual([[1, 1]]);
  expect(result.records).toEqual(records);
  expect(recordedReadoutChange(-1, 0)).toBeUndefined();
  expect(recordedReadoutChange(0, 2)).toBeUndefined();
});

it("rejects missing, reused, and out-of-order acquisition mappings", () => {
  expect(() => analyzeQecReadouts({ ...mapping, rounds: [rounds[0], { X01: rounds[1].X01 }] }, shots))
    .toThrow("must map each configured check exactly once");
  expect(() => analyzeQecReadouts({ ...mapping, rounds: [rounds[0], { ...rounds[1], X01: { ...checkA, iteration: [2] } }] }, shots))
    .toThrow("does not match a recorded measurement");
  expect(() => analyzeQecReadouts({ ...mapping, rounds: [rounds[0], { ...rounds[1], X01: rounds[0].X01 }] }, shots))
    .toThrow("reuses a mapped measurement");
  expect(() => analyzeQecReadouts({ ...mapping, rounds: [...rounds].reverse() }, shots))
    .toThrow("overlaps or precedes");
  expect(() => analyzeQecReadouts(mapping, JSON.stringify({ measurements, records: [[0, 1]] })))
    .toThrow("does not match the measurement columns");
});

it("uses captured point identities for the native raw shot matrix", () => {
  const matrix = JSON.stringify(records);
  expect(analyzeQecReadouts(mapping, matrix, measurements)).toEqual(analyzeQecReadouts(mapping, shots));
  expect(() => analyzeQecReadouts(mapping, matrix)).toThrow("no measurement identities");
  expect(() => analyzeQecReadouts(mapping, JSON.stringify({ records }), measurements)).toThrow("no measurement identities");
});
