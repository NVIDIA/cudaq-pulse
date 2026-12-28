// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";
import { simulateMemory } from "./detectorSimulation";
import { detectorCodeOptions } from "./starterDetectors";
import { readWorkspaceMemoryCode } from "./workspaceMemoryCode";

describe("QEC memory simulation", () => {
  it.each(detectorCodeOptions)("keeps %s stabilizers and logical observables quiet with ideal gates", (_, code) => {
    const fixture = { ...code, qubits: code.qubits.length };
    const result = simulateMemory(fixture, { rounds: 4, shots: 16, seed: 27, gateError: 0, readoutError: 0, basis: code.memoryBasis });
    expect(result.counts.flat().every(value => value === 0)).toBe(true);
    expect(result.firstShot).toHaveLength(5);
    expect(result.logicalErrors).toBe(0);
    expect(result.decodedErrors).toBe(0);
  });

  it.each(detectorCodeOptions)("closes pure readout faults at the time boundary for %s", (_, code) => {
    const fixture = { ...code, qubits: code.qubits.length };
    const result = simulateMemory(fixture, { rounds: 8, shots: 64, seed: 27, gateError: 0, readoutError: 0.1, basis: code.memoryBasis });
    for (const check of code.checks.keys()) {
      const count = result.counts.reduce((sum, round) => sum + round[check], 0);
      expect(count).toBeGreaterThan(0);
      expect(count % 2).toBe(0);
    }
    expect(result.logicalErrors).toBe(0);
    expect(result.decodedErrors).toBe(0);
  });

  it("makes noisy shots reproducible and decodes some logical faults", () => {
    const code = detectorCodeOptions[0][1];
    const fixture = { ...code, qubits: code.qubits.length };
    const settings = { rounds: 8, shots: 512, seed: 17, gateError: 0.002, readoutError: 0.005, basis: code.memoryBasis };
    const result = simulateMemory(fixture, settings);
    expect(result).toEqual(simulateMemory(fixture, settings));
    expect(result.logicalErrors).toBeGreaterThan(0);
    expect(result.decodedErrors).toBeLessThan(result.logicalErrors);
    expect(result.unmatched).toBeGreaterThan(0);
  });

  it("loads a workspace code and rejects noncommuting checks", () => {
    const document = {
      version: 1, name: "Local CSS code", qubits: 3, memory_basis: "X",
      checks: [{ id: "LocalX", basis: "X", support: [0, 1] }, { id: "LocalPair", basis: "X", support: [1, 2] }],
      logical: { X: [0], Z: [0, 1, 2] },
    };
    const code = readWorkspaceMemoryCode(JSON.stringify(document));
    expect(code.checks.map(item => item.id)).toEqual(["LocalX", "LocalPair"]);
    const result = simulateMemory(code, { rounds: 2, shots: 8, seed: 4, gateError: 0, readoutError: 0, basis: code.memoryBasis });
    expect(result.counts).toEqual([[0, 0], [0, 0], [0, 0]]);
    document.checks[1].basis = "Z";
    expect(() => readWorkspaceMemoryCode(JSON.stringify(document))).toThrow("All stabilizer checks must commute.");
  });
});
