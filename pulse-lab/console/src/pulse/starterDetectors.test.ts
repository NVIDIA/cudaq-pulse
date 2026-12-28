// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { expect, it } from "vitest";
import { starterDetectorFixture } from "./starterDetectors";

it.each(["transmons", "neutral-atoms", "cat-qubits"])("derives reproducible consecutive-round detectors for %s", starter => {
  const fixture = starterDetectorFixture(starter)!;
  expect(fixture.rounds.map(round => round.rows.filter(row => row.detector).length)).toEqual([0, 2, 1, 1]);
  for (const [index, round] of fixture.rounds.entries()) {
    for (const [rowIndex, row] of round.rows.entries()) {
      expect(row.previous).toBe(index ? fixture.rounds[index - 1].rows[rowIndex].syndrome : 0);
      expect(row.detector).toBe(row.previous ^ row.syndrome);
      expect(row.check.support.every(qubit => fixture.qubits[qubit] !== undefined)).toBe(true);
    }
  }
  const x = fixture.checks.filter(check => check.basis === "X");
  const z = fixture.checks.filter(check => check.basis === "Z");
  for (const left of x) for (const right of z) {
    expect(left.support.filter(qubit => right.support.includes(qubit)).length % 2).toBe(0);
  }
});

it("maps the public transmon starter without assigning an example to unrelated projects", () => {
  expect(starterDetectorFixture("transmon-rabi")).toBe(starterDetectorFixture("transmons"));
  expect(starterDetectorFixture(undefined)).toBeUndefined();
  expect(starterDetectorFixture("constructor")).toBeUndefined();
});
