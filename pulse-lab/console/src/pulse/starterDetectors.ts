// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

export type Basis = "X" | "Z";
type Coordinate = readonly [x: number, y: number];
type Bit = 0 | 1;

export type Stabilizer = { id: string; basis: Basis; support: number[]; position: Coordinate };
type Fault = { kind: "data"; qubit: number; pauli: Basis } | { kind: "measurement"; check: string };
type InputRound = { label: string; fault?: Fault };
export type DetectorRow = { check: Stabilizer; previous: Bit; syndrome: Bit; detector: Bit };
export type DetectorRound = InputRound & { number: number; rows: DetectorRow[] };
export type StarterFixture = {
  name: string; experiment: string; code: string; description: string; source: string;
  qubits: Coordinate[]; checks: Stabilizer[]; rounds: DetectorRound[];
  logical: Record<Basis, readonly number[]>;
  memoryBasis: Basis;
};

const repository = "https://github.com/NVIDIA/cudaq-qec/blob/3e2180bc13a0ccb4db1ccb06d345a554a2aa5c38/";
export const memoryCircuitSource = `${repository}libs/qec/lib/device/memory_circuit.cpp#L27-L45`;
export const demSource = `${repository}docs/sphinx/components/qec/detector_error_models.rst`;

function buildRounds(checks: Stabilizer[], rounds: InputRound[]): DetectorRound[] {
  let previous: Bit[] = checks.map(() => 0);
  const xErrors = new Set<number>();
  const zErrors = new Set<number>();
  return rounds.map((step, number) => {
    const { fault } = step;
    if (fault?.kind === "data") {
      const errors = fault.pauli === "X" ? xErrors : zErrors;
      if (errors.has(fault.qubit)) errors.delete(fault.qubit);
      else errors.add(fault.qubit);
    }
    const rows = checks.map((check, index): DetectorRow => {
      // An error toggles a CSS check precisely when its Pauli anticommutes on the support.
      const errors = check.basis === "X" ? zErrors : xErrors;
      const dataParity = check.support.filter(qubit => errors.has(qubit)).length % 2;
      const measurementFlip = fault?.kind === "measurement" && fault.check === check.id;
      const syndrome = (dataParity ^ Number(measurementFlip)) as Bit;
      return { check, previous: previous[index], syndrome, detector: (previous[index] ^ syndrome) as Bit };
    });
    previous = rows.map(row => row.syndrome);
    return { ...step, number: number + 1, rows };
  });
}

function makeFixture(config: Omit<StarterFixture, "rounds">, rounds: InputRound[]) {
  return { ...config, rounds: buildRounds(config.checks, rounds) };
}

// Positions are the CUDA-Q QEC distance-3 stabilizer grid in the default ZH orientation.
const surfaceQubits: Coordinate[] = Array.from({ length: 9 }, (_, index) => [25 + (index % 3) * 25, 25 + Math.floor(index / 3) * 25]);
const surfaceChecks: Stabilizer[] = [
  { id: "X0", basis: "X", support: [0, 3], position: [12.5, 37.5] },
  { id: "X1", basis: "X", support: [1, 2, 4, 5], position: [62.5, 37.5] },
  { id: "X2", basis: "X", support: [3, 4, 6, 7], position: [37.5, 62.5] },
  { id: "X3", basis: "X", support: [5, 8], position: [87.5, 62.5] },
  { id: "Z0", basis: "Z", support: [1, 2], position: [62.5, 12.5] },
  { id: "Z1", basis: "Z", support: [0, 1, 3, 4], position: [37.5, 37.5] },
  { id: "Z2", basis: "Z", support: [4, 5, 7, 8], position: [62.5, 62.5] },
  { id: "Z3", basis: "Z", support: [6, 7], position: [37.5, 87.5] },
];

const steaneSupport = [[0, 1, 2, 3], [1, 2, 4, 5], [2, 3, 5, 6]];
const steaneChecks: Stabilizer[] = (["X", "Z"] as const).flatMap(basis => steaneSupport.map((support, index) => ({
  id: `${basis}${index}`, basis, support, position: [22 + index * 28, basis === "X" ? 17 : 83],
})));
const repetitionChecks: Stabilizer[] = [
  { id: "X0", basis: "X", support: [0, 1], position: [33.5, 30] },
  { id: "X1", basis: "X", support: [1, 2], position: [66.5, 30] },
];

const fixtures: Record<string, StarterFixture> = {
  transmons: makeFixture({
    name: "Transmons", experiment: "Rotated surface code", code: 'get_code("surface_code", distance=3, orientation="ZH")',
    description: "A bit flip on the center data qubit changes the neighboring Z-check outcomes.",
    source: `${repository}libs/qec/python/tests/test_surface_code.py#L52-L109`,
    qubits: surfaceQubits, checks: surfaceChecks,
    logical: { X: [0, 1, 2], Z: [0, 3, 6] }, memoryBasis: "Z",
  }, [
    { label: "Reference outcomes" }, { label: "Data fault · X on q4", fault: { kind: "data", qubit: 4, pauli: "X" } },
    { label: "Readout fault · Z0 outcome flips", fault: { kind: "measurement", check: "Z0" } }, { label: "Readout recovers" },
  ]),
  "neutral-atoms": makeFixture({
    name: "Neutral Atoms", experiment: "Steane [[7,1,3]] code", code: 'get_code("steane")',
    description: "A phase flip changes the X checks whose four-qubit support includes the affected atom.",
    source: `${repository}libs/qec/lib/codes/steane.cpp#L29-L34`,
    qubits: [[20, 43], [40, 43], [60, 43], [80, 43], [30, 61], [50, 61], [70, 61]], checks: steaneChecks,
    logical: { X: [0, 1, 2, 3, 4, 5, 6], Z: [0, 1, 2, 3, 4, 5, 6] }, memoryBasis: "X",
  }, [
    { label: "Reference outcomes" }, { label: "Data fault · Z on q5", fault: { kind: "data", qubit: 5, pauli: "Z" } },
    { label: "Readout fault · X0 outcome flips", fault: { kind: "measurement", check: "X0" } }, { label: "Readout recovers" },
  ]),
  "cat-qubits": makeFixture({
    name: "Cat Qubits", experiment: "X-basis repetition checks", code: 'get_code("repetition", distance=3)',
    description: "The stock code supplies adjacent ZZ checks. This example uses the same neighbors in the X basis. A phase fault on the middle cat qubit changes both parities.",
    source: `${repository}libs/qec/lib/codes/repetition.cpp#L37-L48`,
    qubits: [[17, 63], [50, 63], [83, 63]], checks: repetitionChecks,
    logical: { X: [0], Z: [0, 1, 2] }, memoryBasis: "X",
  }, [
    { label: "Reference outcomes" }, { label: "Data fault · Z on q1", fault: { kind: "data", qubit: 1, pauli: "Z" } },
    { label: "Readout fault · X0 outcome flips", fault: { kind: "measurement", check: "X0" } }, { label: "Readout recovers" },
  ]),
};

export function starterDetectorFixture(starter: string | undefined) {
  const key = starter === "transmon-rabi" ? "transmons" : starter ?? "";
  return Object.prototype.hasOwnProperty.call(fixtures, key) ? fixtures[key] : undefined;
}

export const detectorCodeOptions = Object.entries(fixtures);

export function detectorSupport(check: Stabilizer) {
  return check.support.map(qubit => `${check.basis}${qubit}`).join(" · ");
}
