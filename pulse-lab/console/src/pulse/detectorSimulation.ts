// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { Basis, Stabilizer } from "./starterDetectors";

export type MemoryCode = {
  qubits: number;
  checks: Pick<Stabilizer, "id" | "basis" | "support">[];
  logical: Record<Basis, readonly number[]>;
};
export type MemorySettings = {
  rounds: number;
  shots: number;
  seed: number;
  gateError: number;
  readoutError: number;
  basis: Basis;
};
type Pauli = { x: number; z: number };
type Gate = { control: number; target: number };
type CheckCircuit = { basis: Basis; gates: Gate[]; support: number };
type Fault = { check: number; gate?: number; pauli?: Pauli };
type Boundary = { round: number; syndrome: number; detectors: number; events: number[] };
export type MemoryResult = {
  counts: number[][];
  firstShot: Boundary[];
  logicalErrors: number;
  decodedErrors: number;
  unmatched: number;
};

const parity = (bits: number) => {
  let value = 0;
  while (bits) {
    value ^= 1;
    bits &= bits - 1;
  }
  return value;
};
const mask = (qubits: readonly number[]) => qubits.reduce((bits, qubit) => bits | (1 << qubit), 0);
const basisErrors = (error: Pauli, basis: Basis) => basis === "X" ? error.z : error.x;

function noisyPauli(gate: Gate, index: number): Pauli {
  const control = index & 3;
  const target = index >> 2;
  return {
    x: ((control & 1) * gate.control) | ((target & 1) * gate.target),
    z: ((control >> 1) * gate.control) | ((target >> 1) * gate.target),
  };
}

function randomStream(seed: number) {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

function measureRound(circuit: CheckCircuit[], ancilla: number, error: Pauli,
  sampledFault: (check: number, gate?: number) => Pauli | boolean | undefined) {
  let syndrome = 0;
  for (const [index, check] of circuit.entries()) {
    for (const [gateIndex, { control, target }] of check.gates.entries()) {
      if (error.x & control) error.x ^= target;
      if (error.z & target) error.z ^= control;
      const fault = sampledFault(index, gateIndex);
      if (fault && typeof fault !== "boolean") {
        error.x ^= fault.x;
        error.z ^= fault.z;
      }
    }
    const raw = Number(Boolean(basisErrors(error, check.basis) & ancilla));
    syndrome |= (raw ^ Number(sampledFault(index) === true)) << index;
    error.x &= ~ancilla;
    error.z &= ~ancilla;
  }
  return syndrome;
}

function perfectSyndrome(circuit: CheckCircuit[], error: Pauli) {
  return circuit.reduce((bits, check, index) =>
    bits | (parity(basisErrors(error, check.basis) & check.support) << index), 0);
}

const marker = (round: number, bits: number) => bits ? `${round}:${bits}` : "";
const signature = (markers: string[]) => markers.filter(Boolean).join(",");

function singleFaultDecoder(circuit: CheckCircuit[], ancilla: number, logical: number, settings: MemorySettings) {
  const candidates = new Map<string, [number, number]>();
  const { gateError, readoutError, rounds, basis } = settings;
  const readoutWeight = readoutError / (1 - readoutError);
  const gateWeight = gateError / (15 * (1 - gateError));
  function add(fault: Fault, weight: number) {
    const error = { x: 0, z: 0 };
    const first = measureRound(circuit, ancilla, error, (check, gate) =>
      check === fault.check && gate === fault.gate ? fault.pauli ?? true : undefined);
    const next = first ^ perfectSyndrome(circuit, error);
    if (!(first || next)) return;
    const flip = parity(basisErrors(error, basis) & logical);
    for (let round = 0; round < rounds; round++) {
      const key = signature([marker(round, first), marker(round + 1, next)]);
      const votes = candidates.get(key) ?? [0, 0];
      votes[flip] += weight;
      candidates.set(key, votes);
    }
  }
  for (const [check, item] of circuit.entries()) {
    if (readoutWeight) add({ check }, readoutWeight);
    if (gateWeight) {
      for (const [gate, part] of item.gates.entries()) {
        for (let pauli = 1; pauli < 16; pauli++) {
          add({ check, gate, pauli: noisyPauli(part, pauli) }, gateWeight);
        }
      }
    }
  }
  return candidates;
}

export function simulateMemory(code: MemoryCode, settings: MemorySettings): MemoryResult {
  const { qubits, checks } = code;
  const { basis, rounds, shots, seed, gateError, readoutError } = settings;
  const probability = (value: number) => Number.isFinite(value) && value >= 0 && value <= 0.5;
  if (!Number.isInteger(rounds) || rounds < 1 || rounds > 32 || !Number.isInteger(shots) || shots < 1 || shots > 2048 ||
      !Number.isInteger(seed) || seed < 0 || seed > 0xffffffff || !probability(gateError) || !probability(readoutError)) {
    throw new Error("Use 1–32 rounds, 1–2048 shots, a 32-bit seed, and error rates from 0% to 50%.");
  }
  const ancilla = 1 << qubits;
  const circuit = checks.map(check => ({
    basis: check.basis,
    support: mask(check.support),
    gates: check.support.map(qubit => check.basis === "X"
      ? { control: ancilla, target: 1 << qubit }
      : { control: 1 << qubit, target: ancilla }),
  }));
  const logical = mask(code.logical[basis]);
  const random = randomStream(seed);
  const decoder = singleFaultDecoder(circuit, ancilla, logical, settings);
  const result: MemoryResult = {
    counts: Array.from({ length: rounds + 1 }, () => checks.map(() => 0)),
    firstShot: [],
    logicalErrors: 0,
    decodedErrors: 0,
    unmatched: 0,
  };

  for (let shot = 0; shot < shots; shot++) {
    const error = { x: 0, z: 0 };
    const fired: string[] = [];
    let previous = 0;
    for (let round = 0; round <= rounds; round++) {
      const syndrome = round === rounds ? perfectSyndrome(circuit, error) : measureRound(circuit, ancilla, error,
        (check, gate) => {
          if (gate === undefined) return random() < readoutError;
          if (random() >= gateError) return;
          return noisyPauli(circuit[check].gates[gate], 1 + Math.floor(random() * 15));
        });
      const detectors = previous ^ syndrome;
      previous = syndrome;
      fired.push(marker(round, detectors));
      const events = [];
      for (const check of checks.keys()) {
        if (!(detectors & (1 << check))) continue;
        result.counts[round][check]++;
        events.push(check);
      }
      if (shot === 0) result.firstShot.push({ round, syndrome, detectors, events });
    }
    const key = signature(fired);
    const observed = parity(basisErrors(error, basis) & logical);
    const vote = decoder.get(key);
    const predicted = Number(Boolean(vote && vote[1] > vote[0]));
    if (key && !vote) result.unmatched++;
    result.logicalErrors += observed;
    result.decodedErrors += observed ^ predicted;
  }
  return result;
}
