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
  bits ^= bits >>> 16;
  bits ^= bits >>> 8;
  bits ^= bits >>> 4;
  bits ^= bits >>> 2;
  bits ^= bits >>> 1;
  return bits & 1;
};
const mask = (qubits: readonly number[]) => {
  let bits = 0;
  for (let i = 0; i < qubits.length; i++) bits |= 1 << qubits[i];
  return bits;
};
const basisErrors = (error: Pauli, basis: Basis) => basis === "X" ? error.z : error.x;

function noisyPauli(gate: Gate, index: number): Pauli {
  const control = index & 3;
  const target = index >> 2;
  return {
    x: ((control & 1) * gate.control) | ((target & 1) * gate.target),
    z: ((control >> 1) * gate.control) | ((target >> 1) * gate.target),
  };
}

function measureRoundFault(circuit: CheckCircuit[], ancilla: number, error: Pauli, fault: Fault) {
  let syndrome = 0;
  for (let index = 0; index < circuit.length; index++) {
    const check = circuit[index];
    const gates = check.gates;
    for (let gateIndex = 0; gateIndex < gates.length; gateIndex++) {
      const { control, target } = gates[gateIndex];
      if (error.x & control) error.x ^= target;
      if (error.z & target) error.z ^= control;
      if (index === fault.check && gateIndex === fault.gate && fault.pauli) {
        error.x ^= fault.pauli.x;
        error.z ^= fault.pauli.z;
      }
    }
    const raw = (basisErrors(error, check.basis) & ancilla) ? 1 : 0;
    const flipped = index === fault.check && fault.gate === undefined ? 1 : 0;
    syndrome |= (raw ^ flipped) << index;
    error.x &= ~ancilla;
    error.z &= ~ancilla;
  }
  return syndrome;
}

function perfectSyndrome(circuit: CheckCircuit[], ex: number, ez: number) {
  let bits = 0;
  for (let index = 0; index < circuit.length; index++) {
    const check = circuit[index];
    const err = check.basis === "X" ? ez : ex;
    bits |= parity(err & check.support) << index;
  }
  return bits;
}

const appendMarker = (current: string, round: number, bits: number) =>
  bits ? (current ? `${current},${round}:${bits}` : `${round}:${bits}`) : current;

function singleFaultDecoder(circuit: CheckCircuit[], ancilla: number, logical: number, settings: MemorySettings) {
  const candidates = new Map<string, [number, number]>();
  const { gateError, readoutError, rounds, basis } = settings;
  const readoutWeight = readoutError / (1 - readoutError);
  const gateWeight = gateError / (15 * (1 - gateError));
  const checkIsX = basis === "X";
  function add(fault: Fault, weight: number) {
    const error = { x: 0, z: 0 };
    const first = measureRoundFault(circuit, ancilla, error, fault);
    const next = first ^ perfectSyndrome(circuit, error.x, error.z);
    if (!(first || next)) return;
    const flip = parity((checkIsX ? error.z : error.x) & logical);
    for (let round = 0; round < rounds; round++) {
      const key = first ? (next ? `${round}:${first},${round + 1}:${next}` : `${round}:${first}`) : `${round + 1}:${next}`;
      let votes = candidates.get(key);
      if (!votes) {
        votes = [0, 0];
        candidates.set(key, votes);
      }
      votes[flip] += weight;
    }
  }
  for (let check = 0; check < circuit.length; check++) {
    const item = circuit[check];
    if (readoutWeight) add({ check }, readoutWeight);
    if (gateWeight) {
      for (let gate = 0; gate < item.gates.length; gate++) {
        const part = item.gates[gate];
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
  const notAncilla = ~ancilla;
  const checkCount = checks.length;
  const circuit: CheckCircuit[] = checks.map(check => ({
    basis: check.basis,
    support: mask(check.support),
    gates: check.support.map(qubit => check.basis === "X"
      ? { control: ancilla, target: 1 << qubit }
      : { control: 1 << qubit, target: ancilla }),
  }));
  const logical = mask(code.logical[basis]);
  let rngState = seed >>> 0;
  const random = () => {
    rngState = (Math.imul(rngState, 1664525) + 1013904223) >>> 0;
    return rngState / 0x100000000;
  };
  const decoder = singleFaultDecoder(circuit, ancilla, logical, settings);
  const flatCounts = new Int32Array((rounds + 1) * checkCount);
  const firstShot: Boundary[] = [];
  let logicalErrors = 0;
  let decodedErrors = 0;
  let unmatched = 0;
  const logicalIsX = basis === "X";

  for (let shot = 0; shot < shots; shot++) {
    let errorX = 0;
    let errorZ = 0;
    let key = "";
    let previous = 0;
    const isFirst = shot === 0;
    for (let round = 0; round <= rounds; round++) {
      let syndrome = 0;
      if (round === rounds) {
        syndrome = perfectSyndrome(circuit, errorX, errorZ);
      } else {
        for (let ci = 0; ci < checkCount; ci++) {
          const check = circuit[ci];
          const gates = check.gates;
          for (let gi = 0; gi < gates.length; gi++) {
            const gate = gates[gi];
            const control = gate.control;
            const target = gate.target;
            if (errorX & control) errorX ^= target;
            if (errorZ & target) errorZ ^= control;
            if (random() < gateError) {
              const pauli = 1 + ((random() * 15) | 0);
              const ctrlP = pauli & 3;
              const targP = pauli >> 2;
              if (ctrlP & 1) errorX ^= control;
              if (targP & 1) errorX ^= target;
              if (ctrlP & 2) errorZ ^= control;
              if (targP & 2) errorZ ^= target;
            }
          }
          const raw = ((check.basis === "X" ? errorZ : errorX) & ancilla) ? 1 : 0;
          const flip = random() < readoutError ? 1 : 0;
          syndrome |= (raw ^ flip) << ci;
          errorX &= notAncilla;
          errorZ &= notAncilla;
        }
      }
      const detectors = previous ^ syndrome;
      previous = syndrome;
      key = appendMarker(key, round, detectors);
      if (detectors) {
        const rowOffset = round * checkCount;
        if (isFirst) {
          const events: number[] = [];
          for (let check = 0; check < checkCount; check++) {
            if (detectors & (1 << check)) {
              flatCounts[rowOffset + check]++;
              events.push(check);
            }
          }
          firstShot.push({ round, syndrome, detectors, events });
        } else {
          for (let check = 0; check < checkCount; check++) {
            if (detectors & (1 << check)) flatCounts[rowOffset + check]++;
          }
        }
      } else if (isFirst) {
        firstShot.push({ round, syndrome, detectors, events: [] });
      }
    }
    const observed = parity((logicalIsX ? errorZ : errorX) & logical);
    const vote = key ? decoder.get(key) : undefined;
    const predicted = vote && vote[1] > vote[0] ? 1 : 0;
    if (key && !vote) unmatched++;
    logicalErrors += observed;
    decodedErrors += observed ^ predicted;
  }
  const counts: number[][] = new Array(rounds + 1);
  for (let round = 0; round <= rounds; round++) {
    const rowOffset = round * checkCount;
    const row: number[] = new Array(checkCount);
    for (let check = 0; check < checkCount; check++) row[check] = flatCounts[rowOffset + check];
    counts[round] = row;
  }
  return { counts, firstShot, logicalErrors, decodedErrors, unmatched };
}
