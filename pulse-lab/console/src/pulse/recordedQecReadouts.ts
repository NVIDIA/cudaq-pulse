// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { record, scalar } from "../components/controller/recordedTypes";
import { readWorkspaceMemoryCode } from "./workspaceMemoryCode";

const index = (value: unknown): value is number => typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
const binary = (value: unknown): value is 0 | 1 => value === 0 || value === 1;

type ReadoutIdentity = { readout: number; qudit: number; iteration: number[] };
export type RecordedQecMeasurement = { identity: ReadoutIdentity; column: number; start: number; end: number };

function measurementIdentity(value: unknown, label: string): ReadoutIdentity {
  const { readout, qudit, iteration } = record(value);
  if (!index(readout) || !index(qudit) || !Array.isArray(iteration) || !iteration.every(index)) {
    throw new Error(`${label} needs a readout, qudit, and zero-based iteration list.`);
  }
  return { readout, qudit, iteration };
}

const measurementKey = ({ readout, qudit, iteration }: ReadoutIdentity) => JSON.stringify([readout, qudit, iteration]);

export function recordedQecMeasurements(value: unknown): RecordedQecMeasurement[] {
  if (!Array.isArray(value)) throw new Error("The shot artifact has no measurement identities.");
  const seen = new Set<string>();
  return value.map((value, column) => {
    const measurement = record(value);
    const label = `Recorded measurement ${column + 1}`;
    const identity = measurementIdentity(measurement, label);
    const key = measurementKey(identity);
    const start = scalar(measurement.start_ns);
    const end = scalar(measurement.end_ns);
    if (start === undefined || end === undefined || end < start || seen.has(key)) {
      throw new Error(`${label} needs a unique readout identity and a valid acquisition window.`);
    }
    seen.add(key);
    return { identity, column, start, end };
  });
}

export function resolveQecRounds(mapping: unknown, measurements: RecordedQecMeasurement[]) {
  const config = record(mapping);
  if (config.version !== 1 || config.code === undefined || !Array.isArray(config.rounds) || config.rounds.length < 2) {
    throw new Error("Provide version 1, a memory code, and at least two mapped readout rounds.");
  }
  const code = readWorkspaceMemoryCode(JSON.stringify(config.code));
  const byIdentity = new Map(measurements.map(measurement => [measurementKey(measurement.identity), measurement]));
  const used = new Set<number>();
  const previousEnds = new Map<string, number>();
  const rounds = config.rounds.map((value, roundIndex) => {
    const round = record(value);
    const label = `Round ${roundIndex + 1}`;
    if (Object.keys(round).length !== code.checks.length ||
      code.checks.some(check => !Object.prototype.hasOwnProperty.call(round, check.id))) {
      throw new Error(`${label} must map each configured check exactly once.`);
    }
    return code.checks.map(check => {
      const identity = measurementIdentity(round[check.id], `${label}, ${check.id}`);
      const measurement = byIdentity.get(measurementKey(identity));
      if (!measurement) throw new Error(`${label}, ${check.id} does not match a recorded measurement.`);
      if (used.has(measurement.column)) throw new Error(`${label}, ${check.id} reuses a mapped measurement.`);
      const previousEnd = previousEnds.get(check.id);
      if (previousEnd !== undefined && measurement.start < previousEnd) {
        throw new Error(`${label}, ${check.id} overlaps or precedes its previous acquisition window.`);
      }
      used.add(measurement.column);
      previousEnds.set(check.id, measurement.end);
      return measurement.column;
    });
  });
  return { code, rounds };
}

export function recordedQecShotData(text: string, pointMeasurements?: unknown) {
  const payload: unknown = JSON.parse(text);
  return Array.isArray(payload) ? { measurements: pointMeasurements, records: payload } : record(payload);
}

export function analyzeQecReadouts(mapping: unknown, text: string, pointMeasurements?: unknown) {
  const payload = recordedQecShotData(text, pointMeasurements);
  if (!Array.isArray(payload.records) || !payload.records.length) {
    throw new Error("This point needs a shot artifact with measurement identities and recorded outcomes.");
  }
  const measurements = recordedQecMeasurements(payload.measurements);
  const { code, rounds } = resolveQecRounds(mapping, measurements);
  const changeCounts = rounds.slice(1).map(() => code.checks.map(() => 0));
  const columns = rounds.flat();
  const width = measurements.length;
  let completeShots = 0;
  payload.records.forEach((value, shot) => {
    if (!Array.isArray(value) || value.length !== width ||
        columns.some(column => !Number.isSafeInteger(value[column]) || value[column] < -1)) {
      throw new Error(`Recorded shot ${shot + 1} does not match the measurement columns.`);
    }
    if (columns.every(column => binary(value[column]))) {
      completeShots++;
      changeCounts.forEach((counts, transition) => {
        counts.forEach((_, check) => {
          if (value[rounds[transition][check]] !== value[rounds[transition + 1][check]]) counts[check]++;
        });
      });
    }
  });
  return { code, rounds, changeCounts, records: payload.records as number[][], completeShots };
}

export function recordedReadoutChange(previous: number, current: number) {
  return binary(previous) && binary(current) ? previous ^ current : undefined;
}
