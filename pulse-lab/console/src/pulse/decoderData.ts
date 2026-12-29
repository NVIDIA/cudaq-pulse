// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { getArtifacts, record, scalar, type RecordedRun } from "../components/controller/recordedTypes";

export interface DecoderCall {
  name: string;
  inTime?: boolean;
  startNs?: number;
  latencyNs?: number;
  deadlineNs?: number;
  branchIndex?: number;
  branchProbability?: number;
  inputs?: unknown;
  answer?: unknown;
}

function text(value: unknown) {
  return typeof value === "string" && value.trim() ? value : undefined;
}

function nanoseconds(value: unknown) {
  const number = scalar(value);
  return number !== undefined && number >= 0 ? number : undefined;
}

export function isDecoderArtifact(name: string) {
  return /(?:^|[_.:/-])(?:qec|decode|decoder)[_.-](?:diagnostics|telemetry|health)(?:\.json)?$/i.test(name);
}

export function decoderEvidencePoint(run?: RecordedRun) {
  if (typeof run?.decoder_point === "number" && Number.isSafeInteger(run.decoder_point) && run.decoder_point >= 0) {
    return run.decoder_point;
  }
  const points = run?.results ?? [];
  return points.find(point => getArtifacts(point.artifacts).some(isDecoderArtifact))?.index
    ?? (getArtifacts(run?.artifacts).some(isDecoderArtifact) ? points[0]?.index : undefined)
    ?? points.find(point => decoderMetrics(point.metrics).length > 0)?.index;
}

export function hasDecoderEvidence(run: RecordedRun) {
  return decoderEvidencePoint(run) !== undefined || getArtifacts(run.artifacts).some(isDecoderArtifact);
}

function namedDecoder(name: string) {
  const functionName = name.split(/[.:/]+/).pop() ?? "";
  const normalized = functionName.replace(/([a-z0-9])([A-Z])/g, "$1_$2").toLowerCase();
  if (/^(?:reset|setup|configure|create|initialize|init|finalize|get_decoder)(?:_|$)/.test(normalized)) return false;
  return /(?:^|_)(?:get_corrections?|decode|decoder|decoding)(?:_|$)/.test(normalized);
}

export function hasConfiguredDecoder(options: unknown) {
  return Object.keys(record(record(options).classical_handlers)).some(namedDecoder);
}

function callFromRecord(value: unknown, name: string): DecoderCall {
  const call = record(value);
  const startNs = scalar(call.start_ns);
  const endNs = scalar(call.end_ns);
  return {
    name, startNs,
    inTime: typeof call.in_time === "boolean" ? call.in_time : undefined,
    latencyNs: nanoseconds(call.latency_ns) ??
      (startNs !== undefined && endNs !== undefined ? nanoseconds(endNs - startNs) : undefined),
    deadlineNs: scalar(call.deadline_ns),
    inputs: call.inputs ?? call.syndrome,
    answer: call.answer ?? call.correction,
  };
}

export function decoderBranchCalls(branches: unknown): DecoderCall[] {
  if (!Array.isArray(branches)) return [];
  return branches.flatMap((row, branchIndex) => {
    const branch = record(row);
    if (!Array.isArray(branch.calls)) return [];
    const branchProbability = scalar(branch.probability);
    return branch.calls.flatMap(value => {
      const call = record(value);
      const name = text(call.function);
      return name && namedDecoder(name) ? [{ ...callFromRecord(call, name), branchIndex, branchProbability }] : [];
    });
  });
}

export function decoderMetrics(metrics: unknown, fromDiagnostics = false): Array<[string, number]> {
  return Object.entries(record(metrics)).flatMap(([name, value]) => {
    const numeric = scalar(value);
    const decoderMetric = /(?:^|[_.:/-])(?:qec|decode|decoder)[_.-]|^logical_(?:error|failure)_rate$/i.test(name);
    return numeric !== undefined && (fromDiagnostics || decoderMetric) ? [[name, numeric]] : [];
  });
}

export function decoderDiagnostics(raw: string) {
  const data = record(JSON.parse(raw));
  if (data.version !== 1) throw new Error("Decoder telemetry needs schema version 1.");
  const decoder = text(data.decoder);
  const calls = Array.isArray(data.calls) ? data.calls.flatMap(value => {
    const call = record(value);
    const name = text(call.function) ?? decoder;
    return name ? [callFromRecord(call, name)] : [];
  }) : [];
  return { decoder, status: text(data.status), metrics: decoderMetrics(data.metrics, true), calls };
}

export function decoderSummary(calls: DecoderCall[]) {
  let onTime = 0;
  let late = 0;
  const latencies = [];
  for (const call of calls) {
    if (call.inTime === true) onTime++;
    if (call.inTime === false) late++;
    if (call.latencyNs !== undefined) latencies.push(call.latencyNs);
  }
  latencies.sort((left, right) => left - right);
  const center = Math.floor(latencies.length / 2);
  const median = latencies.length === 0 ? undefined : latencies.length % 2 ? latencies[center] :
    latencies[center - 1] + (latencies[center] - latencies[center - 1]) / 2;
  return { onTime, late, unknown: calls.length - onTime - late, latencyCount: latencies.length, median };
}
