// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { SharedLineMembers } from "./electronics";
import { exchangeElectronics } from "./electronicsRuntime";
import { buildPackedMlir, openPulseRuntime, type PackedMlirInput } from "./buildPackedMlir";
import { carrierPopulation, type PopulationProjection } from "./populationProjection";

type OutputGroup = SharedLineMembers & { owner: number };

type EmscriptenModule = Awaited<ReturnType<typeof openPulseRuntime>>["runtime"];

interface JobRequest {
  action: string;
  points: unknown[];
  shots?: number;
  point_offset?: number;
  options?: PopulationProjection & { shared_drive_lines?: OutputGroup[]; shared_readout_lines?: OutputGroup[] };
}
interface PointResponse {
  schedule?: { motion_events?: unknown[] };
  populations?: number[];
  metrics?: Record<string, unknown>;
  diagnostics?: Array<{ message: string }>;
  artifacts?: Record<string, string>;
}
interface JobResponse extends PointResponse {
  ok: boolean;
  results?: PointResponse[];
  error?: string;
}

let engine: ReturnType<typeof openPulseRuntime> | undefined;

async function execute(runtime: EmscriptenModule, request: JobRequest, base: string): Promise<JobResponse> {
  const address = runtime.ccall("pulse_engine_run_json", "number", ["string"], [JSON.stringify(request)]);
  if (!address) throw new Error("The Pulse runtime returned no result.");
  let response: JobResponse;
  try {
    response = JSON.parse(runtime.UTF8ToString(address));
  } finally {
    runtime.ccall("pulse_engine_free_json", null, ["number"], [address]);
  }
  // Older engines can schedule moves but do not guard their stationary
  // simulator. New engines report motion_events even when no move executes.
  if (request.action === "run" && response.results?.some(point =>
    !Array.isArray(point.schedule?.motion_events) &&
      point.diagnostics?.some(item => item.message === "format /1 does not carry qudit moves"))) {
    return { ok: false, error: "Browser simulation cannot evolve qudit motion. Inspect scheduled MLIR in Compile or use a motion-capable host integration." };
  }
  const options = request.options;
  if (response.ok && request.action === "run" && options?.population_qudit !== undefined) {
    for (const point of response.results ?? [response]) {
      point.metrics = { ...point.metrics, population: carrierPopulation(point.populations, options) };
    }
  }
  const { shared_drive_lines: drives, shared_readout_lines: readouts } = request.options ?? {};
  if (response.ok && (drives?.length || readouts?.length)) {
    const groupByOwner = (groups: OutputGroup[] = []) => {
      const map = new Map<unknown, SharedLineMembers[]>();
      for (const group of groups) {
        let list = map.get(group.owner);
        if (!list) { list = []; map.set(group.owner, list); }
        list.push({ qudits: group.qudits, max_concurrent_tones: group.max_concurrent_tones });
      }
      return map;
    };
    const driveMap = groupByOwner(drives);
    const readoutMap = groupByOwner(readouts);
    const points = response.results ?? [response];
    for (let i = 0; i < points.length; i++) {
      const artifacts = points[i].artifacts;
      if (!artifacts?.controller) continue;
      const program = JSON.parse(artifacts.controller) as Record<string, unknown>;
      const owner = program.controller ?? 0;
      const driveLines = driveMap.get(owner) ?? [];
      const readoutLines = readoutMap.get(owner) ?? [];
      if (driveLines.length || readoutLines.length) {
        artifacts.controller = JSON.stringify(await exchangeElectronics(base, "decorate", {
          program, drive_lines: driveLines, readout_lines: readoutLines,
        }));
      }
    }
  }
  return response;
}

self.onmessage = async ({ data }: MessageEvent<{ base: string } & (
  { request: JobRequest } | { packed: PackedMlirInput } | { warm: true }
)>) => {
  try {
    const { base } = data;
    engine ??= openPulseRuntime(base);
    const { runtime, memory } = await engine;
    if ("warm" in data) {
      self.postMessage({ ok: true });
      return;
    }
    if ("packed" in data) {
      self.postMessage({ ok: true, mlir: buildPackedMlir(runtime, memory, data.packed) });
      return;
    }
    const { request } = data;
    const batchSize = 8;
    if (request.points.length <= batchSize) {
      self.postMessage(await execute(runtime, request, base));
      return;
    }
    const results: NonNullable<JobResponse["results"]> = [];
    const baseOffset = request.point_offset ?? 0;
    const batchRequest: JobRequest = { ...request, points: [], point_offset: baseOffset };
    for (let start = 0; start < request.points.length; start += batchSize) {
      const points = request.points.slice(start, start + batchSize);
      batchRequest.points = points;
      batchRequest.point_offset = baseOffset + start;
      const part = await execute(runtime, batchRequest, base);
      if (!part.ok) { self.postMessage(part); return; }
      if (part.results?.length !== points.length) throw new Error("The Pulse runtime returned an incomplete sweep.");
      for (let i = 0; i < part.results.length; i++) results.push(part.results[i]);
      self.postMessage({ progress: results.length });
    }
    self.postMessage({ ok: true, results });
  } catch (reason) {
    self.postMessage({ ok: false, error: reason instanceof Error ? reason.message : String(reason) });
  }
};
