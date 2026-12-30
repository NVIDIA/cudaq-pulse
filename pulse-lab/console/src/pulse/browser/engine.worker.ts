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
  source: string;
  points: unknown[];
  shots?: number;
  point_offset?: number;
  options?: PopulationProjection & {
    max_duration_cycles?: number;
    qudit_spectra?: number[];
    shared_drive_lines?: OutputGroup[];
    shared_readout_lines?: OutputGroup[];
  };
}
interface PointResponse {
  schedule?: { duration_cycles?: number; motion_events?: unknown[] };
  populations?: number[];
  metrics?: Record<string, unknown>;
  diagnostics?: Array<{ message: string }>;
  artifacts?: Record<string, string>;
}
interface JobResponse extends PointResponse {
  ok: boolean;
  cpu_qudit_spectra?: boolean;
  results?: PointResponse[];
  error?: string;
}

let engine: ReturnType<typeof openPulseRuntime> | undefined;
let supportsSpectra: boolean | undefined;

function callRuntime(runtime: EmscriptenModule, request: JobRequest | { action: "capabilities" }): JobResponse {
  const address = runtime.ccall("pulse_engine_run_json", "number", ["string"], [JSON.stringify(request)]);
  if (!address) throw new Error("The Pulse runtime returned no result.");
  try {
    return JSON.parse(runtime.UTF8ToString(address));
  } finally {
    runtime.ccall("pulse_engine_free_json", null, ["number"], [address]);
  }
}

function checkDuration(response: JobResponse, maximum: number, offset: number) {
  for (const [index, point] of (response.results ?? [response]).entries()) {
    const cycles = point.schedule?.duration_cycles;
    if (typeof cycles !== "number" || !Number.isSafeInteger(cycles) || cycles < 0) {
      throw new Error("The compiled program has no fixed duration to check against max_duration_cycles.");
    }
    if (cycles > maximum) {
      throw new Error(`Point ${offset + index + 1} takes ${cycles} cycles, more than max_duration_cycles=${maximum}.`);
    }
  }
}

async function execute(runtime: EmscriptenModule, request: JobRequest, base: string): Promise<JobResponse> {
  if (request.action === "run" && (request.options?.qudit_spectra?.length ||
    /\bpulse\.qudit_spectra"?\s*=/.test(request.source))) {
    supportsSpectra ??= callRuntime(runtime, { action: "capabilities" }).cpu_qudit_spectra === true;
    if (!supportsSpectra) {
      throw new Error("Simulating imported spectra requires a spectral CPU engine. Open this experiment in a Lab host with CUDA-Q Pulse C ABI 0.59 or later.");
    }
  }
  const maximum = request.options?.max_duration_cycles;
  if (maximum !== undefined && (!Number.isSafeInteger(maximum) || maximum < 1)) {
    throw new Error("max_duration_cycles must be a positive integer.");
  }
  const offset = request.point_offset ?? 0;
  if (maximum !== undefined && request.action === "run") {
    // The C engine accepts one point per compile request.
    for (const [index, point] of request.points.entries()) {
      const checked = callRuntime(runtime, {
        ...request, action: "compile", points: [point], point_offset: offset + index,
      });
      if (!checked.ok) return checked;
      checkDuration(checked, maximum, offset + index);
    }
  }
  const response = callRuntime(runtime, request);
  if (maximum !== undefined && request.action === "compile" && response.ok) {
    checkDuration(response, maximum, offset);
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
