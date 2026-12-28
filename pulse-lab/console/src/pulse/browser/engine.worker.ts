// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { SharedLineMembers } from "./electronics";
import { exchangeElectronics } from "./electronicsRuntime";
import { carrierPopulation, type PopulationProjection } from "./populationProjection";

type OutputGroup = SharedLineMembers & { owner: number };

interface EmscriptenModule {
  ccall: (name: string, result: "number" | null, argumentTypes: string[], args: Array<string | number>) => number;
  UTF8ToString: (address: number) => string;
}

interface EngineModule {
  default: (options: { locateFile: (filename: string) => string }) => Promise<EmscriptenModule>;
}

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

let engine: Promise<EmscriptenModule> | undefined;

async function openEngine(base: string) {
  const entry = new URL("engine/pulse_engine.mjs", base);
  const module = await import(/* @vite-ignore */ entry.href) as EngineModule;
  return module.default({ locateFile: filename => new URL(filename, entry).href });
}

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
    for (const point of response.results ?? [response]) {
      const artifacts = point.artifacts;
      if (!artifacts?.controller) continue;
      const program = JSON.parse(artifacts.controller) as Record<string, unknown>;
      const owner = program.controller ?? 0;
      const groupsFor = (groups: OutputGroup[] = []) => groups.filter(group => group.owner === owner)
        .map(({ qudits, max_concurrent_tones }) => ({ qudits, max_concurrent_tones }));
      const driveLines = groupsFor(drives);
      const readoutLines = groupsFor(readouts);
      if (driveLines.length || readoutLines.length) {
        artifacts.controller = JSON.stringify(await exchangeElectronics(base, "decorate", {
          program, drive_lines: driveLines, readout_lines: readoutLines,
        }));
      }
    }
  }
  return response;
}

self.onmessage = async (message: MessageEvent<{ base: string; request: JobRequest }>) => {
  try {
    const { base, request } = message.data;
    engine ??= openEngine(base);
    const runtime = await engine;
    const batchSize = 8;
    if (request.points.length <= batchSize) {
      self.postMessage(await execute(runtime, request, base));
      return;
    }
    const results: NonNullable<JobResponse["results"]> = [];
    for (let start = 0; start < request.points.length; start += batchSize) {
      const points = request.points.slice(start, start + batchSize);
      const part = await execute(runtime, { ...request, points, point_offset: (request.point_offset ?? 0) + start }, base);
      if (!part.ok) { self.postMessage(part); return; }
      if (part.results?.length !== points.length) throw new Error("The Pulse runtime returned an incomplete sweep.");
      results.push(...part.results);
      self.postMessage({ progress: results.length });
    }
    self.postMessage({ ok: true, results });
  } catch (reason) {
    self.postMessage({ ok: false, error: reason instanceof Error ? reason.message : String(reason) });
  }
};
