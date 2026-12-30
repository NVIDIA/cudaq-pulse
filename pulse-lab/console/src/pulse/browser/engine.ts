// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { PackedMlirInput } from "./buildPackedMlir";

export interface EngineRequest {
  action: "compile" | "run";
  source: string;
  entry: string;
  target?: string;
  shots?: number;
  point_offset?: number;
  options: Record<string, unknown>;
  points: Array<Record<string, unknown>>;
}

export interface EnginePoint {
  point?: Record<string, unknown>;
  metrics?: Record<string, unknown>;
  schedule?: Record<string, unknown>;
  artifacts?: Record<string, string>;
}

interface EngineResponse extends EnginePoint {
  ok: boolean;
  error?: string | { message?: string };
  message?: string;
  results?: EnginePoint[];
  mlir?: string;
}

type EngineJob = { request: EngineRequest } | { packed: PackedMlirInput } | { warm: true };
const runtimeBase = () => new URL(import.meta.env.BASE_URL, location.href).href;
const workerIdleMs = 30_000;
const parallelMinimumPoints = 128;
// Each worker uses batches of eight. Split only at the same boundaries so
// point offsets, sampling seeds, and per-batch artifact budgets agree.
const workerBatchSize = 8;
let idleWorker: { base: string; worker: Worker; timer: ReturnType<typeof setTimeout> } | undefined;
let extraSweepWorkerInUse = false;

function takeWorker(base: string) {
  if (idleWorker) {
    const idle = idleWorker;
    idleWorker = undefined;
    clearTimeout(idle.timer);
    if (idle.base === base) return idle.worker;
    idle.worker.terminate();
  }
  return new Worker(new URL("./engine.worker.ts", import.meta.url), { type: "module" });
}

function keepWorker(base: string, worker: Worker) {
  // Keep at most one idle instance and give each active request its own worker.
  if (idleWorker) {
    worker.terminate();
    return;
  }
  function expire() {
    if (idleWorker?.worker !== worker) return;
    clearTimeout(idleWorker.timer);
    idleWorker = undefined;
    worker.terminate();
  }
  worker.onerror = expire;
  worker.onmessageerror = expire;
  idleWorker = { base, worker, timer: setTimeout(expire, workerIdleMs) };
}

async function runJob<T>(
  job: EngineJob,
  signal: AbortSignal,
  read: (response: EngineResponse) => T,
  progress?: (completed: number) => void,
  release = keepWorker,
): Promise<T> {
  if (signal.aborted) throw signal.reason;
  return new Promise((resolve, reject) => {
    const base = runtimeBase();
    const worker = takeWorker(base);
    function close() {
      signal.removeEventListener("abort", abort);
      worker.onmessage = null;
      worker.onerror = null;
      worker.onmessageerror = null;
    }
    function fail(reason: unknown) {
      close();
      worker.terminate();
      reject(reason);
    }
    function abort() { fail(signal.reason); }
    signal.addEventListener("abort", abort, { once: true });
    worker.onmessage = ({ data }: MessageEvent<EngineResponse | { progress: number }>) => {
      if (data && "progress" in data) {
        try { progress?.(data.progress); } catch (reason) { fail(reason); }
        return;
      }
      if (!data?.ok) {
        const reason = typeof data?.error === "string" ? data.error : data?.error?.message;
        fail(new Error(reason || data?.message || "The Pulse WebAssembly runtime failed."));
      } else {
        try {
          const result = read(data);
          close();
          release(base, worker);
          resolve(result);
        } catch (reason) {
          fail(reason);
        }
      }
    };
    worker.onerror = event => fail(new Error(event.message || "The Pulse WebAssembly worker could not start."));
    worker.onmessageerror = () => fail(new Error("The Pulse WebAssembly worker returned an unreadable result."));
    try {
      worker.postMessage({ base, ...job });
    } catch (reason) {
      fail(reason);
    }
  });
}

function canParallelize(request: EngineRequest) {
  if (extraSweepWorkerInUse || request.action !== "run" || request.points.length < parallelMinimumPoints) return false;
  const offset = request.point_offset ?? 0;
  if (!Number.isSafeInteger(offset) || offset < 0 || offset + request.points.length > 10_000) return false;
  const { hardwareConcurrency, deviceMemory } = navigator as Navigator & { deviceMemory?: number };
  return deviceMemory === undefined ? hardwareConcurrency >= 8 : hardwareConcurrency >= 4 && deviceMemory >= 4;
}

async function runParallelSweep(request: EngineRequest, signal: AbortSignal, progress?: (completed: number) => void) {
  signal.throwIfAborted();
  const controller = new AbortController();
  const abort = () => controller.abort(signal.reason);
  const retained: { base: string; worker: Worker }[] = [];
  const retain = (base: string, worker: Worker) => { retained.push({ base, worker }); };
  const midpoint = Math.ceil(request.points.length / (2 * workerBatchSize)) * workerBatchSize;
  const offset = request.point_offset ?? 0;
  const counts = [0, 0];

  function runPart(start: number, end: number, part: number) {
    const points = request.points.slice(start, end);
    function update(count: number) {
      if (!Number.isSafeInteger(count) || count <= counts[part] || count > points.length) return;
      counts[part] = count;
      progress?.(counts[0] + counts[1]);
    }
    return runJob({ request: { ...request, points, point_offset: offset + start } }, controller.signal, data => {
      if (data.results?.length !== points.length) throw new Error("The Pulse runtime returned an incomplete sweep.");
      return data.results;
    }, update, retain).then(results => {
      if (!controller.signal.aborted) update(points.length);
      return results;
    });
  }

  extraSweepWorkerInUse = true;
  signal.addEventListener("abort", abort, { once: true });
  try {
    const [first, second] = await Promise.all([runPart(0, midpoint, 0), runPart(midpoint, request.points.length, 1)]);
    signal.throwIfAborted();
    for (const { base, worker } of retained) keepWorker(base, worker);
    return first.concat(second);
  } catch (reason) {
    controller.abort(reason);
    for (const { worker } of retained) worker.terminate();
    throw reason;
  } finally {
    signal.removeEventListener("abort", abort);
    extraSweepWorkerInUse = false;
  }
}

export function runEngine(request: EngineRequest, signal: AbortSignal, progress?: (completed: number) => void) {
  if (canParallelize(request)) return runParallelSweep(request, signal, progress);
  return runJob({ request }, signal, data => data.results ?? [data], progress);
}

export async function warmEngine(signal: AbortSignal) {
  if (idleWorker?.base !== runtimeBase()) await runJob({ warm: true }, signal, () => undefined);
}

export function decodePackedMlir(packed: PackedMlirInput, signal: AbortSignal) {
  return runJob({ packed }, signal, data => {
    if (typeof data.mlir !== "string") throw new Error("The browser Pulse runtime returned no packed MLIR.");
    return data.mlir;
  });
}
