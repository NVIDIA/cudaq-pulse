// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { decodePackedMlir, runEngine, warmEngine, type EngineRequest } from "./engine";
import type { PackedMlirInput } from "./buildPackedMlir";

class TestWorker {
  static instances: TestWorker[] = [];
  onmessage: ((event: { data: unknown }) => void) | null = null;
  onerror: ((event: { message: string }) => void) | null = null;
  onmessageerror: (() => void) | null = null;
  postMessage = vi.fn();
  terminate = vi.fn();

  constructor() {
    TestWorker.instances.push(this);
  }

  respond(data: unknown) {
    this.onmessage?.({ data });
  }
}

const compile: EngineRequest = { action: "compile", source: "module {}", entry: "main", options: {}, points: [{}] };
const run: EngineRequest = { ...compile, action: "run", points: [{ amplitude: 0.1 }, { amplitude: 0.2 }] };
const largeSweep = (length: number): EngineRequest => ({
  ...run, options: { seed: 471 }, points: Array.from({ length }, (_, index) => ({ amplitude: index / length })),
});
const sweepResult = (request: EngineRequest) => ({ ok: true, results: request.points.map(point => ({ point })) });
const compiled = { ok: true, artifacts: { scheduled_mlir: "module {}" } };
const results = [{ metrics: { population: 0.25 } }, { metrics: { population: 0.5 } }];
const packed: PackedMlirInput = {
  words: [1n], clock: 2, quditCount: 1, slotCount: 0,
  carriers: [{ frequency: 5e9, readout: 6e9 }], parameters: [],
};

beforeEach(() => {
  TestWorker.instances = [];
  vi.useFakeTimers();
  vi.stubGlobal("Worker", TestWorker);
});

afterEach(() => {
  vi.runOnlyPendingTimers();
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

it("reuses the worker after compilation and forwards only the new job's progress", async () => {
  const compilation = new AbortController();
  const first = runEngine(compile, compilation.signal);
  const [worker] = TestWorker.instances;
  worker.respond(compiled);
  await expect(first).resolves.toEqual([compiled]);

  const progress = vi.fn();
  const second = runEngine(run, new AbortController().signal, progress);
  compilation.abort();
  expect(TestWorker.instances).toHaveLength(1);
  expect(worker.terminate).not.toHaveBeenCalled();
  expect(worker.postMessage).toHaveBeenNthCalledWith(2, expect.objectContaining({ request: run }));
  worker.respond({ progress: 2 });
  worker.respond({ ok: true, results });
  await expect(second).resolves.toEqual(results);
  expect(progress).toHaveBeenCalledOnce();
  expect(progress).toHaveBeenCalledWith(2);
});

it("cancels an active lease without affecting another job", async () => {
  const cancelled = new AbortController();
  const first = runEngine(compile, cancelled.signal);
  const second = runEngine(run, new AbortController().signal);
  const [abortedWorker, runningWorker] = TestWorker.instances;

  cancelled.abort(new Error("Cancelled by user"));
  await expect(first).rejects.toThrow("Cancelled by user");
  expect(abortedWorker.terminate).toHaveBeenCalledOnce();
  expect(runningWorker.terminate).not.toHaveBeenCalled();
  runningWorker.respond({ ok: true, results });
  await expect(second).resolves.toEqual(results);

  const third = runEngine(compile, new AbortController().signal);
  expect(runningWorker.postMessage).toHaveBeenCalledTimes(2);
  runningWorker.respond(compiled);
  await expect(third).resolves.toEqual([compiled]);
});

it("retains at most one idle worker and releases it after 30 seconds", async () => {
  const one = runEngine(compile, new AbortController().signal);
  const two = runEngine(compile, new AbortController().signal);
  const [first, second] = TestWorker.instances;
  first.respond(compiled);
  second.respond(compiled);
  await Promise.all([one, two]);
  expect(first.terminate).not.toHaveBeenCalled();
  expect(second.terminate).toHaveBeenCalledOnce();

  vi.advanceTimersByTime(30_000);
  expect(first.terminate).toHaveBeenCalledOnce();
  const three = runEngine(compile, new AbortController().signal);
  const replacement = TestWorker.instances[2];
  replacement.respond(compiled);
  await expect(three).resolves.toEqual([compiled]);
});

it("discards a failed engine so the next request can start fresh", async () => {
  const first = runEngine(compile, new AbortController().signal);
  const [worker] = TestWorker.instances;
  worker.respond({ ok: false, error: { message: "Engine could not start" } });
  await expect(first).rejects.toThrow("Engine could not start");
  expect(worker.terminate).toHaveBeenCalledOnce();

  const retry = runEngine(compile, new AbortController().signal);
  const replacement = TestWorker.instances[1];
  replacement.respond(compiled);
  await expect(retry).resolves.toEqual([compiled]);
});

it("rejects an unreadable response and stops its worker", async () => {
  const job = runEngine(compile, new AbortController().signal);
  const [worker] = TestWorker.instances;
  worker.onmessageerror?.();
  await expect(job).rejects.toThrow("unreadable result");
  expect(worker.terminate).toHaveBeenCalledOnce();
});

it("uses the same worker to warm, decode a Python recording, and schedule the resulting MLIR", async () => {
  const signal = new AbortController().signal;
  const warming = warmEngine(signal);
  const [worker] = TestWorker.instances;
  expect(worker.postMessage).toHaveBeenCalledWith(expect.objectContaining({ warm: true }));
  worker.respond({ ok: true });
  await warming;
  await warmEngine(signal);
  expect(worker.postMessage).toHaveBeenCalledTimes(1);

  const decoding = decodePackedMlir(packed, signal);
  expect(worker.postMessage).toHaveBeenNthCalledWith(2, expect.objectContaining({ packed }));
  worker.respond({ ok: true, mlir: "module {}" });
  expect(await decoding).toBe(compile.source);

  const scheduling = runEngine(compile, signal);
  expect(worker.postMessage).toHaveBeenNthCalledWith(3, expect.objectContaining({ request: compile }));
  worker.respond(compiled);
  await expect(scheduling).resolves.toEqual([compiled]);
  expect(TestWorker.instances).toHaveLength(1);
});

it("drops an invalid packed reply without affecting concurrent scheduling", async () => {
  const signal = new AbortController().signal;
  const decoding = decodePackedMlir(packed, signal);
  const scheduling = runEngine(compile, signal);
  const [decoder, scheduler] = TestWorker.instances;
  decoder.respond(compiled);
  await expect(decoding).rejects.toThrow("no packed MLIR");
  expect(decoder.terminate).toHaveBeenCalledOnce();
  expect(scheduler.terminate).not.toHaveBeenCalled();
  scheduler.respond(compiled);
  await expect(scheduling).resolves.toEqual([compiled]);
});

it.each([
  { hardwareConcurrency: 4, deviceMemory: 4, points: 127, workers: 1 },
  { hardwareConcurrency: 4, deviceMemory: 4, points: 128, workers: 2 },
  { hardwareConcurrency: 3, deviceMemory: 8, points: 128, workers: 1 },
  { hardwareConcurrency: 12, deviceMemory: 2, points: 128, workers: 1 },
  { hardwareConcurrency: 7, deviceMemory: undefined, points: 128, workers: 1 },
  { hardwareConcurrency: 8, deviceMemory: undefined, points: 128, workers: 2 },
])("uses $workers workers for $points points on $hardwareConcurrency threads with $deviceMemory GB reported", async dimensions => {
  const { hardwareConcurrency, deviceMemory, points, workers } = dimensions;
  vi.stubGlobal("navigator", { hardwareConcurrency, deviceMemory });
  const request = largeSweep(points);
  const running = runEngine(request, new AbortController().signal);
  expect(TestWorker.instances).toHaveLength(workers);
  for (const worker of TestWorker.instances) worker.respond(sweepResult(worker.postMessage.mock.calls[0][0].request));
  await expect(running).resolves.toEqual(sweepResult(request).results);
});

it("does not split compiler jobs or download a second warmed engine", async () => {
  vi.stubGlobal("navigator", { hardwareConcurrency: 12, deviceMemory: 8 });
  const signal = new AbortController().signal;
  const warming = warmEngine(signal);
  const [worker] = TestWorker.instances;
  worker.respond({ ok: true });
  await warming;
  const compilation = runEngine({ ...largeSweep(128), action: "compile" }, signal);
  expect(TestWorker.instances).toHaveLength(1);
  worker.respond(compiled);
  await expect(compilation).resolves.toEqual([compiled]);
});

it("uses aligned offsets and the original seed, and reports ordered results even if the second half completes first", async () => {
  vi.stubGlobal("navigator", { hardwareConcurrency: 8 });
  const request = { ...largeSweep(153), point_offset: 57 };
  const progress = vi.fn();
  const running = runEngine(request, new AbortController().signal, progress);
  const [first, second] = TestWorker.instances;
  const front = { ...request, points: request.points.slice(0, 80) };
  const back = { ...request, point_offset: 137, points: request.points.slice(80) };
  expect(first.postMessage).toHaveBeenCalledWith(expect.objectContaining({ request: front }));
  expect(second.postMessage).toHaveBeenCalledWith(expect.objectContaining({ request: back }));

  second.respond({ progress: 16 });
  first.respond({ progress: 8 });
  first.respond({ progress: 0 });
  first.respond({ progress: 8 });
  second.respond({ progress: back.points.length });
  second.respond(sweepResult(back));
  await Promise.resolve();
  expect(second.terminate).not.toHaveBeenCalled();
  first.respond({ progress: 16 });
  first.respond(sweepResult(front));
  await expect(running).resolves.toEqual(sweepResult(request).results);
  expect(progress.mock.calls).toEqual([[16], [24], [81], [89], [153]]);
  expect(second.terminate).not.toHaveBeenCalled();
  expect(first.terminate).toHaveBeenCalledOnce();
});

it.each([false, true])("cancels both sweep workers with completed sibling: %s", async finishFirst => {
  vi.stubGlobal("navigator", { hardwareConcurrency: 8 });
  const controller = new AbortController();
  const request = largeSweep(128);
  const running = runEngine(request, controller.signal);
  const [first, second] = TestWorker.instances;
  if (finishFirst) {
    first.respond(sweepResult(first.postMessage.mock.calls[0][0].request));
    await Promise.resolve();
  }
  controller.abort(new Error("Cancelled sweep"));
  await expect(running).rejects.toThrow("Cancelled sweep");
  expect(first.terminate).toHaveBeenCalledOnce();
  expect(second.terminate).toHaveBeenCalledOnce();
  expect(first.onmessage).toBeNull();
  expect(second.onmessage).toBeNull();

  const retry = runEngine(request, new AbortController().signal);
  expect(TestWorker.instances).toHaveLength(4);
  for (const worker of TestWorker.instances.slice(2)) worker.respond(sweepResult(worker.postMessage.mock.calls[0][0].request));
  await expect(retry).resolves.toEqual(sweepResult(request).results);
});

it.each([0, 1])("stops the sibling and releases the parallel slot when shard %s fails", async failure => {
  vi.stubGlobal("navigator", { hardwareConcurrency: 8 });
  const request = largeSweep(128);
  const running = runEngine(request, new AbortController().signal);
  const workers = [...TestWorker.instances];
  workers[failure].respond({ ok: false, error: "Point failed" });
  await expect(running).rejects.toThrow("Point failed");
  for (const worker of workers) expect(worker.terminate).toHaveBeenCalledOnce();

  const retry = runEngine(request, new AbortController().signal);
  expect(TestWorker.instances).toHaveLength(4);
  for (const worker of TestWorker.instances.slice(2)) worker.respond(sweepResult(worker.postMessage.mock.calls[0][0].request));
  await expect(retry).resolves.toEqual(sweepResult(request).results);
});

it("owns only one extra worker across concurrent large sweeps", async () => {
  vi.stubGlobal("navigator", { hardwareConcurrency: 8 });
  const parallel = largeSweep(128);
  const concurrent = largeSweep(129);
  const one = runEngine(parallel, new AbortController().signal);
  const two = runEngine(concurrent, new AbortController().signal);
  expect(TestWorker.instances).toHaveLength(3);
  const [front, back, single] = TestWorker.instances;
  expect(single.postMessage).toHaveBeenCalledWith(expect.objectContaining({ request: concurrent }));

  back.respond(sweepResult(back.postMessage.mock.calls[0][0].request));
  front.respond(sweepResult(front.postMessage.mock.calls[0][0].request));
  await expect(one).resolves.toEqual(sweepResult(parallel).results);
  expect(single.terminate).not.toHaveBeenCalled();

  const three = runEngine(parallel, new AbortController().signal);
  expect(TestWorker.instances).toHaveLength(4);
  back.respond(sweepResult(back.postMessage.mock.calls[1][0].request));
  const [extra] = TestWorker.instances.slice(3);
  extra.respond(sweepResult(extra.postMessage.mock.calls[0][0].request));
  await expect(three).resolves.toEqual(sweepResult(parallel).results);
  single.respond(sweepResult(concurrent));
  await expect(two).resolves.toEqual(sweepResult(concurrent).results);
});
