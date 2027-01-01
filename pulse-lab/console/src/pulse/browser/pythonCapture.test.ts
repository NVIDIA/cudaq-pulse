// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { PythonCaptureReply } from "./pythonCapture";
import type { PortableExperiment } from "./portable";
import { rpc } from "../rpc";
import { decodePackedMlir, warmEngine } from "./engine";

vi.mock("../rpc", () => ({ rpc: vi.fn(), PulseRpcError: Error }));
vi.mock("./engine", () => ({ warmEngine: vi.fn(), decodePackedMlir: vi.fn() }));

class CaptureWorker {
  static instances: CaptureWorker[] = [];
  onmessage: ((event: { data: PythonCaptureReply }) => void) | null = null;
  sent: unknown[] = [];
  terminated = false;

  constructor() { CaptureWorker.instances.push(this); }

  postMessage(data: unknown) { this.sent.push(data); }

  terminate() { this.terminated = true; }

  reply(data: PythonCaptureReply) { this.onmessage?.({ data }); }

  get lastMessage() { return this.sent[this.sent.length - 1]; }
}

const first = { source: "first kernel", path: "routines/kernel.py" };
const second = { source: "changed kernel", path: first.path };
const result = { result: { experiment: {} as PortableExperiment, locations: [] } };

beforeEach(() => {
  vi.resetModules();
  vi.mocked(rpc).mockReset();
  vi.mocked(warmEngine).mockReset().mockResolvedValue(undefined);
  vi.mocked(decodePackedMlir).mockReset();
  vi.stubGlobal("Worker", CaptureWorker);
  CaptureWorker.instances = [];
});

afterEach(() => {
  window.dispatchEvent(new Event("pagehide"));
  vi.unstubAllGlobals();
});

it("reuses a restricted worker and reads workspace modules for each exact capture", async () => {
  const { captureBrowserPython } = await import("./pythonCapture");
  expect(CaptureWorker.instances).toHaveLength(0);
  const signal = new AbortController().signal;
  const calibration = "routines/calibration.py";
  vi.mocked(rpc).mockResolvedValueOnce({ text: "GAIN = 1" }).mockResolvedValueOnce({ text: "GAIN = 2" });

  function capture(input: typeof first) {
    const recording = captureBrowserPython(input, signal);
    const [worker] = CaptureWorker.instances;
    worker.reply({ imports: ["calibration"] });
    return { recording, worker };
  }
  const a = capture(first);
  await vi.waitFor(() => expect(a.worker.lastMessage).toEqual({
    modules: { calibration: { path: calibration, source: "GAIN = 1" } },
  }));
  a.worker.reply(result);
  expect((await a.recording).sources).toEqual([{ path: first.path, text: first.source }, { path: calibration, text: "GAIN = 1" }]);

  const b = capture(second);
  await vi.waitFor(() => expect(b.worker.lastMessage).toEqual({
    modules: { calibration: { path: calibration, source: "GAIN = 2" } },
  }));
  b.worker.reply(result);
  expect((await b.recording).sources).toEqual([{ path: second.path, text: second.source }, { path: calibration, text: "GAIN = 2" }]);
  expect(CaptureWorker.instances).toHaveLength(1);
  expect(rpc).toHaveBeenCalledTimes(2);
});

it("keeps the interpreter warm after validation errors and discards it after cancellation", async () => {
  const { captureBrowserPython } = await import("./pythonCapture");
  const edits = new AbortController();
  const invalid = captureBrowserPython(first, edits.signal);
  const [worker] = CaptureWorker.instances;
  worker.reply({ error: "Line 1. Use one pulse kernel.", reusable: true });
  await expect(invalid).rejects.toThrow("Line 1.");

  const cancelled = captureBrowserPython(second, edits.signal);
  let finishRead: (value: { text: string }) => void = () => {};
  vi.mocked(rpc).mockReturnValueOnce(new Promise(resolve => { finishRead = resolve; }));
  worker.reply({ imports: ["calibration"] });
  const reason = new DOMException("Draft changed", "AbortError");
  edits.abort(reason);
  await expect(cancelled).rejects.toBe(reason);
  finishRead({ text: "GAIN = 1" });
  await new Promise(resolve => setTimeout(resolve, 0));
  expect(worker.terminated).toBe(true);
  expect(worker.sent).toHaveLength(2);

  const retry = captureBrowserPython(second, new AbortController().signal);
  expect(CaptureWorker.instances).toHaveLength(2);
  CaptureWorker.instances[1].reply(result);
  await expect(retry).resolves.toMatchObject({ locations: [] });
});

it("isolates simultaneous captures and keeps only one idle worker", async () => {
  const { captureBrowserPython } = await import("./pythonCapture");
  const signal = new AbortController().signal;
  const a = captureBrowserPython(first, signal);
  const b = captureBrowserPython(second, signal);
  const [one, two] = CaptureWorker.instances;
  expect(one.lastMessage).toMatchObject(first);
  expect(two.lastMessage).toMatchObject(second);
  two.reply(result);
  one.reply(result);
  expect((await a).sources).toEqual([{ path: first.path, text: first.source }]);
  expect((await b).sources).toEqual([{ path: second.path, text: second.source }]);
  expect(one.terminated).toBe(true);
  expect(two.terminated).toBe(false);
});

it("lets an actual capture take ownership of the prepared Python worker", async () => {
  const { captureBrowserPython, prepareBrowserPython } = await import("./pythonCapture");
  const preparation = new AbortController();
  prepareBrowserPython(preparation.signal);
  const [worker] = CaptureWorker.instances;
  expect(worker.lastMessage).toMatchObject({ warm: true });
  const recording = captureBrowserPython(first, new AbortController().signal);
  preparation.abort();
  expect(CaptureWorker.instances).toHaveLength(1);
  expect(worker.lastMessage).toMatchObject(first);
  expect(worker.terminated).toBe(false);
  worker.reply(result);
  await expect(recording).resolves.toMatchObject({ locations: [] });
});

it("disposes an unused prepared worker when automatic compilation is cancelled", async () => {
  const { prepareBrowserPython } = await import("./pythonCapture");
  const preparation = new AbortController();
  prepareBrowserPython(preparation.signal);
  preparation.abort();
  expect(CaptureWorker.instances[0].terminated).toBe(true);
  prepareBrowserPython(new AbortController().signal);
  expect(CaptureWorker.instances).toHaveLength(2);
});

it("decodes the packed tape even if the speculative runtime startup fails", async () => {
  const { captureBrowserPython } = await import("./pythonCapture");
  vi.mocked(warmEngine).mockRejectedValueOnce(new Error("Temporary fetch failure"));
  vi.mocked(decodePackedMlir).mockResolvedValueOnce("module {}");
  const recording = captureBrowserPython(first, new AbortController().signal);
  const [worker] = CaptureWorker.instances;
  const packed = { words: [1n], clock: 2, quditCount: 1, slotCount: 0, carriers: [], parameters: [] };
  worker.reply({ packed });
  await vi.waitFor(() => expect(worker.lastMessage).toEqual({ mlir: "module {}" }));
  expect(decodePackedMlir).toHaveBeenCalledWith(packed, expect.any(AbortSignal));
  worker.reply(result);
  await expect(recording).resolves.toMatchObject({ locations: [] });
});
