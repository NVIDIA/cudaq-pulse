// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { PulseRpcError, rpc } from "../rpc";
import { utf8ByteLength } from "../utf8";
import { decodePackedMlir, warmEngine } from "./engine";
import type { PackedMlirInput } from "./buildPackedMlir";
import type { PortableExperiment } from "./portable";
import type { PythonMlirLocation } from "./pythonMlirLocations";
import type { SweepAxis } from "../../components/sweeps/sweepData";

export const MAX_BROWSER_PYTHON_CARRIERS = 4;
const maxSourceBytes = 16 * 1024;

export type WorkspacePythonModule = { path: string; source: string };
type WorkerCapture = { experiment: PortableExperiment; locations: PythonMlirLocation[] };
type CapturedPython = WorkerCapture & { sources: { path: string; text: string }[] };
type PythonCaptureInputs = {
  source: string; path: string; device?: string; inventory?: string; bindings?: Record<string, number>;
  recipe?: { target: string; axes: SweepAxis[]; projection?: "transmon" | "cat" | "neutral_atom"; metricLevel: number; dt: number };
};
export type PythonCaptureRequest = PythonCaptureInputs & { base: string };
export type WarmPythonCapture = { warm: true; base: string };
export type WorkspacePythonImports = { modules: Record<string, WorkspacePythonModule> } | { error: string };
export type PackedMlirReply = { mlir: string } | { error: string };
export type PythonCaptureReply =
  { result: WorkerCapture } | { error: string; reusable: boolean } | { imports: string[] } | { packed: PackedMlirInput };

type CaptureWorker = { instance: Worker; captures: number };
let idle: { worker: CaptureWorker; clear: () => void } | undefined;

function takeWorker(): CaptureWorker {
  if (idle) {
    const { worker, clear } = idle;
    clear();
    return worker;
  }
  return { instance: new Worker(new URL("./pythonCapture.worker.ts", import.meta.url), { type: "module" }), captures: 0 };
}

function releaseWorker(worker: CaptureWorker, preparation?: AbortSignal) {
  const { instance } = worker;
  instance.onmessage = null;
  // Bound the lifetime of the SDK's internal bytecode caches and WASM heap.
  if (idle || worker.captures >= 32) {
    instance.terminate();
    return;
  }
  function expire() {
    if (idle?.worker !== worker) return;
    clear();
    instance.terminate();
  }
  const timer = setTimeout(expire, 60_000);
  function clear() {
    clearTimeout(timer);
    window.removeEventListener("pagehide", expire);
    preparation?.removeEventListener("abort", expire);
    idle = undefined;
  }
  idle = { worker, clear };
  instance.onerror = expire;
  instance.onmessageerror = expire;
  window.addEventListener("pagehide", expire, { once: true });
  preparation?.addEventListener("abort", expire, { once: true });
  return expire;
}

const runtimeBase = () => new URL(import.meta.env.BASE_URL, location.href).href;

export function prepareBrowserPython(signal: AbortSignal) {
  if (idle || signal.aborted) return;
  let worker: CaptureWorker | undefined;
  let discard: (() => void) | undefined;
  try {
    worker = takeWorker();
    discard = releaseWorker(worker, signal);
    const request: WarmPythonCapture = { warm: true, base: runtimeBase() };
    worker.instance.postMessage(request);
  } catch {
    // The actual capture can retry startup and report a persistent error.
    if (discard) discard();
    else worker?.instance.terminate();
  }
}

/** Reads a workspace file's text, or undefined when the workspace has no such file. */
type ModuleReader = (path: string) => Promise<string | undefined>;

const readWorkspaceFile: ModuleReader = async path => {
  try { return (await rpc<{ text: string }>("read_file", { path })).text; }
  catch (error) {
    if (error instanceof PulseRpcError && error.code === "not_found") return undefined;
    throw error;
  }
};

async function readModules(names: string[], path: string, read: ModuleReader) {
  const directory = path.slice(0, path.lastIndexOf("/") + 1);
  const reads = new Map<string, Promise<string | undefined>>();
  const modules = await Promise.all(names.map(async name => {
    const relative = name.split(".").join("/") + ".py";
    for (const modulePath of new Set([directory + relative, relative])) {
      if (modulePath === path) break;
      let reading = reads.get(modulePath);
      if (!reading) {
        reading = read(modulePath);
        reads.set(modulePath, reading);
      }
      const text = await reading;
      if (text === undefined) continue;
      if (utf8ByteLength(text) > maxSourceBytes) {
        throw new Error(`Choose a Python calibration module under 16 KiB. ${modulePath} exceeds that limit.`);
      }
      return [name, { path: modulePath, source: text }] as const;
    }
    throw new Error(`Save the Python calibration module "${name}" in this workspace.`);
  }));
  return Object.fromEntries(modules);
}

/**
 * Capture a Python kernel in browser Python. Its calibration modules are read
 * from the workspace, or from *files* (path to text) when given.
 */
export function captureBrowserPython(inputs: PythonCaptureInputs, signal: AbortSignal,
  files?: ReadonlyMap<string, string>): Promise<CapturedPython> {
  const { source, path, device } = inputs;
  const size = utf8ByteLength(source);
  if (!size || size > maxSourceBytes) return Promise.reject(new Error("Choose a Python kernel under 16 KiB."));
  if (device !== undefined && utf8ByteLength(device) > maxSourceBytes) {
    return Promise.reject(new Error("Choose a Python device profile under 16 KiB."));
  }
  signal.throwIfAborted();
  return new Promise((resolve, reject) => {
    const worker = takeWorker();
    const { instance } = worker;
    worker.captures++;
    let closed = false;
    const captured = new Map([[path, source]]);
    const engine = new AbortController();
    // Startup can overlap Python loading, and decoded MLIR can then use the
    // same worker that schedules the corresponding experiment.
    const warmed = warmEngine(engine.signal).catch(() => undefined);
    const timer = setTimeout(() => {
      close();
      reject(new Error("The browser Python capture did not finish within 45 seconds."));
    }, 45_000);
    function close(reusable = false) {
      if (closed) return;
      closed = true;
      clearTimeout(timer);
      engine.abort();
      signal.removeEventListener("abort", abort);
      window.removeEventListener("pagehide", leavePage);
      if (reusable) releaseWorker(worker);
      else instance.terminate();
    }
    function abort() { close(); reject(signal.reason); }
    function leavePage() { close(); reject(new DOMException("The workspace closed.", "AbortError")); }
    signal.addEventListener("abort", abort, { once: true });
    window.addEventListener("pagehide", leavePage, { once: true });
    instance.onmessage = async ({ data }: MessageEvent<PythonCaptureReply>) => {
      if ("packed" in data) {
        let reply: PackedMlirReply;
        try {
          await warmed;
          reply = { mlir: await decodePackedMlir(data.packed, engine.signal) };
        } catch (error) {
          reply = { error: error instanceof Error ? error.message : String(error) };
        }
        if (!closed) send(reply);
        return;
      }
      if ("imports" in data) {
        let reply: WorkspacePythonImports;
        try {
          reply = { modules: await readModules(data.imports, path,
            files ? async modulePath => files.get(modulePath) : readWorkspaceFile) };
        } catch (error) {
          reply = { error: error instanceof Error ? error.message : String(error) };
        }
        if (!closed) {
          if ("modules" in reply) {
            for (const module of Object.values(reply.modules)) captured.set(module.path, module.source);
          }
          send(reply);
        }
        return;
      }
      close("result" in data || data.reusable);
      if ("error" in data) reject(new Error(data.error));
      else resolve({ ...data.result, sources: [...captured].map(([path, text]) => ({ path, text })) });
    };
    instance.onerror = event => { close(); reject(new Error(event.message || "Could not start browser Python.")); };
    instance.onmessageerror = () => { close(); reject(new Error("Browser Python returned an unreadable capture.")); };
    const request: PythonCaptureRequest = { ...inputs, base: runtimeBase() };
    function send(message: PythonCaptureRequest | WorkspacePythonImports | PackedMlirReply) {
      try { instance.postMessage(message); }
      catch (error) { close(); reject(error); }
    }
    send(request);
  });
}
