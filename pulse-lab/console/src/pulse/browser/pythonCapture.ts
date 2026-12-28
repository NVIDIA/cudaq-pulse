// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { PulseRpcError, rpc } from "../rpc";
import type { PortableExperiment } from "./portable";
import type { PythonMlirLocation } from "./pythonMlirLocations";
import type { SweepAxis } from "../../components/sweeps/sweepData";

export const MAX_BROWSER_PYTHON_CARRIERS = 4;
const maxSourceBytes = 16 * 1024;
const encoder = new TextEncoder();

export type WorkspacePythonModule = { path: string; source: string };
type WorkerCapture = { experiment: PortableExperiment; locations: PythonMlirLocation[] };
type CapturedPython = WorkerCapture & { sources: { path: string; text: string }[] };
type PythonCaptureInputs = {
  source: string; path: string; device?: string; inventory?: string; bindings?: Record<string, number>;
  recipe?: { target: string; axes: SweepAxis[]; projection?: "transmon" | "cat" | "neutral_atom"; metricLevel: number; dt: number };
};
export type PythonCaptureRequest = PythonCaptureInputs & { base: string };
export type WorkspacePythonImports = { modules: Record<string, WorkspacePythonModule> } | { error: string };

async function readModules(names: string[], path: string) {
  const directory = path.slice(0, path.lastIndexOf("/") + 1);
  const reads = new Map<string, Promise<{ text: string }>>();
  const modules = await Promise.all(names.map(async name => {
    const relative = name.split(".").join("/") + ".py";
    for (const modulePath of new Set([directory + relative, relative])) {
      if (modulePath === path) break;
      try {
        let reading = reads.get(modulePath);
        if (!reading) {
          reading = rpc<{ text: string }>("read_file", { path: modulePath });
          reads.set(modulePath, reading);
        }
        const { text } = await reading;
        if (encoder.encode(text).byteLength > maxSourceBytes) {
          throw new Error(`Choose a Python calibration module under 16 KiB. ${modulePath} exceeds that limit.`);
        }
        return [name, { path: modulePath, source: text }] as const;
      } catch (error) {
        if (!(error instanceof PulseRpcError) || error.code !== "not_found") throw error;
      }
    }
    throw new Error(`Save the Python calibration module "${name}" in this workspace.`);
  }));
  return Object.fromEntries(modules);
}

export function captureBrowserPython(inputs: PythonCaptureInputs, signal: AbortSignal): Promise<CapturedPython> {
  const { source, path, device } = inputs;
  const size = encoder.encode(source).byteLength;
  if (!size || size > maxSourceBytes) return Promise.reject(new Error("Choose a Python kernel under 16 KiB."));
  if (device !== undefined && encoder.encode(device).byteLength > maxSourceBytes) {
    return Promise.reject(new Error("Choose a Python device profile under 16 KiB."));
  }
  signal.throwIfAborted();
  return new Promise((resolve, reject) => {
    const worker = new Worker(new URL("./pythonCapture.worker.ts", import.meta.url), { type: "module" });
    let closed = false;
    const captured = new Map([[path, source]]);
    const timer = setTimeout(() => {
      close();
      reject(new Error("The browser Python capture did not finish within 45 seconds."));
    }, 45_000);
    function close() {
      closed = true;
      clearTimeout(timer);
      signal.removeEventListener("abort", abort);
      worker.terminate();
    }
    function abort() { close(); reject(signal.reason); }
    signal.addEventListener("abort", abort, { once: true });
    worker.onmessage = async ({ data }: MessageEvent<{ result: WorkerCapture } | { error: string } | { imports: string[] }>) => {
      if ("imports" in data) {
        let reply: WorkspacePythonImports;
        try {
          reply = { modules: await readModules(data.imports, path) };
        } catch (error) {
          reply = { error: error instanceof Error ? error.message : String(error) };
        }
        if (!closed) {
          if ("modules" in reply) {
            for (const module of Object.values(reply.modules)) captured.set(module.path, module.source);
          }
          worker.postMessage(reply);
        }
        return;
      }
      close();
      if ("error" in data) reject(new Error(data.error));
      else resolve({ ...data.result, sources: [...captured].map(([path, text]) => ({ path, text })) });
    };
    worker.onerror = event => { close(); reject(new Error(event.message || "Could not start browser Python.")); };
    const request: PythonCaptureRequest = { ...inputs, base: new URL(import.meta.env.BASE_URL, location.href).href };
    worker.postMessage(request);
  });
}
