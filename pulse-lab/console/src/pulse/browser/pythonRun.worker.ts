// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import scriptApi from "./pythonRun.py?raw";

interface PythonRuntime {
  FS: { writeFile(path: string, text: string): void };
  registerJsModule(name: string, methods: Record<string, unknown>): void;
  runPython(source: string): unknown;
  runPythonAsync(source: string, options?: { filename: string }): Promise<unknown>;
}

type HostReply = { id: number; result?: string; error?: string };
type Start = { source: string; path: string; base: string };
const pending = new Map<number, { resolve(result: string): void; reject(error: Error): void }>();
let nextId = 0;

function request(method: string, payload: string) {
  const id = ++nextId;
  return new Promise<string>((resolve, reject) => {
    pending.set(id, { resolve, reject });
    self.postMessage({ id, method, payload });
  });
}

async function execute({ source, path, base }: Start) {
  let output = "";
  const log = (text: string) => { output = (output + text.slice(-16_384) + "\n").slice(-16_384); };
  try {
    const assets = new URL("engine/python/", base);
    const loader = new URL("pyodide.mjs", assets);
    const { loadPyodide } = await import(/* @vite-ignore */ loader.href) as {
      loadPyodide(options: {
        indexURL: string;
        stdout(text: string): void;
        stderr(text: string): void;
      }): Promise<PythonRuntime>;
    };
    const python = await loadPyodide({ indexURL: assets.href, stdout: log, stderr: log });
    python.FS.writeFile("/pulse_lab.py", scriptApi);
    python.registerJsModule("_pulse_lab_host", { request });
    python.runPython('import sys; sys.path.insert(0, "/")');
    await python.runPythonAsync(source, { filename: path });
    self.postMessage({ output });
  } catch (error) {
    self.postMessage({ output, error: error instanceof Error ? error.message : String(error) });
  }
}

self.onmessage = ({ data }: MessageEvent<Start | HostReply>) => {
  if ("id" in data) {
    const job = pending.get(data.id);
    pending.delete(data.id);
    if (data.error !== undefined) job?.reject(new Error(data.error));
    else job?.resolve(data.result ?? "null");
    return;
  }
  void execute(data);
};
