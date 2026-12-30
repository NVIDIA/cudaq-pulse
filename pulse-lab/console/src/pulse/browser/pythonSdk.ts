// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import bridge from "./pythonSdkBridge.py?raw";

export interface PythonRuntime {
  globals: { set: (name: string, value: string | null) => void; delete: (name: string) => void };
  runPython: (source: string) => string | undefined;
  unpackArchive: (archive: ArrayBuffer, format: string, options: { extractDir: string }) => void;
  version: string;
}

export async function loadPythonSdk(base: string): Promise<PythonRuntime> {
  const assets = new URL("engine/python/", base);
  const loader = new URL("pyodide.mjs", assets);
  const sdkFrontend = fetch(new URL("pulse-frontend.tar.gz", assets)).then(response => {
    if (!response.ok) throw new Error("This browser build is missing the Python SDK frontend.");
    return response.arrayBuffer();
  });
  const runtime = (import(/* @vite-ignore */ loader.href) as Promise<{
    loadPyodide: (options: { indexURL: string }) => Promise<PythonRuntime>;
  }>).then(module => module.loadPyodide({ indexURL: assets.href }));
  const [python, archive] = await Promise.all([
    runtime,
    sdkFrontend,
  ]);
  python.unpackArchive(archive, "gztar", { extractDir: "/sdk" });
  python.runPython('import sys; sys.path.insert(0, "/sdk")');
  python.runPython(bridge);
  return python;
}
