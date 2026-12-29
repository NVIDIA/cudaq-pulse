// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import bridge from "./pythonSdkBridge.py?raw";

interface PythonRuntime {
  globals: { set: (name: string, value: string | null) => void };
  runPython: (source: string) => string | undefined;
  unpackArchive: (archive: ArrayBuffer, format: string, options: { extractDir: string }) => void;
  version: string;
}

export async function loadPythonSdk(base: string): Promise<PythonRuntime> {
  const assets = new URL("engine/python/", base);
  const loader = new URL("pyodide.mjs", assets);
  const [module, archive] = await Promise.all([
    import(/* @vite-ignore */ loader.href) as Promise<{
      loadPyodide: (options: { indexURL: string }) => Promise<PythonRuntime>;
    }>,
    fetch(new URL("pulse-frontend.tar.gz", assets)),
  ]);
  if (!archive.ok) throw new Error("This browser build is missing the Python SDK frontend.");
  const python = await module.loadPyodide({ indexURL: assets.href });
  python.unpackArchive(await archive.arrayBuffer(), "gztar", { extractDir: "/sdk" });
  python.runPython('import sys; sys.path.insert(0, "/sdk")');
  python.runPython(bridge);
  return python;
}
