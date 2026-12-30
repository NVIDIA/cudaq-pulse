// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { utf8ByteLength } from "../utf8";
import { loadPythonSdk } from "./pythonSdk";
import constructors from "../../../../pulselab/electronics.py?raw";
import adapter from "./electronicsAdapter.py?raw";

let runtime: ReturnType<typeof loadPythonSdk> | undefined;

export async function exchangeElectronics<T>(base: string, action: "derive" | "decorate", document: unknown): Promise<T> {
  const payload = JSON.stringify(document);
  const limit = action === "derive" ? 2 : 16;
  if (payload === undefined || utf8ByteLength(payload) > limit * 1024 * 1024) {
    throw new Error(`Choose a JSON electronics input of at most ${limit} MiB.`);
  }
  runtime ??= loadPythonSdk(base).then(python => {
    python.runPython(constructors);
    python.runPython(adapter);
    return python;
  }).catch(error => {
    runtime = undefined;
    throw error;
  });
  const python = await runtime;
  python.globals.set("electronics_json", payload);
  let output: string | undefined;
  try {
    output = python.runPython(`electronics_request("${action}", electronics_json, build_system, describe_system)`);
  } finally {
    python.globals.delete("electronics_json");
  }
  const response = JSON.parse(output ?? "null") as
    { result: T; error?: never } | { error: string; result?: never } | null;
  if (!response?.result) throw new Error(response?.error ?? "The control electronics SDK returned no result.");
  return response.result;
}
