// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

export interface RustRecorderCapture {
  source: string;
  parameters: Record<string, number>;
  target: string;
  options: Record<string, unknown>;
}

export const rustRecorderLimit = 1024 * 1024;

export async function captureRustRecorder(file: File, cycles: number, signal: AbortSignal): Promise<RustRecorderCapture> {
  if (!file.size || file.size > rustRecorderLimit) throw new Error("Choose a precompiled Rust Wasm recorder under 1 MiB.");
  if (!Number.isSafeInteger(cycles) || cycles < 1 || cycles > 1024) throw new Error("Choose 1 to 1,024 recording cycles.");
  const wasm = await file.arrayBuffer();
  signal.throwIfAborted();
  return new Promise((resolve, reject) => {
    const worker = new Worker(new URL("./rustRecorder.worker.ts", import.meta.url), { type: "module" });
    const timer = setTimeout(() => {
      close();
      reject(new Error("The Rust recorder did not finish within 20 seconds."));
    }, 20_000);
    function close() {
      clearTimeout(timer);
      signal.removeEventListener("abort", abort);
      worker.terminate();
    }
    function abort() { close(); reject(signal.reason); }
    signal.addEventListener("abort", abort, { once: true });
    worker.onmessage = ({ data }: MessageEvent<{ result: RustRecorderCapture } | { error: string }>) => {
      close();
      if ("error" in data) reject(new Error(data.error));
      else resolve(data.result);
    };
    worker.onerror = event => { close(); reject(new Error(event.message || "Could not start the Rust recorder worker.")); };
    worker.postMessage({ wasm, cycles, base: new URL(import.meta.env.BASE_URL, location.href).href }, [wasm]);
  });
}
