// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { CompositionPreview } from "../../components/topology/controlComposition";

export interface SharedLineMembers {
  qudits: number[];
  max_concurrent_tones: number;
}

let worker: Worker | undefined;
let nextId = 0;
const pending = new Map<number, { resolve: (result: CompositionPreview) => void; reject: (error: Error) => void }>();

function openWorker() {
  const instance = new Worker(new URL("./electronics.worker.ts", import.meta.url), { type: "module" });
  instance.onmessage = ({ data }: MessageEvent<{ id: number; result?: CompositionPreview; error?: string }>) => {
    const request = pending.get(data.id);
    pending.delete(data.id);
    if (!request) return;
    if (data.result) request.resolve(data.result);
    else request.reject(new Error(data.error ?? "The control electronics SDK returned no result."));
  };
  instance.onerror = event => {
    const error = new Error(event.message || "The control electronics worker could not start.");
    for (const request of pending.values()) request.reject(error);
    pending.clear();
    instance.terminate();
    worker = undefined;
  };
  return instance;
}

export async function deriveElectronics(document: unknown): Promise<CompositionPreview> {
  const instance = worker ??= openWorker();
  const id = ++nextId;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    try {
      instance.postMessage({ id, base: new URL(import.meta.env.BASE_URL, location.href).href, document });
    } catch (error) {
      pending.delete(id);
      reject(error);
    }
  });
}
