// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { browserRuntime } from "./runtimeMode";

const settledRuns = new EventTarget();

export function notifyRunSettled(id: string) {
  settledRuns.dispatchEvent(new Event(id));
}

// Browser jobs in this tab can wake their viewers after persistence. Keep the
// timeout for progress, native jobs, and jobs completed elsewhere.
export function waitForRunUpdate(id: string, delay: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) return Promise.resolve();
  return new Promise(resolve => {
    const timer = setTimeout(wake, delay);
    if (browserRuntime) settledRuns.addEventListener(id, wake);
    signal?.addEventListener("abort", wake, { once: true });

    function wake() {
      clearTimeout(timer);
      if (browserRuntime) settledRuns.removeEventListener(id, wake);
      signal?.removeEventListener("abort", wake);
      resolve();
    }
  });
}
