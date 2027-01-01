// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { simulateMemory, type MemoryCode, type MemorySettings } from "./detectorSimulation";

self.addEventListener("message", (event: MessageEvent<{ code: MemoryCode; settings: MemorySettings }>) => {
  try {
    self.postMessage({ result: simulateMemory(event.data.code, event.data.settings) });
  } catch (error) {
    self.postMessage({ error: error instanceof Error ? error.message : String(error) });
  }
});
