// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { CompositionPreview } from "../../components/topology/controlComposition";
import { exchangeElectronics } from "./electronicsRuntime";

self.onmessage = async ({ data }: MessageEvent<{ id: number; base: string; document: unknown }>) => {
  try {
    const result = await exchangeElectronics<CompositionPreview>(data.base, "derive", data.document);
    self.postMessage({ id: data.id, result });
  } catch (error) {
    self.postMessage({ id: data.id, error: error instanceof Error ? error.message : String(error) });
  }
};
