// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { rpc } from "./rpc";

export type ExperimentFile = { path: string; text: string; revision: string };

export function readExperimentFile(path: string, runId?: string) {
  return runId ? rpc<ExperimentFile>("read_snapshot_file", { id: runId, path })
    : rpc<ExperimentFile>("read_file", { path });
}

export async function readExperimentVisual(path: string, runId?: string): Promise<{ program: unknown }> {
  return runId ? { program: JSON.parse((await readExperimentFile(path, runId)).text) }
    : rpc<{ program: unknown }>("read_visual", { path });
}
