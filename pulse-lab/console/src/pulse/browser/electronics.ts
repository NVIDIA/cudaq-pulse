// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { CompositionPreview } from "../../components/topology/controlComposition";

interface ElectronicsExports extends WebAssembly.Exports {
  memory: WebAssembly.Memory;
  pulse_electronics_prepare: (length: number) => number;
  pulse_electronics_derive: () => bigint;
  pulse_electronics_prepare_controller: (length: number) => number;
  pulse_electronics_decorate_shared_drives: () => bigint;
}

export interface SharedLineMembers {
  qudits: number[];
  max_concurrent_tones: number;
}

let runtime: Promise<ElectronicsExports> | undefined;

async function load(): Promise<ElectronicsExports> {
  const base = new URL(import.meta.env.BASE_URL, location.href);
  const response = await fetch(new URL("engine/pulse_electronics.wasm", base));
  if (!response.ok) throw new Error("This browser Lab build is missing its control electronics engine.");
  const { instance } = await WebAssembly.instantiate(await response.arrayBuffer());
  return instance.exports as ElectronicsExports;
}

async function exchange<T>(document: unknown, shared = false): Promise<T> {
  runtime ??= load().catch(error => {
    runtime = undefined;
    throw error;
  });
  const engine = await runtime;
  const prepare = shared ? engine.pulse_electronics_prepare_controller : engine.pulse_electronics_prepare;
  const execute = shared ? engine.pulse_electronics_decorate_shared_drives : engine.pulse_electronics_derive;
  if (!prepare || !execute) throw new Error("This browser Lab build cannot resolve shared outputs.");
  const input = new TextEncoder().encode(JSON.stringify(document));
  const address = prepare(input.length) >>> 0;
  if (!address) throw new Error(shared ? "The controller artifact exceeds the 16 MiB shared-output limit."
    : "Choose an electronics document of at most 2 MiB.");
  new Uint8Array(engine.memory.buffer, address, input.length).set(input);
  const packed = execute();
  const output = new Uint8Array(engine.memory.buffer, Number(packed >> 32n) >>> 0, Number(packed & 0xffffffffn));
  const response = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(output)) as {
    result?: T; error?: string;
  };
  if (!response.result) throw new Error(response.error ?? (shared ? "The electronics engine returned no shared-output instructions."
    : "The control electronics engine returned no control system."));
  return response.result;
}

export function deriveElectronics(document: unknown): Promise<CompositionPreview> {
  return exchange(document);
}

export function decorateSharedOutputs(program: Record<string, unknown>,
                                      driveLines: SharedLineMembers[], readoutLines: SharedLineMembers[]) {
  return exchange<Record<string, unknown>>({ program, drive_lines: driveLines, readout_lines: readoutLines }, true);
}
