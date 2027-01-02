// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { expect, it } from "vitest";
import { buildPackedMlir, supportedPackedAbi } from "./buildPackedMlir";

const abi = (major: number, minor: number) => (major << 16) | minor;

it("accepts every 0.x C ABI from 0.57 on", () => {
  expect([56, 57, 58, 59, 120].map(minor => supportedPackedAbi(abi(0, minor))))
    .toEqual([false, true, true, true, true]);
  expect(supportedPackedAbi(abi(1, 0))).toBe(false);
  expect(supportedPackedAbi(abi(1, 58))).toBe(false);
});

it("names the engine's C ABI when it refuses one", () => {
  const runtime = { _cqp_abi_version: () => abi(0, 56) } as unknown as Parameters<typeof buildPackedMlir>[0];
  const recording = { words: [], clock: 1, quditCount: 1, slotCount: 0, carriers: [], parameters: [] };
  expect(() => buildPackedMlir(runtime, new WebAssembly.Memory({ initial: 1 }), recording))
    .toThrow("This compiler requires browser Pulse C ABI 0.57 or a later 0.x release, not 0.56.");
});
