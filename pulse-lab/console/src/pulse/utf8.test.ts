// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { expect, test } from "vitest";
import { utf8ByteLength } from "./utf8";

test("UTF-8 sizing matches TextEncoder across buffer boundaries", () => {
  const encoder = new TextEncoder();
  for (const source of [
    "",
    "pulse",
    "ÅΩ量子\u{1f680}",
    "\ud800x\udc00",
    "a".repeat(65535) + "🚀" + "Ω".repeat(65536) + "\ud800",
  ]) {
    expect(utf8ByteLength(source)).toBe(encoder.encode(source).byteLength);
  }
});
