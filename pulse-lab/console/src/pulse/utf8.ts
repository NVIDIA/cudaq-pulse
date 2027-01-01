// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const encoder = new TextEncoder();
const scratch = new Uint8Array(64 * 1024);

/** Measure UTF-8 size without allocating an output buffer for the entire string. */
export function utf8ByteLength(text: string): number {
  let bytes = 0;
  let offset = 0;
  const length = text.length;
  while (offset < length) {
    const { read, written } = encoder.encodeInto(offset === 0 ? text : text.slice(offset), scratch);
    bytes += written;
    offset += read;
  }
  return bytes;
}
