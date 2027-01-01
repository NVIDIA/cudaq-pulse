// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";
import { generateBrowserVisual } from "./visualMlir";
import { encodeGraph, matchingVisualLink, parseGraph, visualLink } from "./visualWorkspace";

const channels = [{ id: "q0", kind: "drive", carrier: 0 }];
const envelope = { id: "env", kind: "waveform", shape: "gaussian", result: "envelope", duration_ns: 32, amplitude: 0.08, sigma_ns: 6 };
const drive = { id: "pulse", kind: "drive_waveform", channel: "q0", waveform: "envelope" };
const block = { version: 2, name: "shape", channels, operations: [envelope, { ...drive, kind: "play" }] };
const legacy = {
  version: 2, name: "legacy_drive", channels,
  operations: [envelope, { ...drive, kind: "play" },
    { id: "loop", kind: "repeat", count: 2, body: [{ ...drive, id: "again", kind: "drive" }] },
    { id: "include", kind: "include", block: "wrapped", bindings: { channels: { q0: "q0" } } }],
  blocks: { direct: block, wrapped: { program: block, origin: { path: "shape.pulse.json", revision: "pinned" } } },
};

describe("browser visual vocabulary", () => {
  it("normalizes both drive aliases in regions and block snapshots without rewriting channel kinds", () => {
    const { program, text } = encodeGraph(legacy);
    expect(program).toMatchObject({ channels, operations: [envelope, drive,
      { body: [{ ...drive, id: "again" }] }, { id: "include" }],
      blocks: { direct: { operations: [envelope, drive] },
        wrapped: { program: { operations: [envelope, drive] }, origin: legacy.blocks.wrapped.origin } } });
    expect(parseGraph(text)).toEqual(program);
    expect(parseGraph(JSON.stringify(legacy))).toEqual(program);
    expect(text).not.toContain('"kind": "play"');
    expect(legacy.operations[1].kind).toBe("play");
    expect(legacy.blocks.direct.operations[1].kind).toBe("play");
  });

  it("lowers legacy graphs and restores their captured visual maps under the current vocabulary", () => {
    const emitted = generateBrowserVisual(legacy);
    const current = encodeGraph(legacy).program;
    expect(emitted.text).toBe(generateBrowserVisual(current).text);
    expect(emitted.text).toContain("pulse.drive ");
    expect(emitted.program).toMatchObject({ operations: current.operations });
    const source = { path: "legacy.mlir", revision: "source-revision" };
    const map = visualLink(emitted, { path: "legacy.pulse.json", revision: "graph-revision" }, source);
    const old = { ...map, program: legacy };
    const restored = matchingVisualLink(JSON.stringify(old), source);
    expect(restored).toMatchObject({ revision: map.revision, source_revision: source.revision,
      source_map: emitted.source_map, program: current });
    expect(old.program.operations[1].kind).toBe("play");
  });
});
