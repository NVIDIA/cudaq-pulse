// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";
import { formatProgram, layoutProgram, moveBlock, parseProgram, resizeBlock, setAmplitude, snap } from "./model";

const multiplexed = JSON.stringify({
  version: 2, name: "multiplexed_drive",
  channels: [{ id: "drive_a", kind: "drive", carrier: 0 }, { id: "drive_b", kind: "drive", carrier: 1 }, { id: "readout_a", kind: "readout", carrier: 0 }],
  parameters: [{ name: "amplitude", type: "float", unit: "", default: 0.12 }],
  operations: [
    { id: "detune", kind: "frequency", channel: "drive_a", hz: 1e6 },
    { id: "overlap", kind: "parallel", channels: ["drive_a", "drive_b"], body: [
      { id: "prepare_a", kind: "gaussian", channel: "drive_a", duration_ns: 32, amplitude: "amplitude", sigma_ns: 8 },
      { id: "delay_b", kind: "wait", channel: "drive_b", duration_ns: 16 },
      { id: "prepare_b", kind: "square", channel: "drive_b", duration_ns: 32, amplitude: 0.08 },
    ] },
    { id: "align_readout", kind: "sync", channels: ["drive_a", "drive_b", "readout_a"] },
    { id: "readout", kind: "measure", channel: "readout_a", result: "read_a" },
  ],
});

describe("timeline model", () => {
  it("lays out parallel bodies, waits and sync", () => {
    const layout = layoutProgram(parseProgram(multiplexed));
    const at = (id: string) => layout.blocks.find(block => block.id === id)!;
    expect(at("prepare_a")).toMatchObject({ start: 0, duration: 32, amplitude: { value: 0.12, parameter: "amplitude" } });
    expect(at("prepare_b")).toMatchObject({ start: 16, duration: 32 });
    expect(at("readout")).toMatchObject({ start: 48, marker: true });
    expect(layout.end).toBe(48);
  });

  it("moves a pulse by growing the wait before it and removes a wait that reaches zero", () => {
    const program = parseProgram(multiplexed);
    const block = layoutProgram(program).blocks.find(item => item.id === "prepare_b")!;
    const later = moveBlock(program, block, 8);
    expect(layoutProgram(later).blocks.find(item => item.id === "prepare_b")!.start).toBe(24);
    const earlier = moveBlock(program, block, -16);
    expect(earlier.operations[1].body!.some(op => op.id === "delay_b")).toBe(false);
  });

  it("inserts a wait when a pulse with no preceding wait moves later", () => {
    const program = parseProgram(multiplexed);
    const block = layoutProgram(program).blocks.find(item => item.id === "prepare_a")!;
    const moved = moveBlock(program, block, 4);
    expect(moved.operations[1].body![0]).toMatchObject({ kind: "wait", channel: "drive_a", duration_ns: 4 });
  });

  it("resizes literal durations, scales sigma, and writes bound amplitudes to the parameter default", () => {
    const program = parseProgram(multiplexed);
    const block = layoutProgram(program).blocks.find(item => item.id === "prepare_a")!;
    const resized = resizeBlock(program, block, 48);
    expect(resized.operations[1].body![0]).toMatchObject({ duration_ns: 48, sigma_ns: 12 });
    const louder = setAmplitude(program, block, 0.2);
    expect(louder.parameters![0].default).toBe(0.2);
    expect(louder.operations[1].body![0].amplitude).toBe("amplitude");
  });

  it("snaps to the DAC grid and round-trips through the compact writer", () => {
    expect(snap(13.3, { label: "2 ns", step: 2, minimum: 2, source: "x" })).toBe(14);
    const program = parseProgram(multiplexed);
    expect(parseProgram(formatProgram(program))).toEqual(program);
    expect(formatProgram(program)).toContain('{ "id": "drive_a", "kind": "drive", "carrier": 0 }');
  });
});
