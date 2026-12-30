// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";
import { parseTargetProfile, parseVisualChannels } from "./workspaceHardware";

describe("parseTargetProfile", () => {
  it("reads a versioned inline system without treating logical layout as site geometry", () => {
    const system = {
      format: "cudaq-pulse.system/1",
      name: "Offset system",
      model: { kind: "transmon" },
      clock_ghz: 2,
      layout: [2, 0],
      qudits: [
        { index: 0, frequency_hz: 5e9, readout: { frequency_hz: 6.7e9 } },
        { index: 2, frequency_hz: { offset_hz: 85e6 } },
      ],
      couplings: [{ qudits: [0, 2], strength_hz: 17e6 }],
    };
    expect(parseTargetProfile(system)).toEqual({
      format: system.format,
      name: "Offset system",
      model: "transmon",
      clockGHz: 2,
      carriers: [
        { id: 0, logicalIndex: 1, frequencyHz: 5e9, readoutFrequencyHz: 6.7e9 },
        { id: 2, logicalIndex: 0 },
      ],
      couplings: [{ carriers: [0, 2], kind: "interaction", strengthHz: 17e6 }],
      channels: [{ name: "readout q0", kind: "readout", carriers: [0] }],
    });
  });

  it("reads sites, named controller lines, and link membership from a system/2 file", () => {
    const profile = parseTargetProfile({
      format: "cudaq-pulse.system/2",
      model: { kind: "neutral_atom" },
      qudits: [{ index: 5, site: 1 }],
      sites: [[0, 0], [4, 0]],
      zones: { row: [0, 1], parking: [1] },
      control_system: {
        controllers: [{ model: "laser", drive_lines: [{ name: "rydberg", qudit: 5 }] }],
        links: { decoding: { controllers: [0], fixed_ns: 40 } },
      },
    });
    expect(profile?.carriers).toEqual([{ id: 5, site: 1 }]);
    expect(profile?.sites).toEqual([
      { id: 0, coordinates: [0, 0], zone: "row", zones: ["row"] },
      { id: 1, coordinates: [4, 0], zones: ["row", "parking"] },
    ]);
    expect(profile?.controllers).toEqual([{ id: 0, name: "Controller 0", kind: "laser" }]);
    expect(profile?.channels).toEqual([{ name: "rydberg", kind: "drive", carriers: [5], controller: 0 }]);
    expect(profile?.links).toEqual([{ name: "decoding", controllers: [0] }]);
  });

  it("reads known target resources without counting aliases or unary flux lines as edges", () => {
    const profile = parseTargetProfile({
      format: "cudaq-pulse.target/1",
      carrier_count: 1,
      carrier_ids: [0, 2],
      layout: [2, 0],
      clock_ghz: 2,
      qudit_frequencies_hz: [5e9, null, null],
      readout_frequencies_hz: [6.7e9, null, 6.2e9],
      derived_numeric: { qudit_frequencies_hz: [{ qudit: 2, frequency_hz: 4e9 }] },
      line_grids: [{ role: "drive", qudit: 0 }, { role: "readout", qudit: 2 }],
      coupling_lines: [{ qudits: [0], controller: 0 }, { qudits: [0, 2], controller: 1 }],
      move_lines: [{ index: 0, name: null, controller: 1 }],
      control_system: {
        controllers: [{
          index: 0, name: "controllers[0]",
          limits: { drive_lines: [{ name: "ge", qudit: 0 }, { name: "ef", qudit: 0 }] },
        }],
        line_owners: [{ role: "readout", qudit: 2, controller: 1 }],
        links: [{ id: 0, name: "feedback", controllers: [0, 1] }],
      },
    });
    expect(profile?.carriers).toEqual([
      { id: 0, logicalIndex: 1, frequencyHz: 5e9, readoutFrequencyHz: 6.7e9 },
      { id: 2, logicalIndex: 0, frequencyHz: 4e9, readoutFrequencyHz: 6.2e9 },
    ]);
    expect(profile?.couplings).toEqual([{ carriers: [0, 2], kind: "control", controller: 1 }]);
    expect(profile?.channels?.map(line => line.name)).toEqual([
      "ge", "ef", "readout q2", "Coupling 0", "Coupling 0–2", "Move 0",
    ]);
    expect(profile?.channels?.find(line => line.name === "readout q2")?.controller).toBe(1);
    expect(profile?.links).toEqual([{ name: "feedback", controllers: [0, 1] }]);
  });

  it("recognizes registered system references without synthesizing a device inventory", () => {
    const format = "cudaq-pulse.system/1";
    expect(parseTargetProfile({ format, name: "transmon_surface17" })).toEqual({ format, name: "transmon_surface17" });
    expect(parseTargetProfile({ format: "cudaq-pulse.target/2", carrier_ids: [0] })).toBeNull();
    expect(parseTargetProfile({ format: "cudaq-pulse.target/1", layout: [0] })).toBeNull();
    expect(parseTargetProfile({ name: "transmon_surface17", qudits: [] })).toBeNull();
  });

  it("keeps a broadcast drive as one device channel alongside a dedicated drive", () => {
    const profile = parseTargetProfile({
      format: "cudaq-pulse.target/1", carrier_ids: [0, 2],
      control_system: {
        controllers: [{ index: 0, limits: { drive_lines: [
          { name: "global", broadcast: true, qudits: [0, 2] },
          { name: "spot", qudit: 2 },
        ] } }],
        line_owners: [0, 2].map(qudit => ({ role: "drive", qudit, controller: 0 })),
      },
    });
    expect(profile?.channels).toEqual([
      { name: "global", kind: "broadcast_drive", carriers: [0, 2], controller: 0 },
      { name: "spot", kind: "drive", carriers: [2], controller: 0 },
    ]);
  });
});

describe("parseVisualChannels", () => {
  it("keeps only declared channels and retains explicit target line names", () => {
    expect(parseVisualChannels({ channels: [
      { id: "d0", kind: "drive", carrier: 0, line: "ge" },
      { id: "flux", kind: "coupling", carriers: [0, 2] },
      { id: "laser", kind: "broadcast_drive", carriers: [0, 2], line: "global" },
      { id: "feedback", kind: "link", index: 3 },
      { kind: "drive", carrier: 1 },
    ] })).toEqual([
      { name: "d0", kind: "drive", carriers: [0], targetLine: "ge" },
      { name: "flux", kind: "coupling", carriers: [0, 2] },
      { name: "laser", kind: "broadcast_drive", carriers: [0, 2], targetLine: "global" },
      { name: "feedback", kind: "link" },
    ]);
    expect(parseVisualChannels({ operations: [{ kind: "gaussian", channel: "d0" }] })).toEqual([]);
  });
});
