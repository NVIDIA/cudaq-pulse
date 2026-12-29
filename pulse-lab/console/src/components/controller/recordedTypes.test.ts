// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";
import { broadcastQudits, buildTimeline, controllerReadoutRoutes, getWaveforms, scheduleEvents, sourceQuery, type RecordedRun } from "./recordedTypes";

describe("recorded controller exports", () => {
  it("preserves explicit nanoseconds, converts clocks, and omits unavailable timing", () => {
    const events = scheduleEvents({ clock_ghz: 2, duration_ns: 32, events: [
      { operation: "drive", start_cycles: 8, duration_cycles: 64, line: 0 },
      { operation: "acquire", start_ns: 9, end_ns: 12, line: 0, conditions: [{ arm: true }] },
      { operation: "move", source_line: 14, channel: "motion" },
    ] });
    expect(events[0]).toMatchObject({ lane: "line 0", start: 4, duration: 32, unit: "ns" });
    expect(events[1]).toMatchObject({ start: 9, duration: 3, conditions: [{ arm: true }] });
    expect(events[2].start).toBeUndefined();
    const timeline = buildTimeline(events, { duration_ns: 32 });
    expect(timeline.max).toBe(36);
    expect(timeline.hiddenTiming).toBe(1);
    expect(timeline.lanes).toMatchObject([{ label: "line 0", tiers: 2 }]);
  });

  it("does not draw incomparable units as one coordinate system", () => {
    const events = scheduleEvents([
      { operation: "delay", start: 4, end: 8 },
      { operation: "drive", start_ns: 7, duration_ns: 2 },
    ]);
    const trace = buildTimeline(events, undefined);
    expect(trace.unit).toBe("ticks");
    expect(trace.hiddenTiming).toBe(1);
    expect(trace.lanes[0].events).toHaveLength(1);
  });

  it("keeps real broadcast members on a single event and leaves coincident dedicated drives independent", () => {
    const schedule = { clock_ghz: 2, events: [
      { operation: "drive", line: 0, qudit: 0, qudits: [0, 1], start_cycles: 0, duration_cycles: 8 },
      { operation: "drive", line: 1, qudit: 2, start_cycles: 0, duration_cycles: 8 },
      { operation: "drive", line: 2, qudit: 3, start_cycles: 0, duration_cycles: 8 },
      { operation: "drive", line: 3, qudit: 4, qudits: [5, 6], start_cycles: 0, duration_cycles: 8 },
    ] };
    const events = scheduleEvents(schedule);
    expect(events.map(broadcastQudits)).toEqual(["q0, q1", undefined, undefined, undefined]);
    expect(events[0]).toMatchObject({ qudits: [0, 1], lane: "line 0", start: 0, duration: 4, raw: { qudit: 0 } });
    expect(buildTimeline(events, schedule).lanes.map(lane => lane.events.map(({ event }) => event.index))).toEqual([[0], [1], [2], [3]]);
  });

  it("shows compiled transfers in a motion lane with their control-flow context", () => {
    const schedule = { clock_ghz: 1, duration_ns: 40100, events: [
      { kind: "timed", operation: "drive", channel: "line 0", start_cycles: 40000, duration_cycles: 100 },
    ], motion_events: [
      { kind: "move", operation: "move", channel: "motion line 0", start_cycles: 0, duration_cycles: 40000,
        moves: [{ carrier: 0, from: 0, to: 4 }, { carrier: 1, from: null, to: 5 }],
        context: [{ kind: "loop", trips: 3, shift_cycles: 70000 }, { kind: "branch", arm: "else" }] },
    ] };
    const events = scheduleEvents(schedule);
    expect(events[1]).toMatchObject({
      label: "Carrier 0: site 0 → site 4 · Carrier 1: unknown site → site 5 · first iteration",
      kind: "move", lane: "motion line 0", start: 0, duration: 40000, unit: "ns",
      conditions: [{ kind: "branch", arm: "else" }],
    });
    expect(buildTimeline(events, schedule).lanes.map(lane => lane.label)).toEqual(["line 0", "motion line 0"]);
  });

  it("opens only pinned sources and preserves point and source-map line", () => {
    const run: RecordedRun = {
      id: "record",
      action: "run",
      status: "succeeded",
      recipe: { routine: { source: "routines/live.py" } },
      files: { "routines/live.py": {}, "routines/dependency.py": {} },
    };
    const [known, missing] = scheduleEvents([
      { operation: "drive", source: { path: "/snapshot/routines/dependency.py", line: 11 } },
      { operation: "drive", source: { path: "/snapshot/inaccessible.py", line: 20 } },
    ]);
    expect(sourceQuery(run, { index: 76 }, known)).toMatchObject({
      path: "routines/dependency.py", line: "11",
      href: "/?run=record&source=routines%2Fdependency.py&line=11&point=76",
    });
    expect(sourceQuery(run, undefined, missing)).toMatchObject({ path: "routines/live.py", line: null });
  });

  it("reads recorded I/Q samples without generating missing samples", () => {
    const samples = getWaveforms({ sample_rate_ghz: 2, waveforms: [{ shape: "square" }], samples: [{ re: [0, 1], im: [0, 0] }],
      events: [{ kind: "drive", waveform: 0 }, { kind: "drive", waveform: { shape: "gaussian" } }, { kind: "wait" }],
    });
    expect(samples).toHaveLength(2);
    expect(samples[0]).toMatchObject({ definition: { shape: "square" }, i: [0, 1], q: [0, 0], rate: 2 });
    expect(samples[1]).toMatchObject({ definition: { shape: "gaussian" }, i: [], q: [] });
  });

  it("reads compact loop waveforms once and resolves their physical carrier", () => {
    const waveforms = getWaveforms({
      format: "cudaq-pulse.controller/2", sample_rate_ghz: 4, lines: [{ line: 7, qudits: [2] }],
      waveforms: [{ shape: "square" }], samples: [{ re: [0.5], im: [0] }],
      events: [{ kind: "loop", trips: 30, body: [{ kind: "play", line: 7, waveform: 0,
        tones: [{ frequency_hz: 5e9, phase_rad: 0.1 }] }] }],
    });
    expect(waveforms).toEqual([expect.objectContaining({
      loopBody: true, event: expect.objectContaining({ qudit: 2, frequency_hz: 5e9, phase_rad: 0.1 }),
      i: [0.5], q: [0], rate: 4,
    })]);
  });

  it("identifies controller and logical lines in a partition", () => {
    const controller = {
      format: "cudaq-pulse.controller/1",
      controller: 1,
      limits: { backend: "qblox", model: "QRM", version: "1" },
      lines: [
        { role: "drive", line: 0, qudit: 0 },
        { role: "readout", line: 1, qudit: 3 },
        { role: "readout", line: 4, qudit: 0 },
      ],
    };
    expect(controllerReadoutRoutes(controller)).toEqual([
      { logicalLine: 1, qudit: 3, controller: 1, driver: "qblox · QRM · 1", physicalPlace: undefined },
      { logicalLine: 4, qudit: 0, controller: 1, driver: "qblox · QRM · 1", physicalPlace: undefined },
    ]);
    expect(controllerReadoutRoutes({ ...controller, format: "cudaq-pulse.controller/2" })).toEqual([]);
  });

  it("does not infer omitted physical places or controller metadata", () => {
    expect(controllerReadoutRoutes({
      format: "cudaq-pulse.controller/1",
      limits: null,
      lines: [{ role: "readout", line: 2, qudit: 0 }, { role: "readout", line: "3" }],
    })).toEqual([{ logicalLine: 2, qudit: 0, controller: undefined, driver: undefined, physicalPlace: undefined }]);
  });

  it("shows a browser readout's physical place from the schedule without altering its controller artifact", () => {
    const controller = { format: "cudaq-pulse.controller/1", lines: [
      { role: "readout", line: 0, qudit: 0 }, { role: "readout", line: 1, qudit: 0 },
    ] };
    const schedule = { line_places: [1, 0], events: [{ kind: "timed", operation: "readout", line: 0 }] };
    expect(scheduleEvents(schedule)[0]).toMatchObject({ kind: "readout", label: "readout" });
    expect(controllerReadoutRoutes(controller, schedule).map(route => route.physicalPlace)).toEqual([1, 0]);
    expect(controllerReadoutRoutes({ ...controller, lines: controller.lines.slice(0, 1) }, schedule)[0].physicalPlace)
      .toBeUndefined();
    expect(controller.lines[0]).not.toHaveProperty("line_place");
  });
});
