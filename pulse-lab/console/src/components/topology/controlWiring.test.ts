// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { expect, it } from "vitest";
import { exampleComposition } from "./controlComposition";
import { applyConnection, carrierNode, connectionIntent, lineEnds, partNode, wireEnds, wiringPort } from "./controlWiring";

it("adds a drive from the matching ports and rejects an output that already probes", () => {
  const document = exampleComposition();
  const ports = { source: partNode("drive-out"), sourceHandle: wiringPort.analogOut,
    target: carrierNode(1), targetHandle: wiringPort.drive };
  const intent = connectionIntent(document, [0, 1], ports);
  expect(intent).toEqual({ kind: "lines", line: { id: "drive-2", kind: "drive", carrier: 1, terminal: "drive-out", stages: [] } });
  if (!intent) throw new Error("drive connection required");
  const next = applyConnection(document, intent);
  expect(next.selection).toEqual({ kind: "lines", id: "drive-2" });
  expect(lineEnds(next.document.lines[3])).toEqual([{ node: ports.source, handle: ports.sourceHandle }, { node: ports.target, handle: ports.targetHandle }]);
  expect(connectionIntent(document, [0, 1], { ...ports, source: partNode("probe-out") })).toBeUndefined();
  expect(connectionIntent(document, [0], ports)).toBeUndefined();
});

it("completes a drafted return line without changing its ID or stages", () => {
  const document = exampleComposition();
  document.lines[2] = { ...document.lines[2], terminal: "" };
  const intent = connectionIntent(document, [0], { source: carrierNode(0), sourceHandle: wiringPort.returnOut,
    target: partNode("readout-in"), targetHandle: wiringPort.returnIn });
  if (!intent) throw new Error("return connection required");
  const next = applyConnection(document, intent);
  expect(next.document.lines).toHaveLength(3);
  expect(next.document.lines[2]).toEqual({ id: "return", kind: "return", carrier: 0, terminal: "readout-in", stages: ["cable"] });
});

it("routes feedback from an input or discriminator into a sequencer or output", () => {
  const document = exampleComposition();
  const ports = { source: partNode("discriminator"), sourceHandle: wiringPort.feedbackOut,
    target: partNode("drive-out"), targetHandle: wiringPort.feedbackIn };
  const intent = connectionIntent(document, [0], ports);
  if (!intent) throw new Error("feedback connection required");
  const next = applyConnection(document, intent);
  expect(next.selection).toEqual({ kind: "wires", id: "feedback-2" });
  expect(wireEnds(next.document.wires[1])).toEqual([{ node: ports.source, handle: ports.sourceHandle }, { node: ports.target, handle: ports.targetHandle }]);
  expect(connectionIntent(document, [0], { ...ports, target: partNode("readout-in") })).toBeUndefined();
  expect(connectionIntent(document, [0], { ...ports, targetHandle: wiringPort.drive })).toBeUndefined();
});
