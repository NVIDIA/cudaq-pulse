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

it("assigns component references of the right kind without overwriting an occupied single input", () => {
  const document = exampleComposition();
  const output = document.parts.find(part => part.id === "drive-out");
  if (!output) throw new Error("output required");
  delete output.fields.memory;
  const ports = {
    source: partNode("memory"), sourceHandle: wiringPort.referenceOut,
    target: partNode(output.id), targetHandle: wiringPort.referenceIn,
  };
  expect(connectionIntent(document, [0], { ...ports, source: partNode("adc") })).toBeUndefined();
  const intent = connectionIntent(document, [0], ports);
  if (!intent) throw new Error("memory reference required");
  const next = applyConnection(document, intent);
  expect(next.selection).toEqual({ kind: "parts", id: output.id });
  expect(next.document.parts.find(part => part.id === output.id)?.fields.memory).toBe("memory");
  expect(next.document.lines).toBe(document.lines);
  expect(next.document.wires).toBe(document.wires);
  expect(output.fields.memory).toBeUndefined();

  next.document.parts.push({ id: "other-memory", kind: "Memory", fields: {} });
  expect(connectionIntent(next.document, [0], { ...ports, source: partNode("other-memory") })).toBeUndefined();
});

it("appends DACs to the output in wiring order without duplicating a reference", () => {
  const document = exampleComposition();
  const ports = {
    source: partNode("probe-dac"), sourceHandle: wiringPort.referenceOut,
    target: partNode("drive-out"), targetHandle: wiringPort.referenceIn,
  };
  const intent = connectionIntent(document, [0], ports);
  if (!intent) throw new Error("DAC reference required");
  const next = applyConnection(document, intent).document;
  const duplicate = connectionIntent(next, [0], ports);
  if (!duplicate) throw new Error("existing DAC reference required");
  const final = applyConnection(next, duplicate).document;
  expect(final.parts.find(part => part.id === "drive-out")?.fields.dacs).toEqual(["drive-dac", "probe-dac"]);
});
