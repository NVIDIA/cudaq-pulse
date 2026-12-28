// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { Connection } from "reactflow";
import { nextId, partFields, type Composition, type Line, type LineKind, type Part, type Wire } from "./controlComposition";

export type WiringSelection = { kind: "parts" | "lines" | "wires"; id: string };

export const partNode = (id: string) => `part:${encodeURIComponent(id)}`;
export const carrierNode = (id: number) => `carrier:${id}`;

export const wiringPort = {
  analogOut: "analog-out", drive: "drive-in", probe: "probe-in", returnOut: "return-out", returnIn: "return-in",
  feedbackOut: "feedback-out", feedbackIn: "feedback-in", referenceOut: "reference-out", referenceIn: "reference-in",
} as const;

type End = { node: string; handle: string };

export function lineEnds(line: Line): [End, End] | undefined {
  if (line.carrier === null || !line.terminal) return undefined;
  const end = partNode(line.terminal);
  const carrier = carrierNode(line.carrier);
  return line.kind === "return"
    ? [{ node: carrier, handle: wiringPort.returnOut }, { node: end, handle: wiringPort.returnIn }]
    : [{ node: end, handle: wiringPort.analogOut }, { node: carrier, handle: wiringPort[line.kind] }];
}

export function wireEnds(wire: Wire): [End, End] | undefined {
  if (!wire.source || !wire.target) return undefined;
  return [{ node: partNode(wire.source), handle: wiringPort.feedbackOut }, { node: partNode(wire.target), handle: wiringPort.feedbackIn }];
}

function matchCarrier(node: string | null, carriers: number[]) {
  return carriers.find(carrier => carrierNode(carrier) === node);
}

type ConnectionIntent = { kind: "lines"; line: Line } | { kind: "wires"; wire: Wire } | { kind: "parts"; part: Part };

function referenceConnection(provided: Part, consumer: Part): ConnectionIntent | undefined {
  if (provided.id === consumer.id) return undefined;
  const field = partFields[consumer.kind].find(field =>
    (field.type === "ref" || field.type === "refs") && field.kinds.includes(provided.kind));
  if (!field || (field.type !== "ref" && field.type !== "refs")) return undefined;

  const current = consumer.fields[field.name];
  if (field.type === "ref" && typeof current === "string" && current && current !== provided.id) return undefined;
  const entries = Array.isArray(current) ? current : [];
  const next = field.type === "refs" ? [...new Set([...entries, provided.id])] : provided.id;
  return { kind: "parts", part: { ...consumer, fields: { ...consumer.fields, [field.name]: next } } };
}

function linkLine(document: Composition, kind: LineKind, terminal: Part, carrier: number): ConnectionIntent | undefined {
  const current = document.lines.find(line => line.kind === kind && line.carrier === carrier);
  if (current?.terminal && current.terminal !== terminal.id) return undefined;
  if (kind !== "return" && document.lines.some(line => line.terminal === terminal.id && line.kind !== kind)) return undefined;
  const companion = document.lines.find(line => line.carrier === carrier
    && (kind === "probe" && line.kind === "return" || kind === "return" && line.kind === "probe"));
  const otherSequencer = document.parts.find(part => part.id === companion?.terminal)?.fields.sequencer;
  if (otherSequencer && terminal.fields.sequencer && otherSequencer !== terminal.fields.sequencer) return undefined;
  return { kind: "lines", line: { id: current?.id ?? nextId(kind, document), kind, terminal: terminal.id,
    carrier, stages: current?.stages ?? [] } };
}

export function connectionIntent(document: Composition, carriers: number[], connection: Connection): ConnectionIntent | undefined {
  const { source, target, sourceHandle, targetHandle } = connection;
  const sourcePart = document.parts.find(part => partNode(part.id) === source);
  const targetPart = document.parts.find(part => partNode(part.id) === target);
  if (sourceHandle === wiringPort.referenceOut && targetHandle === wiringPort.referenceIn && sourcePart && targetPart) {
    return referenceConnection(sourcePart, targetPart);
  }
  if (sourceHandle === wiringPort.analogOut && sourcePart?.kind === "Output") {
    const carrier = matchCarrier(target, carriers);
    if (carrier !== undefined && (targetHandle === wiringPort.drive || targetHandle === wiringPort.probe)) {
      return linkLine(document, targetHandle === wiringPort.drive ? "drive" : "probe", sourcePart, carrier);
    }
  }
  if (sourceHandle === wiringPort.returnOut && targetHandle === wiringPort.returnIn && targetPart?.kind === "Input") {
    const carrier = matchCarrier(source, carriers);
    if (carrier !== undefined) return linkLine(document, "return", targetPart, carrier);
  }
  if (sourceHandle === wiringPort.feedbackOut && targetHandle === wiringPort.feedbackIn
    && (sourcePart?.kind === "Input" || sourcePart?.kind === "Discriminator")
    && (targetPart?.kind === "Sequencer" || targetPart?.kind === "Output")) {
    const current = document.wires.find(wire => wire.source === sourcePart.id && wire.target === targetPart.id);
    const draft = document.wires.find(wire => !wire.source && !wire.target);
    return { kind: "wires", wire: current ?? { id: draft?.id ?? nextId("feedback", document),
      source: sourcePart.id, target: targetPart.id, ...(draft?.via ? { via: draft.via } : {}) } };
  }
  return undefined;
}

export function applyConnection(document: Composition, intent: ConnectionIntent): { document: Composition; selection: WiringSelection } {
  if (intent.kind === "parts") {
    const { part } = intent;
    return {
      document: { ...document, parts: document.parts.map(existing => existing.id === part.id ? part : existing) },
      selection: { kind: "parts", id: part.id },
    };
  }
  if (intent.kind === "lines") {
    const { line } = intent;
    const lines = document.lines.some(item => item.id === line.id)
      ? document.lines.map(item => item.id === line.id ? line : item) : [...document.lines, line];
    return { document: { ...document, lines }, selection: { kind: "lines", id: line.id } };
  }
  const { wire } = intent;
  const wires = document.wires.some(item => item.id === wire.id)
    ? document.wires.map(item => item.id === wire.id ? wire : item) : [...document.wires, wire];
  return { document: { ...document, wires }, selection: { kind: "wires", id: wire.id } };
}
