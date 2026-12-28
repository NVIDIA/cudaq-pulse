// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { ReactNode } from "react";
import type { Composition, Line, PartKind } from "./controlComposition";

export const partGroups: [string, PartKind[]][] = [
  ["Timing", ["Reference", "Sequencer"]],
  ["Converters", ["DAC", "ADC"]],
  ["Signal processing", ["Tones", "Memory", "Discriminator", "DigitalLink", "FineDelay"]],
  ["Endpoints", ["Output", "Input"]],
  ["Analog chain", ["Stage", "Cable", "Attenuator", "Amplifier"]],
];

export const partHints: Record<PartKind, string> = {
  Reference: "Shared clock source",
  Sequencer: "Issues timed instructions",
  DAC: "Samples waveforms out",
  ADC: "Digitizes the return",
  Tones: "Tracks carrier tone state",
  Memory: "Stores waveform samples",
  Discriminator: "Classifies readout results",
  DigitalLink: "Carries feedback bits",
  FineDelay: "Sub-sample timing trim",
  Output: "Drives a carrier line",
  Input: "Receives a return line",
  Stage: "Generic analog stage",
  Cable: "Adds delay and loss",
  Attenuator: "Fixed attenuation",
  Amplifier: "Gain with delay",
};

const accents: Partial<Record<PartKind, string>> = {
  Output: "--pl-sig-drive",
  Input: "--pl-sig-probe", ADC: "--pl-sig-probe",
  Sequencer: "--pl-sig-feedback", Discriminator: "--pl-sig-feedback", DigitalLink: "--pl-sig-feedback",
  Reference: "--pl-sig-control", Tones: "--pl-sig-control", FineDelay: "--pl-sig-control",
  DAC: "--pl-sig-acquire", Memory: "--pl-sig-acquire",
};

export const partAccent = (kind: PartKind) => `var(${accents[kind] ?? "--pl-sig-wait"})`;

const finite = (value: unknown) => typeof value === "number" && Number.isFinite(value) ? value : undefined;
const rounded = (value: number) => Number(value.toPrecision(4));
export const formatDelayNs = (value: number) => `${Number(value.toPrecision(6))} ns`;

export function dacBadge(fields: Record<string, unknown>) {
  const rate = finite(fields.rate_ghz);
  const grid = Math.max(1, Math.round(finite(fields.grid_samples) ?? 1));
  return `${rate === undefined ? "—" : rounded(rate)} GS/s · grid ${grid}`;
}

export function dacGridNs(fields: Record<string, unknown>) {
  const rate = finite(fields.rate_ghz);
  const grid = Math.max(1, Math.round(finite(fields.grid_samples) ?? 1));
  return rate !== undefined && rate > 0 ? rounded(grid / rate) : undefined;
}

const delayFields = [["delay_ns", "delay"], ["latency_ns", "latency"], ["pipeline_ns", "pipeline"]] as const;

export function partDelayBadge(fields: Record<string, unknown>) {
  for (const [name, title] of delayFields) {
    const value = finite(fields[name]);
    if (value !== undefined) return `${title} ${formatDelayNs(value)}`;
  }
  return undefined;
}

export function wireDelayNs(document: Composition, wire: string) {
  const found = document.measurements.find(item => item.kind === "wire" && item.wire === wire && finite(item.ns) !== undefined);
  return found?.ns ?? undefined;
}

export function lineDelayBadges(document: Composition, line: Line) {
  const kind = line.kind === "return" ? "round_trip" : line.kind === "probe" ? "probe" : undefined;
  if (!kind || line.carrier === null) return [];
  return document.measurements.flatMap(item => item.kind === kind && item.carrier === line.carrier && finite(item.ns) !== undefined
    ? [`${kind === "probe" ? "probe" : "round trip"} ${formatDelayNs(item.ns as number)}`] : []);
}

const paths: Record<PartKind, ReactNode> = {
  Reference: <><circle cx="10" cy="10" r="6.5" /><path d="M10 6v4l2.8 1.8" /></>,
  Sequencer: <path d="M4 5.5h12M4 10h8M4 14.5h10M2 5.5h.01M2 10h.01M2 14.5h.01" />,
  DAC: <path d="M2.5 15.5h3v-4h3v-5h3v3h3v-5h3" />,
  ADC: <><path d="M2.5 10c1.6-5 3.4-5 5 0s3.4 5 5 0" /><path d="M14.5 10h.01M17 10h.01" /></>,
  Tones: <path d="M2 10q1.5-5 3 0t3 0t3 0t3 0t3 0" />,
  Memory: <><rect x="5" y="4" width="10" height="12" rx="1.5" /><path d="M2.5 7h2.5M2.5 10h2.5M2.5 13h2.5M15 7h2.5M15 10h2.5M15 13h2.5" /></>,
  Discriminator: <><path d="M3 15L17 5" strokeDasharray="2 2" /><circle cx="6" cy="6" r="1.6" /><circle cx="14" cy="14" r="1.6" /></>,
  DigitalLink: <path d="M2 14h3V6h4v8h3V6h3v8h3" />,
  FineDelay: <path d="M3 4v12M7 7v6M10 8.5v3M13 7v6M17 4v12" />,
  Output: <><rect x="2.5" y="5" width="8" height="10" rx="1.5" /><path d="M10.5 10h7M14.5 7l3 3-3 3" /></>,
  Input: <><rect x="9.5" y="5" width="8" height="10" rx="1.5" /><path d="M2.5 10h7M6.5 7l3 3-3 3" /></>,
  Stage: <><rect x="3" y="5" width="14" height="10" rx="2" /><path d="M6 10q2-3 4 0t4 0" /></>,
  Cable: <path d="M2.5 14c4 0 3-8 7.5-8s3.5 8 7.5 8" />,
  Attenuator: <path d="M2 10h3l1.3-3.5 2.5 7 2.5-7 2.5 7L15 10h3" />,
  Amplifier: <path d="M4 4v12l12-6zM2 10h2M16 10h2" />,
};

export function PartGlyph({ kind }: { kind: PartKind }) {
  return <svg aria-hidden="true" width="20" height="20" viewBox="0 0 20 20" fill="none" stroke="currentColor"
    strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round">{paths[kind]}</svg>;
}
