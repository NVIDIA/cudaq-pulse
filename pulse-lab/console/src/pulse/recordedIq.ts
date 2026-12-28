// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

export type IqSample = [i: number, q: number, level: number];

interface ReadoutWindow {
  readout: number;
  qudit: number;
  iteration: number[];
  start_ns: number;
  end_ns: number;
}

export interface IqRecording {
  format: "cudaq-pulse.lab.iq-recording/1";
  origin: { id: string; input_revision: string; adapter: "python" | "rust"; created_at: string; name: string; target: string };
  point: { index: number; point: Record<string, unknown>; display_point: Record<string, unknown>; metrics: Record<string, unknown> };
  artifact: { text: string; revision: string };
}

const finite = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value);
const index = (value: unknown): value is number => finite(value) && Number.isSafeInteger(value) && value >= 0;
const object = (value: unknown): value is Record<string, unknown> => Boolean(value && typeof value === "object" && !Array.isArray(value));
const digest = (value: unknown): value is string => typeof value === "string" && /^[a-f0-9]{64}$/.test(value);
const label = (value: unknown): value is string => typeof value === "string" && value.trim().length > 0;

export function decodeIqSamples(text: string) {
  try {
    const data: unknown = JSON.parse(text);
    if (!object(data)) return;
    const { format, measurements, shots } = data;
    if (format !== "pulse-lab.readout-iq/1" || !Array.isArray(measurements) || !Array.isArray(shots)) return;
    const windows = measurements.every(item => object(item) && index(item.readout) && index(item.qudit) &&
      Array.isArray(item.iteration) && item.iteration.every(index) && finite(item.start_ns) && finite(item.end_ns) && item.end_ns >= item.start_ns);
    const validShot = shots.every(row => Array.isArray(row) && row.length === measurements.length && row.every(value =>
      value === null || Array.isArray(value) && value.length === 3 && finite(value[0]) && finite(value[1]) && index(value[2])));
    if (windows && validShot) return { measurements: measurements as ReadoutWindow[], shots: shots as Array<Array<IqSample | null>> };
  } catch { /* Keep the artifact downloadable even if it cannot be plotted. */ }
}

export function validateIqRecording(value: unknown) {
  if (!object(value) || value.format !== "cudaq-pulse.lab.iq-recording/1" ||
      !object(value.metadata) || !object(value.artifact)) {
    throw new Error("Choose a Pulse Lab I/Q recording.");
  }
  const { metadata, artifact } = value;
  const bytes = new TextEncoder();
  if (typeof metadata.text !== "string" || !digest(metadata.revision) || bytes.encode(metadata.text).byteLength > 128 * 1024) {
    throw new Error("The I/Q recording metadata is invalid or exceeds 128 KiB.");
  }
  const selected: unknown = JSON.parse(metadata.text);
  if (!object(selected) || !object(selected.origin) || !object(selected.point) || selected.artifact_revision !== artifact.revision) {
    throw new Error("The I/Q recording is missing its recorded point.");
  }
  const { origin, point } = selected;
  if (typeof origin.id !== "string" || !/^[a-f0-9]{32}$/.test(origin.id) || !digest(origin.input_revision) ||
      (origin.adapter !== "python" && origin.adapter !== "rust") || !label(origin.name) || !label(origin.target) ||
      typeof origin.created_at !== "string" || !Number.isFinite(Date.parse(origin.created_at)) ||
      !index(point.index) || !object(point.point) || !object(point.display_point) || !object(point.metrics)) {
    throw new Error("The recording is missing its SDK run and point metadata.");
  }
  if (typeof artifact.text !== "string" || !digest(artifact.revision) ||
      bytes.encode(artifact.text).byteLength > 2 * 1024 * 1024 || !decodeIqSamples(artifact.text)) {
    throw new Error("The recording requires a valid SDK I/Q artifact of up to 2 MiB.");
  }
  const recording: IqRecording = {
    format: value.format,
    origin: { id: origin.id, input_revision: origin.input_revision, adapter: origin.adapter, name: origin.name,
      target: origin.target, created_at: origin.created_at },
    point: { index: point.index, point: point.point, display_point: point.display_point, metrics: point.metrics },
    artifact: { text: artifact.text, revision: artifact.revision },
  };
  return { recording, metadata: { text: metadata.text, revision: metadata.revision } };
}
