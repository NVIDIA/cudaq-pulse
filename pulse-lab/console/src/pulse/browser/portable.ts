// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { Recipe } from "../../components/sweeps/sweepData";

export interface PythonCaptureProvenance {
  source_revision: string;
  device_revision?: string;
  imports?: { path: string; revision: string }[];
  cpython?: string;
  pyodide?: string;
  packed_schema?: "1.1";
}

export interface PortableExperiment {
  format: "cudaq-pulse.lab.experiment/1";
  recipe: Recipe;
  source: string;
  target?: string;
  inventory?: string;
  electronics?: string;
  python_capture?: PythonCaptureProvenance;
}

export function validPythonCapture(value: unknown): value is PythonCaptureProvenance {
  const capture = value as Partial<PythonCaptureProvenance> | null;
  const revision = (value: unknown) => typeof value === "string" && /^[a-f0-9]{64}$/.test(value);
  const version = (value: unknown) => value === undefined || typeof value === "string" &&
    value.length <= 32 && /^[\w.-]+$/.test(value);
  return Boolean(capture && revision(capture.source_revision) &&
    (capture.device_revision === undefined || revision(capture.device_revision)) &&
    (capture.imports === undefined || Array.isArray(capture.imports) && capture.imports.length <= 36 &&
      capture.imports.every(input => input && typeof input.path === "string" && input.path.length <= 512 && revision(input.revision))) &&
    version(capture.cpython) && version(capture.pyodide) &&
    (capture.packed_schema === undefined || capture.packed_schema === "1.1"));
}

export function portableExperiment(value: unknown): PortableExperiment {
  const document = value as Partial<PortableExperiment> | null;
  const routine = document?.recipe?.routine;
  if (!document || document.format !== "cudaq-pulse.lab.experiment/1" ||
      typeof document.source !== "string" || (routine?.kind !== "mlir" && (routine?.kind !== "visual" || routine.options?.language !== "mlir")) ||
      !document.recipe?.name?.trim() || (document.recipe.backend && document.recipe.backend !== "simulator") ||
      (document.target !== undefined && typeof document.target !== "string") ||
      (document.inventory !== undefined && typeof document.inventory !== "string") ||
      (document.electronics !== undefined && typeof document.electronics !== "string") ||
      (document.python_capture !== undefined && !validPythonCapture(document.python_capture)) ||
      (routine.options?.control_composition !== undefined && document.electronics === undefined)) {
    throw new Error("Choose a Pulse Lab bundle containing a visual or Pulse MLIR program and its simulation recipe.");
  }
  return document as PortableExperiment;
}

/** The longest share link payload, in characters, that the Share dialog writes. */
export const shareLinkLimit = 16_384;
/** The largest document a share link may expand to, matching the bundle limit. */
export const sharedDocumentLimit = 5 * 1024 * 1024;
/** Links written before versioned links carried up to 6,000 bytes of plain JSON. */
const legacyShareLimit = 6000;
const shareVersion = 2;
export const starterExampleShare = "starter-example";
const shareEncoder = new TextEncoder();
const shareDecoder = new TextDecoder("utf-8", { fatal: true });
const invalidShare = () => new Error("The Pulse Lab share link is invalid.");
class SharedDocumentTooLarge extends Error {}

function toBase64Url(bytes: Uint8Array) {
  let binary = "";
  for (let i = 0; i < bytes.length; i++) binary += String.fromCharCode(bytes[i]);
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function fromBase64Url(value: string) {
  if (!/^[A-Za-z0-9_-]+$/.test(value) || value.length % 4 === 1) throw invalidShare();
  const decoded = atob(value.replace(/-/g, "+").replace(/_/g, "/"));
  const bytes = new Uint8Array(decoded.length);
  for (let i = 0; i < decoded.length; i++) bytes[i] = decoded.charCodeAt(i);
  return bytes;
}

async function transform(bytes: Uint8Array, stream: TransformStream<Uint8Array, Uint8Array>, limit = Infinity) {
  const reader = new ReadableStream<Uint8Array>({
    start(controller) { controller.enqueue(bytes); controller.close(); },
  }).pipeThrough(stream).getReader();
  const chunks: Uint8Array[] = [];
  let size = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    size += value.length;
    if (size > limit) {
      await reader.cancel();
      throw new SharedDocumentTooLarge("The Pulse Lab share link expands past the 5 MiB bundle limit.");
    }
    chunks.push(value);
  }
  const joined = new Uint8Array(size);
  let offset = 0;
  for (const chunk of chunks) { joined.set(chunk, offset); offset += chunk.length; }
  return joined;
}

/**
 * The share link payload of a document: its format version, a dot, and its
 * UTF-8 bytes compressed with raw DEFLATE in unpadded base64url. Undefined when
 * the payload would be longer than `shareLinkLimit`.
 */
export async function encodeShare(value: string) {
  const compressed = await transform(shareEncoder.encode(value),
    new CompressionStream("deflate-raw") as TransformStream<Uint8Array, Uint8Array>);
  const link = `${shareVersion}.${toBase64Url(compressed)}`;
  return link.length > shareLinkLimit ? undefined : link;
}

/** The document of a share link payload, versioned or from a link made before versions. */
export async function decodeShare(value: string) {
  // Check the length first, so an oversized value is never parsed or echoed back.
  if (value.length > shareLinkLimit) throw invalidShare();
  const versioned = /^(\d{1,3})\.(.*)$/s.exec(value);
  if (!versioned) {
    // Links made before versions hold the document's plain UTF-8 bytes, in base64url, which has no ".".
    if (value.includes(".") || value.length > Math.ceil(legacyShareLimit * 4 / 3)) throw invalidShare();
    return decodeText(fromBase64Url(value));
  }
  const version = Number(versioned[1]);
  // Version 1 links were never written with a version prefix.
  if (version < shareVersion) throw invalidShare();
  if (version > shareVersion) {
    throw new Error(`This Pulse Lab share link uses link format ${version}. Open it in a newer Pulse Lab.`);
  }
  const compressed = fromBase64Url(versioned[2]);
  let bytes: Uint8Array;
  try {
    bytes = await transform(compressed,
      new DecompressionStream("deflate-raw") as TransformStream<Uint8Array, Uint8Array>, sharedDocumentLimit);
  } catch (error) {
    if (error instanceof SharedDocumentTooLarge) throw error;
    throw invalidShare();
  }
  return decodeText(bytes);
}

function decodeText(bytes: Uint8Array) {
  try { return shareDecoder.decode(bytes); }
  catch { throw invalidShare(); }
}

/** The hash route of a share link payload: `/s/<version>/<data>`, or the Run view for the starter. */
export function shareRoute(payload: string) {
  if (payload === starterExampleShare) return `/run?${new URLSearchParams({ share: payload })}`;
  const [version, data] = payload.split(/\.(.*)/s);
  return `/s/${version}/${data}`;
}

/**
 * The Run route that opens the share link in *hash*, `#/s/<version>/<data>`,
 * or undefined for any other hash. The rest of the Lab reads the payload from
 * the Run view's `share` parameter.
 */
export function sharedRunHash(hash: string) {
  const link = /^#\/s\/(\d+)\/([A-Za-z0-9_-]+)\/?$/.exec(hash);
  return link ? `#/run?${new URLSearchParams({ share: `${link[1]}.${link[2]}` })}` : undefined;
}
