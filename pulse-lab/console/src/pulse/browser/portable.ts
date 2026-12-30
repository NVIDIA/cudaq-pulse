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

export const shareLinkLimit = 6000;
export const starterExampleShare = "starter-example";
const shareEncoder = new TextEncoder();
const shareDecoder = new TextDecoder("utf-8", { fatal: true });

export function encodeShare(value: string) {
  const bytes = shareEncoder.encode(value);
  if (bytes.length > shareLinkLimit) return undefined;
  let binary = "";
  for (let i = 0; i < bytes.length; i++) binary += String.fromCharCode(bytes[i]);
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

export function decodeShare(value: string) {
  if (value.length > Math.ceil(shareLinkLimit * 4 / 3) || !/^[A-Za-z0-9_-]+$/.test(value)) throw new Error("The Pulse Lab share link is invalid.");
  const decoded = atob(value.replace(/-/g, "+").replace(/_/g, "/"));
  const bytes = new Uint8Array(decoded.length);
  for (let i = 0; i < decoded.length; i++) bytes[i] = decoded.charCodeAt(i);
  return shareDecoder.decode(bytes);
}
