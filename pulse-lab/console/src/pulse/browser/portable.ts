// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { Recipe, SweepAxis } from "../../components/sweeps/sweepData";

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

/** What a browser Python capture was made from, so that it can be made again. */
export interface PythonCaptureSettings {
  /** The kernel's workspace path. */
  path: string;
  /** The workspace paths of the Python device profile and inventory, when used. */
  device?: string;
  inventory?: string;
  bindings?: Record<string, number>;
  recipe?: { target: string; axes: SweepAxis[]; projection?: "transmon" | "cat" | "neutral_atom"; metricLevel: number; dt: number };
}

export interface SharedFailure {
  stage: "compile" | "run";
  message: string;
}

/**
 * A shared experiment: the Python source a capture was made from, when there
 * is one, or else the Pulse MLIR; the recipe and device documents; and, when
 * the sender's last compile or run of it failed, that failure.
 */
export interface SharedExperiment {
  format: "cudaq-pulse.lab.share/2";
  experiment: Omit<PortableExperiment, "source"> & { source?: string };
  python?: { settings: PythonCaptureSettings; files: { path: string; text: string }[] };
  failure?: SharedFailure;
}

const sharedFileLimit = 36;
const failureLimit = 8 * 1024;
const projections = new Set(["transmon", "cat", "neutral_atom"]);

/** Whether *value* is a Python capture's settings whose files are all among *files*. */
export function validCaptureSettings(value: unknown, files: ReadonlySet<string>): value is PythonCaptureSettings {
  const settings = value as Partial<PythonCaptureSettings> | null;
  const inFiles = (path: unknown) => path === undefined || typeof path === "string" && files.has(path);
  const recipe = settings?.recipe;
  return Boolean(settings && typeof settings.path === "string" && files.has(settings.path) &&
    inFiles(settings.device) && inFiles(settings.inventory) &&
    (settings.bindings === undefined || typeof settings.bindings === "object" && settings.bindings !== null &&
      !Array.isArray(settings.bindings) &&
      Object.values(settings.bindings).every(number => typeof number === "number" && Number.isFinite(number))) &&
    (recipe === undefined || typeof recipe === "object" && recipe !== null && typeof recipe.target === "string" &&
      Array.isArray(recipe.axes) && Number.isFinite(recipe.metricLevel) && Number.isFinite(recipe.dt) &&
      (recipe.projection === undefined || projections.has(recipe.projection))));
}

/** The shared experiment in *value*, a `cudaq-pulse.lab.share/2` document, checked. */
export function sharedExperiment(value: unknown): SharedExperiment {
  const document = value as Partial<SharedExperiment> | null;
  const invalid = () => new Error("Choose a Pulse Lab share containing a Python or Pulse MLIR program and its recipe.");
  if (!document || document.format !== "cudaq-pulse.lab.share/2" || !document.experiment) throw invalid();
  const { python, failure } = document;
  const files = Array.isArray(python?.files) ? python.files : undefined;
  if (python !== undefined && (!files?.length || files.length > sharedFileLimit ||
      !files.every(file => file && typeof file.path === "string" && file.path.length <= 512 && typeof file.text === "string") ||
      new Set(files.map(file => file.path)).size !== files.length ||
      !validCaptureSettings(python.settings, new Set(files.map(file => file.path))))) {
    throw invalid();
  }
  if (python === undefined && typeof document.experiment.source !== "string") throw invalid();
  if (document.experiment.source !== undefined && typeof document.experiment.source !== "string") throw invalid();
  // The recipe and device documents are checked as those of an experiment bundle.
  portableExperiment({ ...document.experiment, source: document.experiment.source ?? "" });
  if (failure !== undefined && (!failure || (failure.stage !== "compile" && failure.stage !== "run") ||
      typeof failure.message !== "string" || failure.message.length > failureLimit)) {
    throw invalid();
  }
  return document as SharedExperiment;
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
