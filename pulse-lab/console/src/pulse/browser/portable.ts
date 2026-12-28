// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { Recipe } from "../../components/sweeps/sweepData";

export interface PortableExperiment {
  format: "cudaq-pulse.lab.experiment/1";
  recipe: Recipe;
  source: string;
  target?: string;
  inventory?: string;
  electronics?: string;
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
      (routine.options?.control_composition !== undefined && document.electronics === undefined)) {
    throw new Error("Choose a Pulse Lab bundle containing a visual or Pulse MLIR program and its simulation recipe.");
  }
  return document as PortableExperiment;
}

export const shareLinkLimit = 6000;

export function encodeShare(value: string) {
  const bytes = new TextEncoder().encode(value);
  if (bytes.length > shareLinkLimit) return undefined;
  return btoa(String.fromCharCode(...bytes)).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

export function decodeShare(value: string) {
  if (value.length > Math.ceil(shareLinkLimit * 4 / 3) || !/^[A-Za-z0-9_-]+$/.test(value)) throw new Error("The Pulse Lab share link is invalid.");
  const decoded = atob(value.replace(/-/g, "+").replace(/_/g, "/"));
  return new TextDecoder("utf-8", { fatal: true }).decode(Uint8Array.from(decoded, char => char.charCodeAt(0)));
}
