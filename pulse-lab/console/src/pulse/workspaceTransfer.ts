// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

export const workspaceFormat = "cudaq-pulse.lab.workspace/1";
export const nativeWorkspaceTransferLimit = 4 * 1024 * 1024;
export const recordedRunTransferLimit = 32 * 1024 * 1024;

export interface WorkspaceRecord {
  key: string;
  value: unknown;
}

export interface WorkspaceBundle {
  format: typeof workspaceFormat;
  name: string;
  default_recipe?: string;
  files: Array<{ path: string; text: string; revision: string }>;
  history?: WorkspaceRecord[];
  opening_run?: { id: string; point?: number };
}

export interface WorkspaceExport {
  bundle: WorkspaceBundle;
  omitted: string[];
}

const utf8 = new TextEncoder();

export function isWorkspacePath(value: unknown): value is string {
  return typeof value === "string" && !value.includes("\\") && !/\p{Surrogate}/u.test(value) &&
    !value.split("/").some(part => !part || part.startsWith(".") || Array.from(part).some(char => char.charCodeAt(0) < 32));
}

export function readWorkspaceBundle(value: unknown): WorkspaceBundle {
  const bundle = value as Partial<WorkspaceBundle> | null;
  if (!bundle || bundle.format !== workspaceFormat || typeof bundle.name !== "string" || !bundle.name.trim() ||
      bundle.name.includes("\0") || /\p{Surrogate}/u.test(bundle.name) || !Array.isArray(bundle.files)) {
    throw new Error("Choose a Pulse Lab workspace bundle.");
  }
  const paths = new Set<string>();
  for (const input of bundle.files) {
    if (!isWorkspacePath(input?.path)) {
      throw new Error("Workspace bundles require visible, project-relative paths.");
    }
    const path = input.path;
    if (path.toLowerCase() === "pulse-lab.json" || paths.has(path)) throw new Error("Duplicate or reserved workspace path: " + input.path + ".");
    if (typeof input.text !== "string" || input.text.includes("\0") || /\p{Surrogate}/u.test(input.text) ||
        utf8.encode(input.text).byteLength > 2 * 1024 * 1024 ||
        typeof input.revision !== "string" || !/^[a-f0-9]{64}$/.test(input.revision)) {
      throw new Error("Invalid workspace file or revision: " + input.path + ".");
    }
    paths.add(path);
  }
  if (bundle.history !== undefined && (!Array.isArray(bundle.history) || bundle.history.some(entry =>
    !entry || typeof entry.key !== "string" || !Object.prototype.hasOwnProperty.call(entry, "value")))) {
    throw new Error("The workspace bundle contains invalid browser history.");
  }
  if (bundle.default_recipe !== undefined &&
      (typeof bundle.default_recipe !== "string" || !bundle.default_recipe.endsWith(".lab.json") ||
        !bundle.files.some(input => input.path === bundle.default_recipe))) {
    throw new Error("The default experiment is missing from the workspace bundle.");
  }
  const opening = bundle.opening_run;
  if (opening !== undefined && (!opening || typeof opening.id !== "string" ||
      !/^[a-f0-9-]{36}$/.test(opening.id) ||
      opening.point !== undefined && (!Number.isSafeInteger(opening.point) || opening.point < 0) ||
      !bundle.history?.some(record => record.key === `job/${opening.id}`))) {
    throw new Error("The workspace bundle is missing its opening recording.");
  }
  return bundle as WorkspaceBundle;
}

export async function workspaceBundleFromFile(file: File) {
  const text = new TextDecoder("utf-8", { fatal: true }).decode(await file.arrayBuffer());
  let data: unknown;
  try { data = JSON.parse(text); }
  catch { throw new Error("Choose a readable Pulse Lab workspace JSON bundle."); }
  return readWorkspaceBundle(data);
}
