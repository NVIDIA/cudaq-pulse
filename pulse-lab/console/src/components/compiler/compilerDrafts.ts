// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { ProjectFile } from "./pulseCompiler";

/** `file` is the saved version the draft started from; `recovered` marks a draft read back after a reload. */
export type Draft = { file: ProjectFile; text: string; recovered?: boolean };

// One session entry per file, so a damaged or oversized draft leaves the others alone.
const prefix = "pulse-console.compiler-draft.v1:";
const keyFor = (workspace: string, path: string) => JSON.stringify([workspace, path]);
const drafts = restore();

function restore() {
  const restored = new Map<string, Draft>();
  try {
    for (let index = 0; index < window.sessionStorage.length; index++) {
      const name = window.sessionStorage.key(index);
      if (!name?.startsWith(prefix)) continue;
      try {
        const key = name.slice(prefix.length);
        const [, path] = JSON.parse(key);
        const { file, text } = JSON.parse(window.sessionStorage.getItem(name) ?? "");
        if (typeof path === "string" && file?.path === path && typeof file.revision === "string" &&
            typeof file.text === "string" && typeof text === "string") {
          restored.set(key, { file, text, recovered: true });
        }
      } catch {
        // Skip a damaged entry; the next edit of that file replaces it.
      }
    }
  } catch {
    // Drafts still last for this page when session storage is unavailable.
  }
  return restored;
}

export const readDraft = (workspace: string, path: string) => drafts.get(keyFor(workspace, path));

export const hasDrafts = () => drafts.size > 0;

export function draftPaths(workspace: string) {
  return [...drafts].flatMap(([key, { file }]) => JSON.parse(key)[0] === workspace ? [file.path] : []);
}

export function keepDraft(workspace: string, file: ProjectFile, text: string) {
  const key = keyFor(workspace, file.path);
  const previous = drafts.get(key);
  drafts.set(key, { file, text, recovered: previous?.recovered && previous.file.revision === file.revision });
  try {
    window.sessionStorage.setItem(prefix + key, JSON.stringify({ file, text }));
  } catch {
    // Storage is full or unavailable. Recover nothing for this file rather than older text.
    try { window.sessionStorage.removeItem(prefix + key); } catch { /* Unavailable. */ }
  }
}

export function dropDraft(workspace: string, path: string) {
  const key = keyFor(workspace, path);
  drafts.delete(key);
  try { window.sessionStorage.removeItem(prefix + key); } catch { /* Unavailable. */ }
}
