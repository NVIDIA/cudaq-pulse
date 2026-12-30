// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { AxisKind, Spacing, SweepAxis } from "./sweepData";

export interface AxisDraft {
  id: number;
  initial: SweepAxis;
  name: string;
  label: string;
  unit: string;
  analysisRole?: SweepAxis["analysis_role"];
  type: AxisKind;
  spacing: Spacing;
  start: string;
  stop: string;
  count: string;
  values: string;
}

export interface SweepEditBase { revision: string }

export interface SweepDraft {
  revision: string;
  axes: AxisDraft[];
}

const storageKey = "pulse-console.sweep-drafts.v1";
const drafts = new Map<string, SweepDraft>();
const editBases = new Map<string, SweepEditBase>();
const listeners = new Set<() => void>();
const keyFor = (workspace: string, path: string) => JSON.stringify([workspace, path]);
let loaded = false;

function guardUnsavedDrafts(event: BeforeUnloadEvent) {
  event.preventDefault();
  event.returnValue = "";
}

function updateUnloadGuard() {
  if (drafts.size) window.addEventListener("beforeunload", guardUnsavedDrafts);
  else window.removeEventListener("beforeunload", guardUnsavedDrafts);
}

export function restoreSweepDrafts() {
  if (loaded || typeof window === "undefined") return;
  loaded = true;
  try {
    const entries: unknown = JSON.parse(window.sessionStorage.getItem(storageKey) ?? "[]");
    if (Array.isArray(entries)) {
      for (const entry of entries) {
        if (!Array.isArray(entry)) continue;
        const [key, draft] = entry;
        if (typeof key === "string" && typeof draft?.revision === "string" && Array.isArray(draft.axes)) {
          drafts.set(key, draft);
        }
      }
    }
  } catch {
    // Keeping drafts in memory supports navigation when session storage is unavailable.
  }
  updateUnloadGuard();
}

function writeSession() {
  try {
    if (drafts.size) window.sessionStorage.setItem(storageKey, JSON.stringify([...drafts]));
    else window.sessionStorage.removeItem(storageKey);
  } catch {
    // Retain the draft and unload guard for this page when storage is unavailable.
  }
  updateUnloadGuard();
  for (const listener of listeners) listener();
}

export function subscribeSweepDrafts(listener: () => void) {
  listeners.add(listener);
  return () => { listeners.delete(listener); };
}

export function readSweepDraft(workspace: string, path: string) {
  restoreSweepDrafts();
  return drafts.get(keyFor(workspace, path));
}

export function saveSweepDraft(workspace: string, path: string, draft: SweepDraft) {
  restoreSweepDrafts();
  drafts.set(keyFor(workspace, path), draft);
  writeSession();
}

export function deleteSweepDraft(workspace: string, path: string, expected: SweepDraft) {
  restoreSweepDrafts();
  const key = keyFor(workspace, path);
  if (drafts.get(key) !== expected) return;
  drafts.delete(key);
  writeSession();
}

/** Edits on the same saved revision share a base that advances only on a successful local save. */
export function sweepEditBase(workspace: string, path: string, revision: string): SweepEditBase {
  const key = keyFor(workspace, path);
  const current = editBases.get(key);
  if (current?.revision === revision) return current;
  const next = { revision };
  editBases.set(key, next);
  return next;
}
