// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useSyncExternalStore } from "react";
import { toast } from "./toast";

/**
 * App-wide undo history for direct-manipulation edits (timeline drags, wiring, scrubbed fields,
 * sweep axes). Text editors keep their own undo; this stack holds structured edits only.
 */
export interface HistoryEntry {
  label: string;
  /** Returning false leaves an entry on its current stack. */
  undo: () => boolean | void;
  redo: () => boolean | void;
  /** Entries with the same key pushed within the merge window collapse into one step. */
  mergeKey?: string;
}

interface Stored extends HistoryEntry { at: number }

const MERGE_WINDOW_MS = 700;
const LIMIT = 200;
let past: Stored[] = [];
let future: Stored[] = [];
let snapshot = { canUndo: false, canRedo: false, undoLabel: "", redoLabel: "", size: 0 };
const listeners = new Set<() => void>();

function publish() {
  snapshot = {
    canUndo: past.length > 0, canRedo: future.length > 0,
    undoLabel: past[past.length - 1]?.label ?? "", redoLabel: future[future.length - 1]?.label ?? "", size: past.length,
  };
  listeners.forEach(listener => listener());
}

export const history = {
  push(entry: HistoryEntry) {
    const now = Date.now();
    const last = past[past.length - 1];
    if (entry.mergeKey && last?.mergeKey === entry.mergeKey && now - last.at < MERGE_WINDOW_MS) {
      past[past.length - 1] = { ...last, redo: entry.redo, label: entry.label, at: now };
    } else {
      past = [...past.slice(-(LIMIT - 1)), { ...entry, at: now }];
    }
    future = [];
    publish();
  },
  undo() {
    const entry = past[past.length - 1];
    if (!entry || entry.undo() === false) return false;
    past = past.slice(0, -1);
    future = [...future, entry];
    publish();
    toast({ message: `Undid ${entry.label}`, action: { label: "Redo", run: () => history.redo() } });
    return true;
  },
  redo() {
    const entry = future[future.length - 1];
    if (!entry || entry.redo() === false) return false;
    future = future.slice(0, -1);
    past = [...past, { ...entry, at: 0 }];
    publish();
    toast({ message: `Redid ${entry.label}` });
    return true;
  },
  clear(prefix?: string) {
    past = prefix ? past.filter(entry => !entry.mergeKey?.startsWith(prefix)) : [];
    future = prefix ? future.filter(entry => !entry.mergeKey?.startsWith(prefix)) : [];
    publish();
  },
  subscribe(listener: () => void) {
    listeners.add(listener);
    return () => { listeners.delete(listener); };
  },
  snapshot: () => snapshot,
};

export function useHistory() {
  return useSyncExternalStore(history.subscribe, history.snapshot, history.snapshot);
}

/**
 * Record a state transition and apply it. `apply` receives the value to install, so undo and redo
 * reuse the same setter the component already has.
 */
export function recordChange<T>(label: string, before: T, after: T, apply: (value: T) => boolean | void, mergeKey?: string) {
  history.push({ label, mergeKey, undo: () => apply(before), redo: () => apply(after) });
  apply(after);
}
