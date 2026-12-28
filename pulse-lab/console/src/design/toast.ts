// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useSyncExternalStore } from "react";

export interface Toast {
  id: number;
  message: string;
  tone?: "neutral" | "success" | "danger";
  action?: { label: string; run: () => void };
}

let items: Toast[] = [];
let next = 1;
const listeners = new Set<() => void>();
const timers = new Map<number, ReturnType<typeof setTimeout>>();

function publish() { listeners.forEach(listener => listener()); }

export function dismissToast(id: number) {
  items = items.filter(item => item.id !== id);
  clearTimeout(timers.get(id));
  timers.delete(id);
  publish();
}

export function toast(input: Omit<Toast, "id">, duration = 3600) {
  const id = next++;
  items = [...items.slice(-2), { ...input, id }];
  timers.set(id, setTimeout(() => dismissToast(id), duration));
  publish();
  return id;
}

export function useToasts() {
  return useSyncExternalStore(
    listener => { listeners.add(listener); return () => { listeners.delete(listener); }; },
    () => items, () => items);
}
