// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useState } from "react";

export type MotionPreference = "system" | "reduce";
const KEY = "pulse-lab.motion";

function stored(): MotionPreference {
  try {
    return window.localStorage?.getItem?.(KEY) === "reduce" ? "reduce" : "system";
  } catch {
    return "system";
  }
}

/** True when either the OS or the in-app Motion setting asks for reduced motion. */
export function prefersReducedMotion() {
  if (typeof window === "undefined") return true;
  return document.documentElement.dataset.motion === "reduce" ||
    Boolean(window.matchMedia?.("(prefers-reduced-motion: reduce)").matches);
}

export function useMotionPreference(): [MotionPreference, (value: MotionPreference) => void] {
  const [value, setValue] = useState<MotionPreference>(stored);
  useEffect(() => {
    if (value === "reduce") document.documentElement.dataset.motion = "reduce";
    else delete document.documentElement.dataset.motion;
    try { window.localStorage?.setItem?.(KEY, value); } catch { /* Storage may be unavailable. */ }
  }, [value]);
  return [value, setValue];
}
