// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { workspaceId } from "../../../pulse/rpc";

/** The schedule pane's height in CSS pixels, or "fit" to show every row. */
export type ScheduleHeight = number | "fit";
export const MIN_SCHEDULE_HEIGHT = 48;
export const MAX_SCHEDULE_HEIGHT = 4000;
const heightKey = () => `pulse-lab.schedule-height.${workspaceId ?? "default"}`;

export function parseScheduleHeight(value: string | null | undefined): ScheduleHeight | undefined {
  if (value === "fit") return "fit";
  const height = Number(value);
  return value && Number.isInteger(height) && height >= MIN_SCHEDULE_HEIGHT && height <= MAX_SCHEDULE_HEIGHT ? height : undefined;
}

/** The height a link asks for with its `gantt` parameter. */
export function linkedHeight() {
  return parseScheduleHeight(new URLSearchParams(location.hash.split("?")[1]?.split("#")[0]).get("gantt"));
}

/** The height from the link, else the one last used in this workspace. */
export function initialHeight() {
  const fromLink = linkedHeight();
  if (fromLink !== undefined) return fromLink;
  try { return parseScheduleHeight(localStorage.getItem(heightKey())); } catch { return undefined; }
}

export function keepHeight(height: ScheduleHeight) {
  try { localStorage.setItem(heightKey(), String(height)); } catch { /* The height still applies to this page. */ }
}

export const clampHeight = (height: number) => Math.round(Math.min(MAX_SCHEDULE_HEIGHT, Math.max(MIN_SCHEDULE_HEIGHT, height)));
