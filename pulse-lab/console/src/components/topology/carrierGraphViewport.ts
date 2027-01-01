// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { XYPosition } from "reactflow";

// Keep this aligned with the container's Tailwind xl breakpoint.
export const wideGraphQuery = "(min-width: 1280px)";
const fitOptions = { maxZoom: 1.15, padding: 0.2 };

export function carrierGraphFitOptions(wide: boolean): typeof fitOptions & { minZoom?: number } {
  // On desktop, keep the 12 px labels readable even when a graph is too wide
  // to fit. The pane remains pannable and users can still zoom out manually.
  return wide ? { ...fitOptions, minZoom: 1 } : fitOptions;
}

export function carrierGraphHeight(points: XYPosition[]) {
  if (!points.length) return 224;
  let minY = points[0].y;
  let maxY = minY;
  for (const { y } of points) {
    minY = Math.min(minY, y);
    maxY = Math.max(maxY, y);
  }
  // At scale 1, allow the 32 px node body, two border pixels and fit padding.
  // Bound the panel height for very tall graphs; those remain pannable.
  return Math.min(560, Math.max(224, Math.ceil((maxY - minY + 34) * (1 + fitOptions.padding)) + 2));
}
