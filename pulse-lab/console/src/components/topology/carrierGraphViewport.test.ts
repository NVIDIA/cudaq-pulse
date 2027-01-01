// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";
import { getViewportForBounds } from "reactflow";
import { carrierGraphFitOptions, carrierGraphHeight } from "./carrierGraphViewport";

describe("carrier graph fitting", () => {
  it("allocates height for a tall layout instead of shrinking labels", () => {
    const points = [{ x: 0, y: -63 }, { x: 0, y: 315 }];
    const height = carrierGraphHeight(points);
    expect(height).toBeGreaterThanOrEqual(497);
    const opts = carrierGraphFitOptions(true);
    const fit = getViewportForBounds({ x: 0, y: -63, width: 526, height: 412 }, 606, height - 2,
      opts.minZoom ?? 0.15, opts.maxZoom, opts.padding);
    expect(fit.zoom * 11.25).toBeGreaterThanOrEqual(11);
  });

  it("preserves full fit on small screens and a readable minimum on desktop", () => {
    const bounds = { x: 0, y: 0, width: 1200, height: 400 };
    const compact = carrierGraphFitOptions(false);
    const desktop = carrierGraphFitOptions(true);
    expect(compact.minZoom).toBeUndefined();
    const fit = getViewportForBounds(bounds, 350, 222, compact.minZoom ?? 0.15, compact.maxZoom, compact.padding);
    expect(fit.zoom * bounds.width).toBeLessThan(350);
    const wide = getViewportForBounds(bounds, 606, 558, desktop.minZoom ?? 0.15, desktop.maxZoom, desktop.padding);
    expect(wide.zoom).toBe(1);
  });

  it("bounds the panel height and is independent of coordinate origin", () => {
    expect(carrierGraphHeight([])).toBe(224);
    expect(carrierGraphHeight([{ x: 0, y: 500 }])).toBe(224);
    expect(carrierGraphHeight([{ x: 0, y: -1000 }, { x: 0, y: 1000 }])).toBe(560);
    expect(carrierGraphHeight([{ x: 0, y: 0 }, { x: 0, y: 300 }]))
      .toBe(carrierGraphHeight([{ x: 0, y: -700 }, { x: 0, y: -400 }]));
  });
});
