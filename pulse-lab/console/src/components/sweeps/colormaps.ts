// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useState } from "react";

type Rgb = readonly [number, number, number];

/** Viridis, Plasma and Cividis anchors are evenly spaced samples of the published viridisLite tables. */
const CONTROL_POINTS = {
  Viridis: [[68, 1, 84], [72, 37, 118], [65, 68, 135], [53, 96, 141], [42, 120, 142], [33, 144, 140],
    [34, 168, 132], [67, 191, 113], [122, 209, 81], [187, 223, 39], [253, 231, 37]],
  Plasma: [[13, 8, 135], [65, 4, 157], [106, 0, 168], [143, 13, 164], [177, 42, 144], [204, 70, 120],
    [225, 100, 98], [242, 132, 75], [252, 166, 54], [252, 206, 37], [240, 249, 33]],
  Cividis: [[0, 32, 77], [0, 51, 111], [57, 72, 107], [87, 92, 109], [112, 113, 115], [138, 135, 121],
    [166, 157, 117], [196, 181, 108], [228, 207, 91], [255, 234, 70]],
  Magma: [[0, 0, 4], [28, 16, 68], [79, 18, 123], [129, 37, 129], [181, 54, 122],
    [229, 80, 100], [251, 135, 97], [254, 194, 135], [252, 253, 191]],
  Diverging: [[33, 102, 172], [103, 169, 207], [209, 229, 240], [247, 247, 247],
    [253, 219, 199], [239, 138, 98], [178, 24, 43]],
  Blue: [[15, 26, 43], [22, 45, 70], [31, 68, 100], [43, 91, 127], [59, 115, 151],
    [83, 139, 174], [112, 164, 194], [147, 189, 213], [184, 214, 230], [222, 237, 246]],
  Gray: [[21, 21, 21], [43, 43, 43], [66, 66, 66], [90, 90, 90], [115, 115, 115],
    [140, 140, 140], [166, 166, 166], [193, 193, 193], [220, 220, 220], [248, 248, 248]],
} satisfies Record<string, Rgb[]>;

export type Colormap = keyof typeof CONTROL_POINTS;
export const COLORMAP_NAMES = Object.keys(CONTROL_POINTS) as Colormap[];

const LUT_SIZE = 256;
const tables = new Map<Colormap, Uint8ClampedArray>();
const rgba32Tables = new Map<Colormap, Uint32Array>();
const isLittleEndian = (() => {
  const buf = new ArrayBuffer(4);
  new Uint32Array(buf)[0] = 0x01020304;
  return new Uint8Array(buf)[0] === 0x04;
})();

function table(colormap: Colormap) {
  let lut = tables.get(colormap);
  if (lut) return lut;
  const points = CONTROL_POINTS[colormap];
  lut = new Uint8ClampedArray(LUT_SIZE * 3);
  for (let entry = 0; entry < LUT_SIZE; entry++) {
    const position = entry / (LUT_SIZE - 1) * (points.length - 1);
    const lower = Math.min(points.length - 2, Math.floor(position));
    const mix = position - lower;
    for (let channel = 0; channel < 3; channel++) {
      lut[entry * 3 + channel] = points[lower][channel] + (points[lower + 1][channel] - points[lower][channel]) * mix;
    }
  }
  tables.set(colormap, lut);
  return lut;
}

function rgba32Table(colormap: Colormap) {
  let packed = rgba32Tables.get(colormap);
  if (packed) return packed;
  const lut = table(colormap);
  packed = new Uint32Array(LUT_SIZE);
  for (let entry = 0; entry < LUT_SIZE; entry++) {
    const r = lut[entry * 3];
    const g = lut[entry * 3 + 1];
    const b = lut[entry * 3 + 2];
    packed[entry] = isLittleEndian
      ? (255 << 24) | (b << 16) | (g << 8) | r
      : (r << 24) | (g << 16) | (b << 8) | 255;
  }
  rgba32Tables.set(colormap, packed);
  return packed;
}

/** The full 256-entry lookup table for a colormap. */
export function colormapEntries(colormap: Colormap): Rgb[] {
  const lut = table(colormap);
  return Array.from({ length: LUT_SIZE }, (_, entry) => [lut[entry * 3], lut[entry * 3 + 1], lut[entry * 3 + 2]] as const);
}

/** Maps data values in [min, max] to colors; Diverging keeps white pinned at zero. */
export function colorScale(colormap: Colormap, min: number, max: number) {
  const lut = table(colormap);
  const width = Math.max(Number.EPSILON, max - min);
  const magnitude = Math.max(Math.abs(min), Math.abs(max), Number.EPSILON);
  const diverging = colormap === "Diverging";
  return (value: number): Rgb => {
    const fraction = diverging ? 0.5 + value / (2 * magnitude) : (value - min) / width;
    const entry = Math.round(Math.min(1, Math.max(0, fraction)) * (LUT_SIZE - 1)) * 3;
    return [lut[entry], lut[entry + 1], lut[entry + 2]];
  };
}

/** Maps data values in [min, max] directly to endian-native packed RGBA32 pixels for ImageData buffers. */
export function colorScaleRgba32(colormap: Colormap, min: number, max: number) {
  const packed = rgba32Table(colormap);
  const width = Math.max(Number.EPSILON, max - min);
  const magnitude = Math.max(Math.abs(min), Math.abs(max), Number.EPSILON);
  const diverging = colormap === "Diverging";
  return (value: number): number => {
    const fraction = diverging ? 0.5 + value / (2 * magnitude) : (value - min) / width;
    const clamped = fraction < 0 ? 0 : fraction > 1 ? 1 : fraction;
    return packed[(clamped * (LUT_SIZE - 1) + 0.5) | 0];
  };
}

export function themeColor(name: string, fallback: string) {
  if (typeof document === "undefined") return fallback;
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
}

/** Changes whenever the document theme changes so canvas effects can redraw with the new tokens. */
export function useThemeVersion() {
  const [version, setVersion] = useState(0);
  useEffect(() => {
    if (typeof MutationObserver === "undefined") return;
    const observer = new MutationObserver(() => setVersion(value => value + 1));
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme", "class", "style"] });
    return () => observer.disconnect();
  }, []);
  return version;
}

/** Splits "Drive amplitude (V)" into its name and unit. */
export function splitAxisLabel(label: string) {
  const match = /^(.*?)\s*\(([^()]*)\)\s*$/.exec(label);
  return match ? { name: match[1], unit: match[2] } : { name: label, unit: "" };
}
