// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { formatValue } from "../../components/sweeps/sweepData";

const prefixes: Array<[number, string]> = [[1e9, "G"], [1e6, "M"], [1e3, "k"]];

/** Compact display for physical quantities: 6328000000 Hz → "6.328 GHz". */
export function formatQuantity(value: number, unit = "") {
  const prefix = unit && !/^[GMk]/.test(unit) ? prefixes.find(([scale]) => Math.abs(value) >= scale) : undefined;
  const scaled = prefix ? value / prefix[0] : value;
  const suffix = (prefix?.[1] ?? "") + unit;
  return `${formatValue(scaled, 4)}${suffix ? " " + suffix : ""}`;
}

export const SERIES_COLORS = [
  "var(--pl-sig-drive)", "var(--pl-sig-probe)", "var(--pl-sig-acquire)", "var(--pl-sig-control)",
  "var(--pl-sig-feedback)", "var(--pl-sig-x)", "var(--pl-sig-z)",
];
