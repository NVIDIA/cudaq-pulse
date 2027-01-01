// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import source from "../design/tokens.css?raw";

// Names come from tokens.css itself, so a token added there shows up here.
function names(pattern: RegExp) {
  return [...new Set(Array.from(source.matchAll(pattern), match => match[1]))];
}

const COLOR_GROUPS: Array<[title: string, pattern: RegExp]> = [
  ["Surfaces", /^--pl-surface-/],
  ["Lines", /^--pl-line/],
  ["Text", /^--pl-fg/],
  ["Accent", /^--pl-(on-)?accent/],
  ["Status", /^--pl-(success|warning|danger|info)-/],
  ["Signals", /^--pl-sig-/],
];

const colors = names(/(--pl-[\w-]+):\s*(?:#|rgba?\()/g);

export const colorGroups = [
  ...COLOR_GROUPS.map(([title, pattern]) => ({ title, tokens: colors.filter(name => pattern.test(name)) })),
  { title: "Other", tokens: colors.filter(name => !COLOR_GROUPS.some(([, pattern]) => pattern.test(name))) },
].filter(group => group.tokens.length > 0);

export const textSizes = names(/(--pl-text-[\w-]+):/g);
export const spaces = names(/(--pl-space-[\w-]+):/g);
export const radii = names(/(--pl-radius-[\w-]+):/g);

/** A computed `rgb()` or `rgba()` color as hex, with the opacity when it is translucent. */
export function toHex(color: string) {
  const match = /^rgba?\((\d+), (\d+), (\d+)(?:, ([\d.]+))?\)$/.exec(color);
  if (!match) return color;
  const hex = `#${match.slice(1, 4).map(channel => Number(channel).toString(16).padStart(2, "0")).join("")}`;
  return match[4] === undefined ? hex : `${hex} at ${Math.round(Number(match[4]) * 100)}%`;
}

/** A computed pixel length, rounded to two decimals. */
export function toPx(length: string) {
  const value = parseFloat(length);
  return Number.isNaN(value) ? length : `${Number(value.toFixed(2))}px`;
}
