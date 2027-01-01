// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, expect, it } from "vitest";
import tokensCss from "./tokens.css?raw";

const EXPECTED_THEMES = ["nvidia", "nvidia-light", "nvidia-retro"] as const;

const SURFACES = ["--pl-surface-0", "--pl-surface-1", "--pl-surface-2", "--pl-surface-3"] as const;

const TEXT_TOKENS = [
  "--pl-fg",
  "--pl-fg-muted",
  "--pl-fg-subtle",
  "--pl-accent-fg",
  "--pl-success-fg",
  "--pl-warning-fg",
  "--pl-danger-fg",
  "--pl-info-fg",
] as const;

const TEXT_MIN_RATIO = 4.5;
const NON_TEXT_MIN_RATIO = 3;

function parseThemes(css: string): Map<string, Map<string, string>> {
  const withoutComments = css.replace(/\/\*[\s\S]*?\*\//g, "");
  const themes = new Map<string, Map<string, string>>();
  const blockPattern = /\[data-theme="([^"]+)"\]\s*\{([^}]*)\}/g;
  const tokenPattern = /(--pl-[a-z0-9-]+)\s*:\s*(#[0-9a-fA-F]{3}|#[0-9a-fA-F]{6})\s*;/g;

  for (const match of withoutComments.matchAll(blockPattern)) {
    const [, themeName, body] = match;
    const tokens = new Map<string, string>();
    for (const tokenMatch of body.matchAll(tokenPattern)) {
      const [, name, value] = tokenMatch;
      tokens.set(name, value.toLowerCase());
    }
    themes.set(themeName, tokens);
  }

  return themes;
}

function expandHex(hex: string): string {
  const digits = hex.slice(1);
  return digits.length === 3 ? digits.replace(/./g, (ch) => ch + ch) : digits;
}

function channelLuminance(channel: number): number {
  const srgb = channel / 255;
  return srgb <= 0.04045 ? srgb / 12.92 : ((srgb + 0.055) / 1.055) ** 2.4;
}

function relativeLuminance(hex: string): number {
  const expanded = expandHex(hex);
  const r = Number.parseInt(expanded.slice(0, 2), 16);
  const g = Number.parseInt(expanded.slice(2, 4), 16);
  const b = Number.parseInt(expanded.slice(4, 6), 16);
  return 0.2126 * channelLuminance(r) + 0.7152 * channelLuminance(g) + 0.0722 * channelLuminance(b);
}

function contrastRatio(foregroundHex: string, backgroundHex: string): number {
  const l1 = relativeLuminance(foregroundHex);
  const l2 = relativeLuminance(backgroundHex);
  return (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);
}

function checkContrast(
  themeName: string,
  tokens: Map<string, string>,
  foregroundToken: string,
  minRatio: number
): string[] {
  const failures: string[] = [];
  const fgHex = tokens.get(foregroundToken);
  if (!fgHex) {
    failures.push(`${themeName}: missing hex value for ${foregroundToken}`);
    return failures;
  }

  for (const surfaceToken of SURFACES) {
    const surfaceHex = tokens.get(surfaceToken);
    if (!surfaceHex) {
      failures.push(`${themeName}: missing hex value for ${surfaceToken}`);
      continue;
    }

    const ratio = contrastRatio(fgHex, surfaceHex);
    if (ratio < minRatio) {
      failures.push(
        `${themeName}: ${foregroundToken} (${fgHex}) on ${surfaceToken} (${surfaceHex}) is ${ratio.toFixed(2)}:1 (expected >= ${minRatio}:1)`
      );
    }
  }

  return failures;
}

describe("design token WCAG contrast", () => {
  const themes = parseThemes(tokensCss);

  it("parses all expected theme blocks and required tokens", () => {
    for (const themeName of EXPECTED_THEMES) {
      const tokens = themes.get(themeName);
      expect(tokens, `missing [data-theme="${themeName}"] block`).toBeDefined();
      for (const surface of SURFACES) {
        expect(tokens?.has(surface), `${themeName}: missing ${surface}`).toBe(true);
      }
      for (const token of TEXT_TOKENS) {
        expect(tokens?.has(token), `${themeName}: missing ${token}`).toBe(true);
      }
      expect(tokens?.has("--pl-line-input"), `${themeName}: missing --pl-line-input`).toBe(true);
      const signalTokens = [...(tokens?.keys() ?? [])].filter((name) =>
        name.startsWith("--pl-sig-")
      );
      expect(signalTokens.length, `${themeName}: missing --pl-sig-* tokens`).toBeGreaterThan(0);
    }
  });

  for (const [themeName, tokens] of themes) {
    describe(`theme "${themeName}"`, () => {
      it("meets WCAG AA (4.5:1) for all text and signal tokens on all surfaces", () => {
        const signalTokens = [...tokens.keys()].filter((name) => name.startsWith("--pl-sig-"));
        const failures = [...TEXT_TOKENS, ...signalTokens].flatMap((token) =>
          checkContrast(themeName, tokens, token, TEXT_MIN_RATIO)
        );
        expect(failures, failures.join("\n")).toEqual([]);
      });

      it("meets WCAG non-text contrast (3:1) for --pl-line-input on all surfaces", () => {
        const failures = checkContrast(themeName, tokens, "--pl-line-input", NON_TEXT_MIN_RATIO);
        expect(failures, failures.join("\n")).toEqual([]);
      });
    });
  }
});
