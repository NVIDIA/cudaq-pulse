// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const themeKey = "nvqconsole.theme";
const legacyKey = "pulse-lab-theme";

export function saveTheme(theme) {
  try {
    localStorage.setItem(themeKey, theme);
    localStorage.removeItem(legacyKey);
  } catch { /* The in-memory preference still applies. */ }
}

export function readTheme() {
  try {
    const saved = localStorage.getItem(themeKey);
    if (saved === "nvidia" || saved === "nvidia-light" || saved === "nvidia-retro") return saved;

    // Migrate a workbench-only preference without persisting a system default.
    const legacy = localStorage.getItem(legacyKey);
    if (legacy === "dark" || legacy === "light") return saveWorkbenchTheme(legacy);
  } catch { /* Storage may be disabled. */ }
  return null;
}

export function saveWorkbenchTheme(appearance) {
  const theme = appearance === "dark" ? "nvidia" : "nvidia-light";
  saveTheme(theme);
  return theme;
}

export function readWorkbenchTheme() {
  const theme = readTheme();
  // Retro uses the light palette here. Merely visiting /lab must not change it.
  if (theme) return theme === "nvidia" ? "dark" : "light";
  return matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
}
