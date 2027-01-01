// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { Monaco } from "@monaco-editor/react";
import type { Theme } from "../stores/experimentStore";

const dark = "pulse-dark";
const light = "pulse-light";
let themeRegistered = false;

export function registerPulseEditorTheme(monaco: Monaco) {
  if (themeRegistered) return;
  monaco.editor.defineTheme(dark, {
    base: "vs-dark", inherit: true,
    rules: [{ token: "comment", foreground: "8FAC80" }],
    colors: {
      // Dimmed line numbers must still meet WCAG AA contrast.
      "editorLineNumber.foreground": "#9A9A9A",
      "editorLineNumber.dimmedForeground": "#9A9A9A",
    },
  });
  monaco.editor.defineTheme(light, {
    base: "vs", inherit: true,
    rules: [{ token: "type", foreground: "007477" }],
    colors: {
      // Dimmed line numbers must still meet WCAG AA contrast.
      "editorLineNumber.foreground": "#595959",
      "editorLineNumber.dimmedForeground": "#595959",
    },
  });
  themeRegistered = true;
}

/** Monaco has no Retro palette; the light editor matches its beige surfaces better than the dark one. */
export function monacoThemeFor(theme: Theme) {
  return theme === "nvidia-light" || theme === "nvidia-retro" ? light : dark;
}
