// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

export default {
  // The gallery is development only, so its class names must not add CSS to the app.
  content: ["./index.html", "./src/**/*.{ts,tsx}", "!./src/gallery/**"],
  theme: {
    extend: {
      // Status colours from design/tokens.css, so each theme supplies its own
      // contrast-safe value (text-danger, bg-warning-soft, border-warning-line, ...).
      colors: {
        danger: {
          DEFAULT: "var(--pl-danger-fg)",
          soft: "var(--pl-danger-soft)",
          fill: "var(--pl-danger-fill)",
        },
        warning: {
          DEFAULT: "var(--pl-warning-fg)",
          soft: "var(--pl-warning-soft)",
          fill: "var(--pl-warning-fill)",
          line: "color-mix(in srgb, var(--pl-warning-fg) 45%, transparent)",
        },
        success: {
          DEFAULT: "var(--pl-success-fg)",
          soft: "var(--pl-success-soft)",
        },
      },
    },
  },
  plugins: [],
};
