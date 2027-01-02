// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { expect, it } from "vitest";
import css from "./base.css?raw";

it("keeps a keyboard focus outline when forced colors suppress shadows", () => {
  expect(css).toMatch(
    /@media\s*\(forced-colors:\s*active\)\s*\{[^}]*:focus-visible\s*\{[^}]*outline:\s*2px solid Highlight\s*!important/,
  );
});
