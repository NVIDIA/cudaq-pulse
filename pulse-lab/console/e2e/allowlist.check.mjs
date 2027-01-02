// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import test from "node:test";
import { AXE_ALLOWLIST, allowlistEntryFor, partitionViolations } from "./allowlist.mjs";

const violation = (html) => ({
  id: "label-content-name-mismatch",
  impact: "serious",
  help: "Elements must have their visible text as part of their accessible name",
  nodes: [{ html, target: ["button"] }],
});

test("every allowlist entry names a tracking issue", () => {
  for (const entry of AXE_ALLOWLIST) {
    assert.equal(typeof entry.issue, "number", entry.rule);
    assert.ok(entry.pages.length > 0, entry.rule);
    assert.ok(entry.nodePattern instanceof RegExp, entry.rule);
  }
});

test("a new node breaking an allowlisted rule still fails", () => {
  const { failures, allowed } = partitionViolations("device", [
    violation('<button aria-label="Something else">Visible</button>'),
  ]);
  assert.equal(allowed.length, 0);
  assert.equal(failures.length, 1);
  assert.equal(failures[0].rule, "label-content-name-mismatch");
});

test("violations of other rules are never allowlisted", () => {
  const other = {
    ...violation('<button aria-label="Open Transmons">Open workspace</button>'),
    id: "button-name",
  };
  const { failures, allowed } = partitionViolations("launcher", [other]);
  assert.equal(allowed.length, 0);
  assert.equal(failures.length, 1);
});
