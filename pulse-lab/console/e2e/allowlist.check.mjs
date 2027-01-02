// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";
import test from "node:test";
import { landmarkFindings, namingFindings } from "./a11y.mjs";
import { A11Y_ALLOWLIST, partitionViolations } from "./allowlist.mjs";

const violation = (html) => ({
  id: "control-name",
  help: "Interactive elements must have an accessible name",
  nodes: [{ html, target: ["button"] }],
});

const ax = (role, name = "", extra = {}) => ({
  role: { value: role },
  name: { value: name },
  backendDOMNodeId: 1,
  ...extra,
});

test("every allowlist entry names a tracking issue", () => {
  for (const entry of A11Y_ALLOWLIST) {
    assert.equal(typeof entry.issue, "number", entry.rule);
    assert.ok(entry.pages.length > 0, entry.rule);
    assert.ok(entry.nodePattern instanceof RegExp, entry.rule);
  }
});

test("a new node breaking an allowlisted check still fails", () => {
  const allowlist = [{ rule: "control-name", pages: ["device"], nodePattern: /Known/, issue: 1 }];
  const { failures, allowed } = partitionViolations(
    "device",
    [violation("<button>Known</button>"), violation("<button><svg></svg></button>")],
    allowlist
  );
  assert.equal(allowed.length, 1);
  assert.equal(failures.length, 1);
  assert.equal(failures[0].rule, "control-name");
});

test("violations of other checks are never allowlisted", () => {
  const allowlist = [{ rule: "control-name", pages: ["launcher"], nodePattern: /.*/, issue: 1 }];
  const other = { ...violation("<div id='a'></div>"), id: "duplicate-id" };
  const { failures, allowed } = partitionViolations("launcher", [other], allowlist);
  assert.equal(allowed.length, 0);
  assert.equal(failures.length, 1);
});

test("unnamed controls, images and dialogs are reported; ignored nodes are not", () => {
  const findings = namingFindings([
    ax("button", "Run"),
    ax("button"),
    ax("textbox", " "),
    ax("image"),
    ax("dialog"),
    ax("button", "", { ignored: true }),
    ax("generic"),
  ]);
  assert.deepEqual(
    findings.map((f) => f.id),
    ["control-name", "control-name", "image-alt", "dialog-name"]
  );
});

test("landmarks need one main and distinct names per role", () => {
  assert.deepEqual(landmarkFindings([ax("main"), ax("navigation", "Sections")]), []);
  assert.equal(landmarkFindings([ax("navigation")]).length, 1);
  assert.equal(landmarkFindings([ax("main"), ax("main")]).length, 1);
  assert.equal(
    landmarkFindings([ax("main"), ax("navigation", "A"), ax("navigation", "A")]).length,
    1
  );
  assert.deepEqual(landmarkFindings([ax("main"), ax("main", "", { ignored: true })]), []);
});
