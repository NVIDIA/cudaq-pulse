// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Known axe violations that are tracked by their own issues. Every entry
// must name the tracking issue and match as narrowly as possible: the rule,
// the pages it may appear on, and a pattern for the offending node's HTML.
// An entry that stops matching fails the suite (see run.mjs), so fixed
// violations cannot leave a stale exemption behind.
export const AXE_ALLOWLIST = [];

// Returns the allowlist entry covering one axe node, or null. A node is
// only covered when the rule, the page and the node HTML all match, so a
// new violation of an allowlisted rule elsewhere still fails the suite.
export function allowlistEntryFor(page, violation, node, allowlist = AXE_ALLOWLIST) {
  return (
    allowlist.find(
      (entry) =>
        entry.rule === violation.id &&
        entry.pages.includes(page) &&
        entry.nodePattern.test(node.html ?? "")
    ) ?? null
  );
}

// Splits axe violations into failures and allowlisted nodes, recording
// which entries were used so stale entries can be reported.
export function partitionViolations(page, violations, allowlist = AXE_ALLOWLIST) {
  const failures = [];
  const allowed = [];
  for (const violation of violations) {
    for (const node of violation.nodes) {
      const entry = allowlistEntryFor(page, violation, node, allowlist);
      const record = {
        page,
        rule: violation.id,
        impact: violation.impact,
        help: violation.help,
        node,
      };
      if (entry) allowed.push({ ...record, issue: entry.issue });
      else failures.push(record);
    }
  }
  return { failures, allowed };
}
