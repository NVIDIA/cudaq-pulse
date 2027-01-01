// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

const STATE = /:(hover|focus-visible)\b/g;

/**
 * Let `data-force="hover"` and `data-force="focus-visible"` show those states without a pointer or focus.
 * Each rule is extended where it stands, with a selector of equal specificity, so the samples follow the
 * app's own styles and cascade instead of a copy of them.
 */
export function forceStates(rules: CSSRuleList) {
  for (const rule of Array.from(rules)) {
    if ("selectorText" in rule) {
      const style = rule as CSSStyleRule;
      const selector = style.selectorText;
      const negated = /:not\(:(hover|focus-visible)\)/.test(selector);
      if (!negated && !selector.includes("data-force") && selector.search(STATE) !== -1) {
        style.selectorText = `${selector}, ${selector.replace(STATE, '[data-force="$1"]')}`;
      }
    } else if ("cssRules" in rule) {
      forceStates((rule as CSSGroupingRule).cssRules);
    }
  }
}
