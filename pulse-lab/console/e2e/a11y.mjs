// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Accessibility checks for the console e2e suite, read from Chrome's own
// accessibility tree (Accessibility.getFullAXTree, the tree assistive
// technology and role-based test locators see) and the DOM:
//   - control-name: buttons, links, form fields and other interactive
//     roles have an accessible name (so inputs are labelled),
//   - image-alt: exposed images have a text alternative,
//   - dialog-name: dialogs have an accessible name,
//   - landmark: exactly one main landmark, and landmarks sharing a role
//     have distinct names,
//   - duplicate-id: no two elements share an id,
//   - aria-reference: aria-labelledby and aria-describedby name ids that
//     exist,
//   - document: the page has a title and a lang attribute,
//   - keyboard: the page's key controls are reachable with Tab, and each
//     focused element is on screen.
// Colour contrast is covered by the Vitest WCAG contrast test
// (src/design/tokens.test.ts). Each violation has the shape
// { id, help, nodes: [{ html, target }] } that allowlist.mjs partitions.

// Roles that must have an accessible name (ARIA "name required" roles a
// user operates).
export const NAMED_ROLES = new Set([
  "button",
  "checkbox",
  "combobox",
  "link",
  "listbox",
  "menuitem",
  "menuitemcheckbox",
  "menuitemradio",
  "radio",
  "searchbox",
  "slider",
  "spinbutton",
  "switch",
  "tab",
  "textbox",
  "treeitem",
]);

const HELP = {
  "control-name": "Interactive elements must have an accessible name",
  "image-alt": "Images must have a text alternative",
  "dialog-name": "Dialogs must have an accessible name",
  landmark: "The page needs one main landmark, and landmarks of one role need distinct names",
  "duplicate-id": "Element ids must be unique",
  "aria-reference": "aria-labelledby and aria-describedby must reference existing ids",
  document: "The page must have a title and a lang attribute",
  keyboard: "Key controls must be reachable with the keyboard",
};

const role = (node) => node.role?.value ?? "";
const name = (node) => String(node.name?.value ?? "").trim();

function violation(id, nodes) {
  return { id, help: HELP[id], nodes };
}

// Groups per-node findings into violations, one per check id.
function group(findings) {
  const byId = new Map();
  for (const { id, ...node } of findings) {
    if (!byId.has(id)) byId.set(id, []);
    byId.get(id).push(node);
  }
  return [...byId].map(([id, nodes]) => violation(id, nodes));
}

// Nodes of the full accessibility tree that fail a naming check. Ignored
// nodes (hidden, aria-hidden, presentational) are not exposed and skipped.
export function namingFindings(axNodes) {
  const findings = [];
  for (const node of axNodes) {
    if (node.ignored || name(node)) continue;
    const r = role(node);
    let id = null;
    if (NAMED_ROLES.has(r)) id = "control-name";
    else if (r === "image" || r === "img") id = "image-alt";
    else if (r === "dialog" || r === "alertdialog") id = "dialog-name";
    if (id) findings.push({ id, backendDOMNodeId: node.backendDOMNodeId, target: [r] });
  }
  return findings;
}

const LANDMARK_ROLES = new Set([
  "banner",
  "complementary",
  "contentinfo",
  "form",
  "main",
  "navigation",
  "region",
  "search",
]);

export function landmarkFindings(axNodes) {
  const byRole = new Map();
  for (const node of axNodes) {
    if (node.ignored || !LANDMARK_ROLES.has(role(node))) continue;
    if (!byRole.has(role(node))) byRole.set(role(node), []);
    byRole.get(role(node)).push(node);
  }
  const findings = [];
  const mains = byRole.get("main") ?? [];
  if (mains.length !== 1) {
    findings.push({ id: "landmark", html: "", target: [mains.length + " main landmarks"] });
  }
  for (const [r, nodes] of byRole) {
    if (r === "main" || nodes.length < 2) continue;
    const seen = new Map();
    for (const node of nodes) seen.set(name(node), (seen.get(name(node)) ?? 0) + 1);
    for (const [label, count] of seen) {
      if (count > 1) {
        findings.push({
          id: "landmark",
          html: "",
          target: [count + " " + r + " landmarks named " + JSON.stringify(label)],
        });
      }
    }
  }
  return findings;
}

// Runs in the page: duplicate ids, dangling ARIA id references, and the
// document's title and lang.
function domFindingsInPage() {
  const snippet = (el) => el.outerHTML.slice(0, 160);
  const findings = [];
  const byId = new Map();
  for (const el of document.querySelectorAll("[id]")) {
    if (!el.id) continue;
    if (!byId.has(el.id)) byId.set(el.id, []);
    byId.get(el.id).push(el);
  }
  for (const [id, els] of byId) {
    if (els.length > 1) {
      findings.push({
        id: "duplicate-id",
        html: snippet(els[1]),
        target: ["#" + id + " x" + els.length],
      });
    }
  }
  for (const attr of ["aria-labelledby", "aria-describedby"]) {
    for (const el of document.querySelectorAll("[" + attr + "]")) {
      for (const ref of el.getAttribute(attr).split(/\s+/).filter(Boolean)) {
        if (!document.getElementById(ref)) {
          findings.push({ id: "aria-reference", html: snippet(el), target: [attr + "=" + ref] });
        }
      }
    }
  }
  if (!document.title.trim())
    findings.push({ id: "document", html: "", target: ["empty <title>"] });
  if (!document.documentElement.lang) {
    findings.push({ id: "document", html: "", target: ["<html> has no lang"] });
  }
  return findings;
}

// Runs in the page: a description of the focused element.
function focusedInPage() {
  const el = document.activeElement;
  if (!el || el === document.body) return null;
  const rect = el.getBoundingClientRect();
  return {
    label: (el.getAttribute("aria-label") || el.textContent || "").trim().replace(/\s+/g, " "),
    html: el.outerHTML.slice(0, 160),
    visible:
      rect.width > 0 &&
      rect.height > 0 &&
      rect.bottom > 0 &&
      rect.right > 0 &&
      rect.top < innerHeight &&
      rect.left < innerWidth,
  };
}

async function pressTab(cdp, sessionId) {
  const key = { key: "Tab", code: "Tab", windowsVirtualKeyCode: 9 };
  await cdp.send("Input.dispatchKeyEvent", { type: "keyDown", ...key }, sessionId);
  await cdp.send("Input.dispatchKeyEvent", { type: "keyUp", ...key }, sessionId);
}

// Tabs from the top of the page until every target (a RegExp matched
// against the focused element's aria-label or text) has had focus, and
// reports targets never reached and focused elements that are off screen.
// Stops early when focus comes back to where it started or stays put (a
// code editor keeps Tab for indentation).
export async function keyboardFindings(cdp, sessionId, evaluateFn, targets, maxTabs = 150) {
  await evaluateFn(cdp, sessionId, () => {
    document.activeElement?.blur();
    window.scrollTo(0, 0);
  });
  const pending = [...targets];
  const findings = [];
  let first = null;
  let previous = null;
  for (let i = 0; i < maxTabs && pending.length > 0; i += 1) {
    await pressTab(cdp, sessionId);
    const focused = await evaluateFn(cdp, sessionId, focusedInPage);
    if (!focused) continue;
    if (first === null) first = focused.html;
    else if (focused.html === first || focused.html === previous) break;
    previous = focused.html;
    // Scrolling into view and :focus styles (a skip link moving on screen)
    // can take a moment to settle before visibility is judged.
    if (!focused.visible) {
      const again = await evaluateFn(
        cdp,
        sessionId,
        () =>
          new Promise((r) =>
            requestAnimationFrame(() => requestAnimationFrame(() => setTimeout(r, 50)))
          )
      ).then(() => evaluateFn(cdp, sessionId, focusedInPage));
      if (again && !again.visible) {
        findings.push({ id: "keyboard", html: again.html, target: ["focused off screen"] });
      }
    }
    for (let t = pending.length - 1; t >= 0; t -= 1) {
      if (pending[t].test(focused.label)) pending.splice(t, 1);
    }
  }
  for (const target of pending) {
    findings.push({ id: "keyboard", html: "", target: ["not reachable with Tab: " + target] });
  }
  return findings;
}

// Runs every check on the current page. keyboardTargets lists the
// controls that must be reachable with Tab; pass none to skip that check.
export async function checkAccessibility(cdp, sessionId, evaluateFn, keyboardTargets = []) {
  const { nodes } = await cdp.send("Accessibility.getFullAXTree", {}, sessionId);
  const naming = namingFindings(nodes);
  for (const finding of naming) {
    finding.html = "";
    if (finding.backendDOMNodeId) {
      const { outerHTML } = await cdp
        .send("DOM.getOuterHTML", { backendNodeId: finding.backendDOMNodeId }, sessionId)
        .catch(() => ({ outerHTML: "" }));
      finding.html = outerHTML.slice(0, 160);
    }
    delete finding.backendDOMNodeId;
  }
  const findings = [
    // Chrome exposes a bare <svg> as an image; only an <img> or an element
    // given role="img" is meant to be one.
    ...naming.filter(
      (f) =>
        !(
          f.id === "image-alt" &&
          /^<svg\b/.test(f.html) &&
          !/^<svg\b[^>]*\brole="img"/.test(f.html)
        )
    ),
    ...landmarkFindings(nodes),
    ...(await evaluateFn(cdp, sessionId, domFindingsInPage)),
  ];
  if (keyboardTargets.length > 0) {
    findings.push(...(await keyboardFindings(cdp, sessionId, evaluateFn, keyboardTargets)));
  }
  return group(findings);
}
