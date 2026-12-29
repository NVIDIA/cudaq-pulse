// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";

export async function smokeBrowserTour({ url, openWorkspace, evaluate, until }) {
  const source = new URL(url);
  source.searchParams.set("workspace", "neutral-atoms");
  source.hash = "/";
  await openWorkspace(source.href, 'localStorage.removeItem("cudaq-pulse:workspace-tour:v1")');
  await until(() => evaluate('Boolean(document.querySelector(".pl-context"))'), "the Neutral Atoms workspace for the tour");

  const click = (area, label) => until(() => evaluate(`(() => {
    const button = [...document.querySelectorAll(${JSON.stringify(area + " button")})]
      .find(button => button.textContent.trim() === ${JSON.stringify(label)} && !button.disabled && button.getClientRects().length);
    if (!button) return false;
    button.click();
    return true;
  })()`), `the ${label} button`);

  await click(".pl-tour-invitation", "Take the tour");
  const tour = "dialog.pl-tour[open]";
  const step = (title, route) => until(() => evaluate(`(() => {
    const dialog = document.querySelector(${JSON.stringify(tour)});
    const heading = dialog?.querySelector("h2");
    return heading?.textContent === ${JSON.stringify(title)} && document.activeElement === heading &&
      location.hash.slice(1).split(/[?#]/)[0] === ${JSON.stringify(route)} &&
      Boolean(dialog.querySelector(".pl-tour__highlight")?.getBoundingClientRect().width);
  })()`), `the highlighted ${title} step`);
  await step("Choose a workspace", "/");
  for (const [title, route] of [
    ["Compile a pulse program", "/"], ["Run and inspect results", "/run"], ["Calibrate a qudit", "/calibration"],
    ["Inspect the quantum device", "/device"], ["Wire the control system", "/device"],
  ]) {
    await click(tour, "Next");
    await step(title, route);
  }
  assert(await evaluate('location.hash.includes("category=control-system")'));
  await click(tour, "Back");
  await step("Inspect the quantum device", "/device");
  await click(tour, "Next");
  await step("Wire the control system", "/device");
  await click(tour, "Next");
  await step("Find your next experiment", "/device");
  await click(tour, "Finish tour");
  await until(() => evaluate(`location.href === ${JSON.stringify(source.href)} &&
    document.activeElement?.getAttribute("aria-label") === "Settings" &&
    !document.querySelector("dialog.pl-tour[open]")`), "the tour restoring the original workspace view and focus");
  assert.equal(await evaluate('localStorage.getItem("cudaq-pulse:workspace-tour:v1")'), "seen");

  await evaluate('document.querySelector(".pl-topbar [aria-label=Settings]").click()');
  await click("dialog#pulse-settings[open]", "Start guided tour");
  await step("Choose a workspace", "/");
  await click(tour, "Next");
  await step("Compile a pulse program", "/");
  await click(tour, "Next");
  await step("Run and inspect results", "/run");
  await click(tour, "Go to Run");
  await until(() => evaluate(`location.hash.startsWith("#/run") && !document.querySelector("dialog.pl-tour[open]") &&
    document.activeElement?.matches('#run [data-command="run"]')`), "the Run action focused without leaving the Run view");

  await openWorkspace(source.href);
  await until(() => evaluate(`(() => {
    const settings = document.querySelector(".pl-topbar [aria-label=Settings]");
    if (!settings || !document.querySelector(".pl-context")) return false;
    settings.click();
    return true;
  })()`), "Settings after reopening Compiler");
  await click("dialog#pulse-settings[open]", "Start guided tour");
  await step("Choose a workspace", "/");
  await click(tour, "Learn more");
  await until(() => evaluate(`!document.querySelector("dialog.pl-tour[open]") &&
    [...document.querySelectorAll("dialog[open] h2")].some(heading => /workspace/i.test(heading.textContent))`),
  "the contextual Workspace Learn panel opened from the tour");
  const learn = "dialog.pl-learn[open]";
  const focusedTopic = title => until(() => evaluate(`(() => {
    const heading = document.querySelector(${JSON.stringify(learn + " h2")});
    return heading?.textContent === ${JSON.stringify(title)} && document.activeElement === heading;
  })()`), `the focused Learn topic ${title}`);
  await click(learn, "Compiler source and artifacts");
  await focusedTopic("Compiler source and artifacts");
  await until(() => evaluate(`(() => {
    const button = [...document.querySelectorAll(${JSON.stringify(learn + " .pl-learn__topic")})]
      .find(item => item.firstElementChild?.textContent === "Choose a compiler output");
    if (!button) return false;
    button.click();
    return true;
  })()`), "the compiler output workflow in the Learn topic list");
  await focusedTopic("Choose a compiler output");
  await click(learn, "Back to Compiler source and artifacts");
  await focusedTopic("Compiler source and artifacts");
  await evaluate(`(() => {
    const input = document.querySelector(${JSON.stringify(learn + ' input[type="search"]')});
    input.focus();
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set.call(input, "heatmap slice");
    input.dispatchEvent(new Event("input", { bubbles: true }));
  })()`);
  await until(() => evaluate(`document.querySelector(${JSON.stringify(learn + ' [aria-label="Matching Learn topics"]')})
    ?.textContent.includes("Read a heatmap slice")`), "the heatmap guide found from Compiler Learn");
  await evaluate(`document.querySelector(${JSON.stringify(learn + " form")}).requestSubmit()`);
  await focusedTopic("Read a heatmap slice");
  await click(learn, "Back to Compiler source and artifacts");
  await focusedTopic("Compiler source and artifacts");
  console.log("Chrome verified the guided tour, Learn navigation, and workflow search across tabs.");
}
