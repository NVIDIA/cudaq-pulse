// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import assert from "node:assert/strict";

export async function smokePhoneLayout({ url, openWorkspace, evaluate, until, page }) {
  const phone = new URL(url);
  phone.searchParams.set("workspace", "transmon-rabi");
  phone.hash = "/";
  await openWorkspace(phone.href);
  const width = 320;
  await page("Emulation.setDeviceMetricsOverride", { width, height: 800, deviceScaleFactor: 1, mobile: true });
  await page("Emulation.setTouchEmulationEnabled", { enabled: true, maxTouchPoints: 1 });

  async function tap(target, label, xFraction = 0.5, yFraction = 0.5) {
    const point = await until(() => evaluate(`(async () => {
      const element = ${target};
      if (!element?.getClientRects().length || element.matches(":disabled")) return false;
      const hit = () => {
        const rect = element.getBoundingClientRect();
        const x = rect.left + rect.width * ${xFraction}, y = rect.top + rect.height * ${yFraction};
        return element.contains(document.elementFromPoint(x, y)) && { x, y };
      };
      const initial = hit();
      if (!initial) {
        element.scrollIntoView({ block: "center", inline: "nearest", behavior: "instant" });
        return false;
      }
      // The Run result and recorded outputs arrive separately. Let their layout
      // settle before sending a touch to coordinates from the rendered control.
      await new Promise(resolve => setTimeout(resolve, 120));
      const settled = hit();
      return settled && Math.abs(settled.x - initial.x) < 0.5 && Math.abs(settled.y - initial.y) < 0.5 && settled;
    })()`), label);
    await page("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: [point] });
    await page("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });
  }

  const selector = value => `document.querySelector(${JSON.stringify(value)})`;
  const button = name => `[...document.querySelectorAll("button")].find(button => button.textContent.trim() === ${JSON.stringify(name)})`;
  const fit = async view => {
    const { viewport, content } = await evaluate("({ viewport: document.documentElement.clientWidth, content: document.documentElement.scrollWidth })");
    assert.equal(viewport, width, "the phone viewport is active");
    assert(content <= width + 1, `${view} requires horizontal page scrolling (${content}px on a ${width}px phone)`);
  };

  await until(() => evaluate('Boolean(document.querySelector(".pulse-compiler .monaco-editor"))'), "the phone Compiler");
  await fit("Compiler");
  for (const [label, pane] of [["Files", "compiler-workspace-files"], ["Output", "compiler-right-pane"], ["Source", "compiler-left-pane"]]) {
    await tap(selector(`[aria-label="Compiler workspace view"] [aria-controls="${pane}"]`), `the mobile ${label} picker`);
    await until(() => evaluate(`Boolean(document.getElementById(${JSON.stringify(pane)})?.getClientRects().length)`), `the ${label} pane`);
    await fit(`Compiler ${label}`);
  }
  const search = selector('.pl-topbar button[aria-label="Search or run a command"]');
  assert(await evaluate(`(() => {
    const { width, height } = ${search}.getBoundingClientRect();
    return width >= 44 && height >= 44;
  })()`), "Search has a phone-sized touch target");
  await tap(search, "workspace search on the phone");
  await until(() => evaluate('Boolean(document.querySelector("dialog.pl-palette[open]"))'), "the command palette");
  await tap(selector('dialog[open] [aria-label="Close command palette"]'), "the command palette Close button");
  await until(() => evaluate(`document.activeElement === ${search} && !document.querySelector("dialog.pl-palette[open]")`),
    "focus returning to workspace search");

  await tap(selector('nav[aria-label="Main navigation"] a[href^="#/device"]'), "phone Device navigation");
  const deviceCategories = '.pl-shell__head nav[aria-label="Device categories"]';
  await tap(selector(`${deviceCategories} button[aria-label="Control System sections"]`), "phone Device section menu");
  await tap(selector(`${deviceCategories} a[href$="#resources"]`), "the Device channels section");
  await until(() => evaluate(`(() => {
    const menu = ${selector(deviceCategories)}?.getBoundingClientRect();
    return location.hash.endsWith("#resources") && window.scrollY > 150 && menu?.top >= 0 && menu.bottom < innerHeight;
  })()`), "Device category controls staying in view after a deep section jump");
  await fit("Device channels");
  await tap(selector(`${deviceCategories} [data-category="quantum"] .device-category__select`), "switching from channels to Quantum");
  await until(() => evaluate('location.hash.includes("category=quantum") && !location.hash.endsWith("#resources")'), "the focused Quantum category");
  await tap(selector(`${deviceCategories} button[aria-label="Quantum sections"]`), "the Quantum section menu");
  await tap(selector(`${deviceCategories} [data-category="quantum"] .device-category__show-both-menu a`), "restoring both Device categories on the phone");
  await until(() => evaluate('!location.hash.includes("category=")'), "the all-sections Device overview");

  await tap(selector('nav[aria-label="Main navigation"] a[href^="#/calibration"]'), "phone Calibration navigation");
  await until(() => evaluate('Boolean(document.querySelector("#calibration-database"))'), "Calibration on the phone");
  await fit("Calibration");
  await tap(selector('nav[aria-label="Main navigation"] a[href^="#/run"]'), "phone Run navigation");
  const selectedRun = 'new URLSearchParams(location.hash.split("?")[1]?.split("#")[0]).get("run")';
  const previousRun = await evaluate(selectedRun);
  await tap(button("Run experiment"), "Run experiment on the phone");
  const heatmap = selector('canvas[aria-label="2D sweep heatmap"]');
  await until(() => evaluate(`(() => {
    const id = ${selectedRun};
    if (!id || id === ${JSON.stringify(previousRun)} || !${heatmap}) return false;
    const runLabel = [...document.querySelectorAll("#results span.font-mono")]
      .find(label => label.textContent === id.slice(0, 12));
    return [...(runLabel?.parentElement?.querySelectorAll("span") ?? [])].some(label => label.textContent === "succeeded");
  })()`), "the new completed Run heatmap on the phone");
  await fit("Run with a heatmap");
  await tap(button("Inspect region"), "the Inspect region control");
  await until(() => evaluate(`${button("Inspect region")}?.getAttribute("aria-pressed") === "true"`), "region inspection to activate");
  await tap(heatmap, "the first region corner", 0.13, 0.15);
  await until(() => evaluate('document.body.textContent.includes("Select the opposite corner.")'), "the heatmap asking for a second corner");
  await tap(heatmap, "the opposite region corner", 0.87, 0.85);
  await until(() => evaluate(`
    parseInt(document.querySelector('[aria-label="Selected heatmap region"] > span')?.textContent ?? "", 10) > 1
  `), "a multi-point region selected by two taps");
  console.log("Chrome at 320 px verified full-width Compiler panes, touch search, sticky Device navigation, Calibration and Run navigation, and two-tap heatmap selection.");
}
