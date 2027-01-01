// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { render, screen, within } from "@testing-library/react";
import { expect, it } from "vitest";
import Gallery from "./Gallery";
import { forceStates } from "./forceStates";
import { colorGroups, toHex } from "./tokenValues";

it("shows every section in the Dark, Light and Retro themes", () => {
  render(<Gallery />);
  const sections = screen.getAllByRole("region");
  expect(sections.map(section => section.getAttribute("aria-label")))
    .toEqual(["Color", "Type scale", "Spacing", "Radii", "Buttons", "Fields", "Badges and chips", "Panels", "Skeletons", "Toasts", "Icons"]);
  for (const section of sections) {
    const columns = within(section).getAllByRole("group");
    expect(columns.map(column => [column.getAttribute("aria-label"), column.dataset.theme]))
      .toEqual([["Dark", "nvidia"], ["Light", "nvidia-light"], ["Retro", "nvidia-retro"]]);
  }
});

it("links to every section from the sidebar", () => {
  render(<Gallery />);
  const links = within(screen.getByRole("navigation", { name: "Gallery sections" })).getAllByRole("link");
  expect(links.map(link => link.getAttribute("href")))
    .toEqual(screen.getAllByRole("region").map(section => `#${section.id}`));
});

it("shows each icon once in every theme", () => {
  render(<Gallery />);
  for (const column of within(screen.getByRole("region", { name: "Icons" })).getAllByRole("group")) {
    const icons = within(column).getAllByRole("listitem");
    expect(new Set(icons.map(icon => icon.textContent)).size).toBe(icons.length);
    for (const icon of icons) expect(icon.querySelector("path")).toHaveAttribute("d");
  }
});

it("announces nothing to screen readers", () => {
  const { container } = render(<Gallery />);
  expect(container.querySelector("[aria-live], [role=status], [role=alert]")).toBeNull();
});

it("reads the color tokens from tokens.css", () => {
  const tokens = colorGroups.flatMap(group => group.tokens);
  expect(tokens).toEqual(expect.arrayContaining(["--pl-surface-0", "--pl-on-accent", "--pl-sig-drive", "--pl-scrim"]));
  expect(new Set(tokens).size).toBe(tokens.length);
});

it("writes computed colors as hex", () => {
  expect(toHex("rgb(118, 185, 0)")).toBe("#76b900");
  expect(toHex("rgba(118, 185, 0, 0.14)")).toBe("#76b900 at 14%");
});

it("extends hover and focus rules once, including those in a media query", () => {
  const style = document.createElement("style");
  style.textContent = ".a:not(:disabled):hover { color: red; } .b { color: red; } @media screen { .c:focus-visible { color: red; } }";
  document.head.append(style);
  const rules = style.sheet!.cssRules;
  forceStates(rules);
  forceStates(rules);
  expect((rules[0] as CSSStyleRule).selectorText).toBe('.a:not(:disabled):hover, .a:not(:disabled)[data-force="hover"]');
  expect((rules[1] as CSSStyleRule).selectorText).toBe(".b");
  expect(((rules[2] as CSSMediaRule).cssRules[0] as CSSStyleRule).selectorText).toBe('.c:focus-visible, .c[data-force="focus-visible"]');
  style.remove();
});
