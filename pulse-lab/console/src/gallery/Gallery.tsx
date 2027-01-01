// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useReducer } from "react";
import { Badges, Buttons, Fields, Icons, Panels, Skeletons, Toasts } from "./Components";
import { forceStates } from "./forceStates";
import { Colors, Radii, Spacing, TypeScale } from "./Tokens";

const THEMES = [
  { id: "nvidia", label: "Dark" },
  { id: "nvidia-light", label: "Light" },
  { id: "nvidia-retro", label: "Retro" },
];

const GROUPS = [
  { title: "Tokens", sections: [
    { id: "color", title: "Color", Content: Colors },
    { id: "type-scale", title: "Type scale", Content: TypeScale },
    { id: "spacing", title: "Spacing", Content: Spacing },
    { id: "radii", title: "Radii", Content: Radii },
  ] },
  { title: "Components", sections: [
    { id: "buttons", title: "Buttons", Content: Buttons },
    { id: "fields", title: "Fields", Content: Fields },
    { id: "badges-and-chips", title: "Badges and chips", Content: Badges },
    { id: "panels", title: "Panels", Content: Panels },
    { id: "skeletons", title: "Skeletons", Content: Skeletons },
    { id: "toasts", title: "Toasts", Content: Toasts },
    { id: "icons", title: "Icons", Content: Icons },
  ] },
];

const SECTIONS = GROUPS.flatMap(group => group.sections);

function Sidebar() {
  return <nav className="gallery-nav" aria-label="Gallery sections">
    {GROUPS.map(({ title, sections }) => <div key={title}>
      <p>{title}</p>
      <ul>{sections.map(section => <li key={section.id}>
        <a href={`#${section.id}`}>{section.title}</a>
      </li>)}</ul>
    </div>)}
  </nav>;
}

export default function Gallery() {
  const [, refresh] = useReducer((count: number) => count + 1, 0);
  useEffect(() => {
    const update = () => {
      for (const sheet of Array.from(document.styleSheets)) forceStates(sheet.cssRules);
      refresh();
    };
    update();
    // The browser looks for the linked section before React has rendered it.
    document.getElementById(window.location.hash.slice(1))?.scrollIntoView();
    window.addEventListener("resize", refresh);
    import.meta.hot?.on("vite:afterUpdate", update);
    return () => {
      window.removeEventListener("resize", refresh);
      // Vitest's stand-in for the hot API has no off().
      import.meta.hot?.off?.("vite:afterUpdate", update);
    };
  }, []);

  return <div className="gallery">
    <Sidebar />
    <main>
      <h1>Component gallery</h1>
      <p>Design tokens and shared components in every theme. Values are the ones the browser computes at this window size.</p>
      {SECTIONS.map(({ id, title, Content }) => <section key={id} id={id} aria-label={title}>
        <h2>{title}</h2>
        <div className="gallery-columns">
          {THEMES.map(theme => <div key={theme.id} className="gallery-column" data-theme={theme.id} role="group" aria-label={theme.label}>
            <h3>{theme.label}</h3>
            <Content />
          </div>)}
        </div>
      </section>)}
    </main>
  </div>;
}
