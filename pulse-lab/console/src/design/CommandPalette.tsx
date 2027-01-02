// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useId, useMemo, useRef, useState } from "react";
import { NAV_TABS } from "../config/navigation";
import { Icon, type IconName } from "./icons";
import { searchPalette } from "./paletteSearch";

export interface PaletteItem {
  id: string;
  group: string;
  label: string;
  hint?: string;
  keywords?: string;
  aliases?: readonly string[];
  shortcut?: string[];
  icon?: IconName;
  run: () => void;
}

/** Buttons that opt in with data-command become palette actions while they are on screen and enabled. */
function pageActions(): PaletteItem[] {
  const seen = new Set<string>();
  return [...document.querySelectorAll<HTMLElement>("[data-command]")].flatMap(element => {
    const id = element.dataset.command ?? "";
    const disabled = element.matches(":disabled, [aria-disabled='true']") || element.closest("[hidden], fieldset:disabled");
    if (!id || disabled || seen.has(id) || element.getClientRects().length === 0) return [];
    seen.add(id);
    const label = element.dataset.commandLabel || element.textContent?.trim().replace(/\s+/g, " ") || id;
    return [{
      id: `page:${id}`, group: "On this page", label, hint: element.dataset.commandHint,
      shortcut: element.dataset.commandShortcut?.split(" "), icon: "command" as IconName,
      run: () => { element.scrollIntoView({ block: "center", behavior: "smooth" }); element.click(); },
    }];
  });
}

export default function CommandPalette({ open, onClose, items, loading, incomplete }: {
  open: boolean; onClose: () => void; items: PaletteItem[]; loading?: boolean; incomplete?: boolean;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const input = useRef<HTMLInputElement>(null);
  const list = useRef<HTMLUListElement>(null);
  const listId = useId();
  const [query, setQuery] = useState("");
  const [activeId, setActiveId] = useState<string>();
  const [dynamic, setDynamic] = useState<PaletteItem[]>([]);

  useEffect(() => {
    const element = dialog.current;
    if (!element) return;
    if (open && !element.open) {
      setDynamic(pageActions());
      setQuery("");
      setActiveId(undefined);
      element.showModal();
      requestAnimationFrame(() => input.current?.focus());
    } else if (!open && element.open) element.close();
  }, [open]);

  const results = useMemo(() => searchPalette([...dynamic, ...items], query), [dynamic, items, query]);
  const activeIndex = Math.max(0, results.findIndex(item => item.id === activeId));

  useEffect(() => {
    list.current?.querySelector<HTMLElement>(`[data-index="${activeIndex}"]`)?.scrollIntoView({ block: "nearest" });
  }, [activeIndex, results]);

  function choose(item: PaletteItem | undefined) {
    if (!item) return;
    onClose();
    requestAnimationFrame(() => item.run());
  }

  let lastGroup = "";
  return <dialog ref={dialog} className="pl-palette" aria-label="Command palette" onCancel={event => { event.preventDefault(); onClose(); }}
    onClick={event => { if (event.target === dialog.current) onClose(); }}>
    <div className="pl-palette__panel">
      <div className="pl-palette__search">
        <Icon name="search" size={18} />
        <input ref={input} role="combobox" aria-expanded={results.length > 0} aria-controls={listId} aria-autocomplete="list"
          aria-activedescendant={results[activeIndex] ? `${listId}-${activeIndex}` : undefined} aria-label="Search workspaces, experiments, files and commands"
          placeholder="Find an experiment, file, or command…" value={query} onChange={event => {
            setQuery(event.target.value);
            setActiveId(undefined);
          }}
          onKeyDown={event => {
            if (event.nativeEvent.isComposing || !results.length) return;
            if (event.key === "ArrowDown") { event.preventDefault(); setActiveId(results[Math.min(results.length - 1, activeIndex + 1)].id); }
            else if (event.key === "ArrowUp") { event.preventDefault(); setActiveId(results[Math.max(0, activeIndex - 1)].id); }
            // Ctrl or Command + Enter belongs to Compile, so it must not run a result from this dialog.
            // A held Enter runs nothing either: it can outlast the Ctrl of that shortcut.
            else if (event.key === "Enter" && !event.ctrlKey && !event.metaKey) { event.preventDefault(); if (!event.repeat) choose(results[activeIndex]); }
          }} />
        <button type="button" className="pl-icon-button" aria-label="Close command palette" onClick={onClose}>
          <Icon name="close" size={16} />
        </button>
      </div>
      {results.length === 0 && <p role="status" className="pl-palette__empty">
        {loading ? "Searching workspace and Learn topics…" : incomplete
          ? "No matches in the available results. Close and reopen search to retry."
          : "No matches. Try an experiment name, file path, or action."}
      </p>}
      <ul ref={list} id={listId} role="listbox" aria-label="Search results" className="pl-palette__list" hidden={results.length === 0} aria-busy={Boolean(loading)}>
        {results.map((item, index) => {
          const heading = item.group !== lastGroup && !query ? item.group : "";
          lastGroup = item.group;
          return <li key={item.id} role="presentation">
            {heading && <div className="pl-palette__group" role="presentation">{heading}</div>}
            <div id={`${listId}-${index}`} role="option" aria-selected={index === activeIndex} data-index={index}
              className="pl-palette__item" onPointerMove={() => setActiveId(item.id)} onClick={() => choose(item)}>
              <span className="pl-palette__icon"><Icon name={item.icon ?? "chevronRight"} size={16} /></span>
              <span className="pl-palette__label">
                <span className="pl-palette__title">{item.label}</span>
                {item.hint && <span className="pl-palette__hint">{item.hint}</span>}
              </span>
              {query && <span className="pl-palette__tag">{item.group}</span>}
              {item.shortcut && <span className="pl-palette__keys">{item.shortcut.map(key => <kbd key={key}>{key}</kbd>)}</span>}
            </div>
          </li>;
        })}
      </ul>
      <div className="pl-palette__foot" aria-hidden="true">
        <span><kbd>↑</kbd><kbd>↓</kbd> move</span><span><kbd>↵</kbd> run</span><span><kbd>Esc</kbd> close</span>
      </div>
    </div>
  </dialog>;
}

const SHORTCUTS: Array<[string, string[]]> = [
  ["Open the command palette", ["⌘", "K"]],
  ["Go to " + NAV_TABS.map(tab => tab.label).join(" · "), ["1", "…", String(NAV_TABS.length)]],
  ["Undo the last direct edit", ["⌘", "Z"]],
  ["Redo", ["⇧", "⌘", "Z"]],
  ["Compile in Compiler", ["⌘", "↵"]],
  ["Save the open source file", ["⌘", "S"]],
  ["Close a panel, dialog, or selection", ["Esc"]],
  ["Move the heatmap crosshair · Shift selects a region", ["←", "↑", "→", "↓"]],
  ["Nudge a scrubbable field · Shift ×10 · Alt ×0.1", ["↑", "↓"]],
  ["Nudge a selected timeline pulse by one grid step", ["←", "→"]],
  ["Show this list", ["?"]],
];

export function ShortcutSheet({ open, onClose }: { open: boolean; onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const element = dialog.current;
    if (open && element && !element.open) element.showModal();
    else if (!open && element?.open) element.close();
  }, [open]);
  return <dialog ref={dialog} className="pl-palette" aria-labelledby="pl-shortcuts-title" onCancel={event => { event.preventDefault(); onClose(); }}
    onClick={event => { if (event.target === dialog.current) onClose(); }}>
    <div className="pl-palette__panel pl-shortcuts">
      <header className="pl-shortcuts__head">
        <h2 id="pl-shortcuts-title">Keyboard shortcuts</h2>
        <button type="button" className="pl-icon-button" aria-label="Close keyboard shortcuts" onClick={onClose}><Icon name="close" size={16} /></button>
      </header>
      <dl className="pl-shortcuts__list">
        {SHORTCUTS.map(([label, keys]) => <div key={label}><dt>{label}</dt><dd>{keys.map((key, index) => <kbd key={index}>{key}</kbd>)}</dd></div>)}
      </dl>
      <p className="pl-shortcuts__note">On Windows and Linux, use Ctrl where this list shows ⌘.</p>
    </div>
  </dialog>;
}
