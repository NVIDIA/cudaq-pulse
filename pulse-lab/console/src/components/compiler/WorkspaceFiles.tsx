// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useLayoutEffect, useMemo, useRef, useState, type DragEvent, type ReactNode, type Ref } from "react";
import { starterExampleTitle } from "../../pulse/starterExampleTitles";
import { StarterIqRecordingButton } from "../../pulse/StarterIqRecording";

type Entry = { name: string; path: string; examples?: boolean; children?: Map<string, Entry> };
const projectData = /\.(?:json|yaml|yml|toml|md|txt|csv)$/i;

function isExamplePath(path: string) {
  return /^(routines|examples)\//.test(path);
}

function fileTree(paths: string[], starter?: string) {
  const root = new Map<string, Entry>();
  for (const path of [...new Set(paths)].sort()) {
    const parts = path.split("/");
    let siblings = root;
    for (const [index, name] of parts.entries()) {
      const directory = index < parts.length - 1;
      const examples = Boolean(starter && index === 0 && directory && isExamplePath(path));
      const key = examples ? "examples" : parts.slice(0, index + 1).join("/");
      let entry = siblings.get(key);
      if (!entry) {
        entry = { name: examples ? "Examples" : name, path: key, examples, children: directory ? new Map() : undefined };
        siblings.set(key, entry);
      }
      if (entry.children) siblings = entry.children;
    }
  }
  return root;
}

export default function WorkspaceFiles({ panelRef, paths, activePath, drafts, onOpen, onNew, onClose, onImport, starter, tools, hidden, compact }: {
  panelRef?: Ref<HTMLElement>;
  paths: string[];
  activePath: string;
  drafts: string[];
  onOpen: (path: string) => void;
  onNew: () => void;
  onClose: () => void;
  onImport?: (file: File, folder: string) => void;
  starter?: string;
  tools?: ReactNode;
  hidden?: boolean;
  compact?: boolean;
}) {
  const [filter, setFilter] = useState("");
  const [folders, setFolders] = useState<Record<string, boolean>>({});
  const [drop, setDrop] = useState<string>();
  const [importError, setImportError] = useState("");
  const picker = useRef<HTMLInputElement>(null);
  const list = useRef<HTMLDivElement>(null);
  const query = filter.trim().toLowerCase();
  const [tree, dataTree] = useMemo(() => {
    const words = query.split(/\s+/).filter(Boolean);
    const visible = paths.filter(path => {
      const title = starterExampleTitle(path, starter) ?? "";
      const text = `${path} ${title} ${starter && isExamplePath(path) ? "examples" : ""}`.toLowerCase();
      return words.every(word => text.includes(word));
    });
    const isData = (path: string) => projectData.test(path) && !(starter && isExamplePath(path) && path.endsWith(".pulse.json"));
    return [
      fileTree(visible.filter(path => !isData(path)), starter),
      fileTree(visible.filter(isData), starter),
    ];
  }, [paths, query, starter]);
  const draftPaths = new Set(drafts);
  const dropHint = drop ? `Drop to import into ${drop}/` : "";

  useLayoutEffect(() => {
    const container = list.current;
    if (!container || hidden || query || !activePath) return;
    const selected = container.querySelector<HTMLButtonElement>('button[aria-current="true"]');
    if (!selected?.getClientRects().length) return;
    const bounds = container.getBoundingClientRect();
    const entry = selected.getBoundingClientRect();
    if (entry.top < bounds.top) container.scrollTop += entry.top - bounds.top;
    else if (entry.bottom > bounds.bottom) container.scrollTop += entry.bottom - bounds.bottom;
  }, [activePath, hidden, query]);

  function folderAt(event: DragEvent<HTMLElement>) {
    return (event.target instanceof Element ? event.target.closest<HTMLElement>("[data-import-folder]")?.dataset.importFolder : undefined) ?? (starter ? "examples" : "routines");
  }

  function entries(nodes: Map<string, Entry>, examples = false) {
    const title = (file: Entry) => starterExampleTitle(file.path, starter) ?? file.name;
    const rank = (file: Entry) => file.children ? 0 : examples && file.path.endsWith(".py") ? 1 : 2;
    return <ul className="min-w-0 space-y-0.5">
      {[...nodes.values()].sort((a, b) => rank(a) - rank(b) || title(a).localeCompare(title(b))).map(node => {
        const children = node.children;
        const expanded = query || (folders[node.path] ?? (node.examples || activePath.startsWith(`${node.path}/`)));
        const selected = node.path === activePath;
        const humanTitle = starterExampleTitle(node.path, starter);
        const suffix = humanTitle && (node.name.endsWith(".pulse.json") ? "Pulse graph" : node.name.match(/\.[^.]+$/)?.[0]);
        return <li key={node.path} data-import-folder={children ? node.path : undefined} className="min-w-0">
          {children ? <>
            <button type="button" aria-expanded={Boolean(expanded)} disabled={Boolean(query)} title={node.path}
              className={`flex w-full min-w-0 items-center gap-2 rounded px-2 py-1.5 text-left font-medium hover:bg-[var(--border)]/30 ${drop === node.path ? "bg-[var(--active)] text-[var(--pl-accent-fg)]" : ""}`}
              onClick={() => setFolders(previous => ({ ...previous, [node.path]: !expanded }))}>
              <span aria-hidden="true" className="w-2 shrink-0 text-[var(--muted)]">{expanded ? "▾" : "▸"}</span><span className="truncate">{node.name}</span>
            </button>
            {expanded && <div className="ml-2 border-l border-[var(--border)] pl-1">
              {entries(children, examples || node.examples)}
              {node.examples && !query &&
                <StarterIqRecordingButton className="block rounded px-2 py-1.5 text-left text-[var(--pl-accent-fg)] hover:bg-[var(--border)]/30">
                  Simulated I/Q recording
                </StarterIqRecordingButton>}
            </div>}
          </> : <button type="button" title={node.path} aria-current={selected ? "true" : undefined}
            className={`flex w-full min-w-0 items-center gap-2 rounded px-2 py-1.5 text-left hover:bg-[var(--border)]/30 ${selected ? "bg-[var(--accent)]/10 text-[var(--pl-accent-fg)]" : "text-[var(--muted)]"}`}
            onClick={() => onOpen(node.path)}>
            <span aria-hidden="true" className="w-2 shrink-0">·</span>
            <span className="min-w-0 flex-1 truncate">{humanTitle ?? node.name}</span>
            {suffix && <span className="shrink-0 font-mono text-[10px] text-[var(--pl-fg-muted)]">{suffix}</span>}
            {draftPaths.has(node.path) && <span className="ml-auto shrink-0" role="img" aria-label="Unsaved changes">●</span>}
          </button>}
        </li>;
      })}
    </ul>;
  }

  return <aside ref={panelRef} tabIndex={-1} id="compiler-workspace-files" aria-label="Workspace files" hidden={hidden}
    className={`compiler-files flex min-w-0 flex-col overflow-hidden rounded-lg border bg-[var(--panel)] text-xs ${drop ? "border-[var(--accent)]" : "border-[var(--border)]"}`}
    onDragOver={event => {
      if (!onImport || !event.dataTransfer.types.includes("Files")) return;
      event.preventDefault();
      event.dataTransfer.dropEffect = "copy";
      setImportError("");
      setDrop(folderAt(event));
    }}
    onDragLeave={event => {
      if (!(event.relatedTarget instanceof Node) || !event.currentTarget.contains(event.relatedTarget)) setDrop(undefined);
    }}
    onDrop={event => {
      if (!onImport || !event.dataTransfer.types.includes("Files")) return;
      event.preventDefault();
      setDrop(undefined);
      const files = event.dataTransfer.files;
      const file = files[0];
      if (files.length !== 1 || !file) {
        setImportError("Drop one source file at a time.");
        return;
      }
      onImport(file, folderAt(event));
    }}>
    <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border)] px-3 py-2">
      <span className="font-semibold">Workspace files</span>
      <div className="flex items-center gap-2">
        <button type="button" className="rounded px-2 py-1 hover:bg-[var(--border)]/30" onClick={onNew}>New file</button>
        {!compact && <button type="button" className="min-w-[24px] rounded px-2 py-1 hover:bg-[var(--border)]/30" aria-label="Hide workspace files" onClick={onClose}>×</button>}
      </div>
    </div>
    <div className="mx-2 flex min-h-5 min-w-0 shrink-0 items-center gap-2">
      {importError ? <p role="alert" className="min-w-0 truncate" title={importError}>{importError}</p> :
        <p role="status" title={dropHint || undefined}
          className={`min-w-0 truncate ${dropHint ? "text-[var(--pl-accent-fg)]" : "text-[var(--muted)]"}`}>
          {dropHint || (compact ? "" : "Drop a source file onto a folder.")}
        </p>}
      {onImport && <>
        <button className="ml-auto shrink-0 text-[var(--pl-accent-fg)] hover:underline" type="button"
          onClick={() => picker.current?.click()}>Import file</button>
        <input ref={picker} hidden type="file" onChange={event => {
          const file = event.currentTarget.files?.[0];
          event.currentTarget.value = "";
          if (file) onImport(file, starter ? "examples" : "routines");
        }} />
      </>}
    </div>
    <input type="search" aria-label="Filter workspace files" value={filter} onChange={event => setFilter(event.target.value)} placeholder="Filter files"
      className="mx-2 my-2 min-w-0 shrink-0 rounded border border-[var(--border)] bg-[var(--bg)] px-2 py-1.5" />
    <div ref={list} className="min-h-0 flex-1 space-y-2 overflow-auto px-1 pb-2">
      {tree.size > 0 && entries(tree)}
      {dataTree.size > 0 && <details key={query ? "filtered" : "all"} open={query ? true : undefined} className="border-t border-[var(--border)] pt-1">
        <summary className="cursor-pointer rounded px-2 py-1.5 font-medium text-[var(--muted)] hover:text-[var(--text)]">Profiles, graphs and project files</summary>
        {entries(dataTree)}
      </details>}
      {!tree.size && !dataTree.size && (
        <p className="px-2 text-[var(--muted)]">{query ? "No matching files." : "No project files found."}</p>
      )}
    </div>
    {tools && <div className="compiler-file-tools max-h-[45%] shrink-0 overflow-auto border-t border-[var(--pl-line)] px-2 py-2">
      {compact ? <details><summary className="flex cursor-pointer items-center font-medium">Source settings</summary>{tools}</details> : tools}
    </div>}
  </aside>;
}
