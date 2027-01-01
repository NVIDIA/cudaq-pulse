// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useId, useState, type FormEvent } from "react";
import Panel from "../../components/common/Panel";
import { rpc } from "../rpc";
import { labRoot } from "../runtimeMode";
import { type WorkspaceEntry, type WorkspacePage, workspaceRecordingUrl, workspaceUrl } from "../Workspace";
import WorkspaceDownload from "../WorkspaceDownload";
import { workspaceBundleFromFile, type WorkspaceBundle } from "../workspaceTransfer";

type Mode = "folder" | "bundle" | "workspace";
type ProjectFile = { path: string; text: string };
type Source = { kind: "folder"; files: ProjectFile[]; skipped: number } | { kind: "bundle"; payload: string; name: string } |
  { kind: "workspace"; bundle: WorkspaceBundle };
type Management = { id: string; kind: "rename"; name: string } | { id: string; kind: "delete" };

const field = "min-w-0 rounded-md border border-[var(--border)] bg-[var(--bg)] px-2 py-1.5 text-xs text-[var(--text)] disabled:opacity-50";
const action = "w-fit rounded-md border border-[var(--border)] px-3 py-1.5 text-xs hover:border-[var(--accent)] disabled:opacity-50";
const primary = "w-fit rounded-md bg-[var(--accent)] px-3 py-1.5 text-xs font-bold text-black disabled:opacity-50";
const generatedDirectories = new Set(["node_modules", "__pycache__", "target"]);
const messageOf = (error: unknown) => error instanceof Error ? error.message : String(error);
const browserLanguages = import.meta.env.VITE_PULSE_PYTHON_RUNTIME === "1" ? "Python and Pulse MLIR" : "Pulse MLIR";

async function projectFiles(picked: File[]) {
  const files: ProjectFile[] = [];
  for (const file of picked) {
    const [, ...path] = file.webkitRelativePath.split("/");
    if (!path.length || file.size > 2 * 1024 * 1024 || path.some(name => name.startsWith(".")) ||
        path.slice(0, -1).some(name => generatedDirectories.has(name))) continue;
    try {
      const text = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(await file.arrayBuffer());
      if (!text.includes("\0")) files.push({ path: path.join("/"), text });
    } catch { /* Binary files remain in the selected local folder. */ }
  }
  return files;
}

export default function BrowserWorkspaceManager({ entries, currentRoot, currentPage, onChanged, disabled }: {
  entries: WorkspaceEntry[]; currentRoot?: string; currentPage?: WorkspacePage; onChanged?: () => void; disabled: boolean;
}) {
  const constructionId = useId();
  const filterId = useId();
  const [showConstruction, setShowConstruction] = useState(false);
  const [mode, setMode] = useState<Mode>("workspace");
  const [name, setName] = useState("");
  const [filter, setFilter] = useState("");
  const [source, setSource] = useState<Source>();
  const [busy, setBusy] = useState(false);
  const [importError, setImportError] = useState("");
  const [managementError, setManagementError] = useState("");
  const [management, setManagement] = useState<Management>();
  const projects = entries.filter(entry => !entry.starter);
  const query = filter.trim().toLowerCase();
  const visibleProjects = query ? projects.filter(project => project.name.toLowerCase().includes(query)) : projects;
  const blocked = disabled || busy;

  function selectMode(next: Mode) {
    setMode(next);
    setSource(undefined);
    setImportError("");
  }

  async function choose(files: File[]) {
    setSource(undefined);
    setImportError("");
    if (!files.length) return;
    setBusy(true);
    try {
      if (mode === "folder") {
        const accepted = await projectFiles(files);
        if (!accepted.length) throw new Error("The folder contains no supported UTF-8 project files.");
        setName(current => current || files[0].webkitRelativePath.split("/")[0]);
        setSource({ kind: "folder", files: accepted, skipped: files.length - accepted.length });
      } else if (mode === "workspace") {
        const bundle = await workspaceBundleFromFile(files[0]);
        setName(current => current || bundle.name);
        setSource({ kind: "workspace", bundle });
      } else {
        const file = files[0];
        if (file.size > 5 * 1024 * 1024) throw new Error("Choose a Pulse Lab bundle under 5 MiB.");
        const payload = new TextDecoder("utf-8", { fatal: true }).decode(await file.arrayBuffer());
        setName(current => current || file.name.replace(/\.json$/i, ""));
        setSource({ kind: "bundle", payload, name: file.name });
      }
    } catch (cause) { setImportError(messageOf(cause)); }
    finally { setBusy(false); }
  }

  async function importProject(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (blocked || !name.trim() || source?.kind !== mode) return;
    setBusy(true);
    setImportError("");
    try {
      const entry = await rpc<WorkspaceEntry>("create_browser_workspace", {
        mode, name, files: source?.kind === "folder" ? source.files : undefined,
        payload: source?.kind === "bundle" ? source.payload : undefined,
        bundle: source?.kind === "workspace" ? source.bundle : undefined,
      });
      const recording = source.kind === "workspace" && workspaceRecordingUrl(entry, source.bundle);
      window.location.assign(recording || workspaceUrl(entry, currentPage));
    } catch (cause) { setImportError(messageOf(cause)); }
    finally { setBusy(false); }
  }

  async function saveManagement(event: FormEvent<HTMLFormElement>, project: WorkspaceEntry) {
    event.preventDefault();
    if (!management || blocked || management.id !== project.id) return;
    setBusy(true);
    setManagementError("");
    try {
      if (management.kind === "rename") await rpc("rename_browser_workspace", { id: project.id, name: management.name });
      else {
        await rpc("delete_browser_workspace", { id: project.id });
        if (project.root === currentRoot) {
          window.location.assign(`${labRoot()}?workspace=#/`);
          return;
        }
      }
      setManagement(undefined);
      onChanged?.();
    } catch (cause) { setManagementError(messageOf(cause)); }
    finally { setBusy(false); }
  }

  return <div className="grid min-w-0 items-start gap-4 lg:grid-cols-2">
    <Panel title="Add a browser workspace">
      <div className="space-y-3 text-xs">
        <button type="button" className={action} disabled={blocked} aria-expanded={showConstruction}
          aria-controls={constructionId} onClick={() => setShowConstruction(open => !open)}>Create workspace</button>
        <section id={constructionId} aria-labelledby={`${constructionId}-title`} hidden={!showConstruction}
          className="space-y-1 rounded-md border border-[var(--pl-line)] bg-[var(--pl-surface-1)] px-3 py-2">
          <h3 id={`${constructionId}-title`} className="text-sm font-semibold">Under construction</h3>
          <p className="text-[var(--muted)]">You can start a new workspace from a project folder in the local Pulse Lab.</p>
        </section>
        <details>
          <summary className="cursor-pointer py-1 font-semibold">Import an existing workspace</summary>
          <form aria-label="Import browser workspace" className="space-y-3 pt-2" onSubmit={importProject}>
            <label className="grid gap-1">Workspace name
              <input className={field} value={name} onChange={event => setName(event.target.value)} required disabled={blocked} />
            </label>
            <label className="grid gap-1">Import from
              <select className={field} value={mode} onChange={event => selectMode(event.target.value as Mode)} disabled={blocked}>
                <option value="workspace">Pulse Lab workspace bundle</option>
                <option value="bundle">Pulse Lab experiment bundle</option>
                <option value="folder">Local project folder</option>
              </select>
            </label>
            <label className="grid min-w-0 gap-1">
              {mode === "folder" ? "Project folder" : mode === "workspace" ? "Workspace bundle" : "Experiment bundle"}
              <input key={mode} className={field} type="file" disabled={blocked}
                {...(mode === "folder" ? { webkitdirectory: "", multiple: true } : { accept: ".json,application/json" })}
                onChange={event => { void choose(Array.from(event.currentTarget.files ?? [])); }} />
            </label>
            {source?.kind === "folder" && <p role="status" className="text-[var(--muted)]">
              {source.files.length.toLocaleString()} project files ready.
              {source.skipped > 0 && ` ${source.skipped.toLocaleString()} hidden, generated, binary, or oversized files skipped.`}
            </p>}
            {source?.kind === "bundle" && <p role="status" className="break-all text-[var(--muted)]">{source.name} selected.</p>}
            {source?.kind === "workspace" && <p role="status" className="break-words text-[var(--muted)]">
              {source.bundle.name} · {source.bundle.files.length.toLocaleString()} saved files
              {!!source.bundle.history?.length && " · browser history included"}
            </p>}
            {importError && <p role="alert" className="break-words text-[var(--danger)]">{importError}</p>}
            <button type="submit" className={primary} disabled={blocked || !name.trim() || source?.kind !== mode}>Import workspace</button>
            <p className="text-[var(--muted)]">Files and runs are stored in this browser. Supported {browserLanguages} recipes can run on the browser CPU simulator.</p>
          </form>
        </details>
      </div>
    </Panel>

    <Panel title="Saved in this browser">
      {projects.length === 0 ? <p className="text-xs text-[var(--muted)]">No saved workspaces yet.</p> :
        <>
          <div className="mb-3 grid gap-1 text-xs">
            <label htmlFor={filterId}>Filter saved workspaces</label>
            <div className="flex min-w-0 items-center gap-2">
              <input id={filterId} type="search" className={`${field} min-w-0 flex-1`} value={filter}
                placeholder="Filter by name" disabled={blocked} onChange={event => setFilter(event.target.value)} />
              <button type="button" className={action} disabled={blocked || !filter} onClick={() => setFilter("")}>Clear</button>
            </div>
          </div>
          {visibleProjects.length === 0 ? <p role="status" className="break-words text-xs text-[var(--muted)]">
            No saved workspaces match "{filter.trim()}".
          </p> : <ul className="space-y-2">
            {visibleProjects.map(project => <li key={project.id} className="min-w-0 space-y-2 rounded-md border border-[var(--border)] px-3 py-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                {project.root === currentRoot ? <div aria-current="true" className="break-words text-sm font-semibold">
                  {project.name} <span className="text-xs font-normal text-[var(--accent)]">Open here</span>
                </div> : <a href={workspaceUrl(project, currentPage)} className="break-words text-sm font-semibold hover:text-[var(--accent)]"
                  aria-disabled={blocked || undefined} onClick={event => { if (blocked) event.preventDefault(); }}>{project.name}</a>}
                <div className="flex flex-wrap gap-2">
                  <WorkspaceDownload project={project} className={action} disabled={blocked} />
                  <button type="button" className={action} aria-label={`Rename ${project.name}`} disabled={blocked}
                    onClick={() => { setManagement({ id: project.id, kind: "rename", name: project.name }); setManagementError(""); }}>Rename</button>
                  <button type="button" className={action} aria-label={`Delete ${project.name}`} disabled={blocked}
                    onClick={() => { setManagement({ id: project.id, kind: "delete" }); setManagementError(""); }}>Delete</button>
                </div>
              </div>
              {management?.id === project.id && <form aria-label={`${management.kind === "rename" ? "Rename" : "Delete"} browser project`}
                className="space-y-2 border-t border-[var(--border)] pt-2 text-xs" onSubmit={event => void saveManagement(event, project)}>
                {management.kind === "rename" ? <label className="grid gap-1">New project name
                  <input className={field} value={management.name} required disabled={blocked}
                    onChange={event => setManagement({ ...management, name: event.target.value })} />
                </label> : <p className="break-words">Delete <strong>{project.name}</strong> and its files, runs, and calibrations from this browser?</p>}
                {managementError && <p role="alert" className="break-words text-[var(--danger)]">{managementError}</p>}
                <div className="flex flex-wrap gap-2">
                  <button type="button" className={action} onClick={() => setManagement(undefined)} disabled={blocked}>Cancel</button>
                  <button type="submit" disabled={blocked || (management.kind === "rename" && !management.name.trim())}
                    className={management.kind === "rename" ? primary : `${action} text-[var(--danger)]`}>
                    {management.kind === "rename" ? "Save name" : "Confirm delete"}
                  </button>
                </div>
              </form>}
            </li>)}
          </ul>}
          {visibleProjects.length > 0 && <p className="mt-3 text-xs text-[var(--muted)]">
            Open a downloaded workspace in the local Lab to use your installed toolchain or a hardware adapter.
          </p>}
        </>}
    </Panel>
  </div>;
}
