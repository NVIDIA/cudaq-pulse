// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useEffect, useId, useRef, useState } from "react";
import { useLocation } from "react-router-dom";
import LearnButton from "../components/common/LearnButton";
import Panel from "../components/common/Panel";
import { rpc } from "./rpc";
import { type WorkspaceEntry, workspaceUrl } from "./Workspace";
import { browserRuntime } from "./runtimeMode";
import BrowserWorkspaceManager from "./browser/BrowserWorkspaceManager";
import LocalWorkspaceImport from "./LocalWorkspaceImport";
import WorkspaceDownload from "./WorkspaceDownload";
import StarterArt from "./StarterArt";
import "./hub.css";

const input = "w-full rounded-md border border-[var(--border)] bg-[var(--bg)] px-3 py-2 text-sm text-[var(--text)]";
const action = "rounded-md border border-[var(--border)] px-3 py-2 text-xs font-semibold text-[var(--text)] hover:bg-[var(--panel)] disabled:opacity-50";
const primary = "min-h-9 w-fit rounded-md bg-[var(--accent)] px-4 py-2 text-xs font-bold text-black hover:brightness-110 disabled:opacity-50";
const simulatedBadge = "pl-badge";

interface WorkspacePickerProps {
  entries: WorkspaceEntry[];
  currentRoot?: string;
  launcherError?: string;
  onChanged?: () => void;
}

interface Starter {
  id: string;
  name: string;
  description: string;
  experiment: string;
  simulated: boolean;
  opened: boolean;
}

export default function WorkspacePicker({ entries, currentRoot, launcherError, onChanged }: WorkspacePickerProps) {
  const location = useLocation();
  const currentPage = currentRoot ? location : undefined;
  const starterHeading = useId();
  const mounted = useRef(false);
  const requestPending = useRef(false);
  const [starters, setStarters] = useState<Starter[]>();
  const [loadError, setLoadError] = useState("");
  const [retry, setRetry] = useState(0);
  const [opening, setOpening] = useState<{ starter?: string }>();
  const [error, setError] = useState<{ starter?: string; message: string }>();
  const [initialize, setInitialize] = useState(false);
  const [root, setRoot] = useState("");
  const [name, setName] = useState("");
  const busy = opening !== undefined;
  const current = entries.find(entry => entry.root === currentRoot);
  const currentStarter = starters?.find(starter => current?.id === starter.id || current?.starter === starter.id);
  const recent = entries.filter(entry => !starters?.some(starter => starter.id === entry.starter));

  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; };
  }, []);

  useEffect(() => {
    let current = true;
    rpc<Starter[]>("list_starters").then(catalog => {
      if (current) setStarters(catalog);
    }).catch(cause => {
      if (current) setLoadError(cause instanceof Error ? cause.message : "Unable to load starter workspaces.");
    });
    return () => { current = false; };
  }, [retry]);

  async function open(method: "open_workspace" | "open_starter", params: Record<string, unknown>, starter?: string) {
    if (requestPending.current) return;
    requestPending.current = true;
    setOpening({ starter });
    setError(undefined);
    try {
      const project = await rpc<WorkspaceEntry>(method, params);
      if (mounted.current) window.location.assign(workspaceUrl(project, currentPage));
    } catch (cause) {
      if (mounted.current) setError({ starter, message: cause instanceof Error ? cause.message : "Unable to open the project." });
    } finally {
      requestPending.current = false;
      if (mounted.current) setOpening(undefined);
    }
  }

  function openProject(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void open("open_workspace", {
      root: root.trim(),
      initialize,
      ...(initialize && name.trim() ? { name: name.trim() } : {}),
    });
  }

  return (
    <div className="grid gap-4">
      <section aria-labelledby={starterHeading}>
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <h2 id={starterHeading} className="text-sm font-semibold text-[var(--muted)]">Simulated workspaces</h2>
          <LearnButton topic="pulse_lab_workspaces" compact />
        </div>
        {loadError ? (
          <div className="flex flex-wrap items-center gap-3 rounded-md border border-[var(--border)] bg-[var(--panel)] p-4">
            {loadError !== launcherError && <p className="break-words text-xs text-danger" role="alert">{loadError}</p>}
            <button type="button" className={action} onClick={() => {
              if (loadError === launcherError) onChanged?.();
              setLoadError("");
              setRetry(value => value + 1);
            }}>Retry starter catalog</button>
          </div>
        ) : !starters ? (
          <p className="text-sm text-[var(--muted)]" role="status">Loading starter workspaces…</p>
        ) : starters.length === 0 ? (
          <p className="text-sm text-[var(--muted)]">No starter workspaces are available on this host.</p>
        ) : (
          <ul className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {starters.map(starter => {
              const active = current !== undefined && currentStarter?.id === starter.id;
              return <li key={starter.id} aria-current={active || undefined} className="pl-starter">
                <StarterArt id={starter.id} />
                <div className="pl-starter__heading flex flex-wrap items-center justify-between gap-2">
                  <h3 className="break-words text-base font-semibold">{starter.name}</h3>
                  {starter.simulated && <span className={simulatedBadge}>Simulated</span>}
                </div>
                <p className="pl-starter__description break-words text-sm leading-relaxed text-[var(--muted)]">{starter.description}</p>
                {starter.experiment && <p className="pl-starter__experiment">{starter.experiment}</p>}
                <div className="pl-starter__actions mt-auto flex flex-wrap items-center gap-2 pt-2">
                  {active ? <span className="pl-starter__current">Current workspace</span> :
                    <button type="button" disabled={busy} className={primary}
                    aria-label={
                      opening?.starter === starter.id
                        ? `Opening…: ${starter.name}`
                        : `${starter.opened ? "Resume" : "Open"} workspace: ${starter.name}`
                    }
                    onClick={() => void open("open_starter", { id: starter.id }, starter.id)}>
                    {opening?.starter === starter.id ? "Opening…" : starter.opened ? "Resume workspace" : "Open workspace"}
                    </button>}
                  {active && <WorkspaceDownload project={current} className={action} disabled={busy} />}
                </div>
                {opening?.starter === starter.id && <p role="status" className="sr-only">Opening {starter.name}…</p>}
                {error?.starter === starter.id && <p role="alert" className="break-words text-xs text-danger">{error.message}</p>}
              </li>;
            })}
          </ul>
        )}
      </section>
      {browserRuntime && current?.starter && starters && !currentStarter &&
        <WorkspaceDownload project={current} className={action} disabled={busy} />}
      {browserRuntime ? <BrowserWorkspaceManager entries={entries} currentRoot={currentRoot} currentPage={currentPage} onChanged={onChanged} disabled={busy} /> :
      <div className={recent.length ? "grid items-start gap-4 lg:grid-cols-2" : "grid max-w-2xl"}>
        <div className="grid min-w-0 gap-3">
        <details className="min-w-0 rounded-lg border border-[var(--border)] bg-[var(--panel)] px-4">
          <summary className="cursor-pointer py-4 text-sm font-semibold">Open a local project folder</summary>
          <form onSubmit={openProject} className="grid gap-3">
            <div className="flex flex-wrap gap-2" role="group" aria-label="Workspace action">
              {([false, true] as const).map(option => (
                <button
                  key={String(option)}
                  type="button"
                  aria-pressed={initialize === option}
                  className={`${action} ${initialize === option ? "ring-1 ring-[var(--accent)]" : "opacity-75"}`}
                  disabled={busy}
                  onClick={() => { setInitialize(option); setError(undefined); }}
                >
                  {option ? "Set up a workspace" : "Open existing"}
                </button>
              ))}
            </div>
            <label className="grid gap-1 text-xs font-medium text-[var(--muted)]">
              Project folder
              <input className={`${input} font-mono`} value={root} onChange={event => setRoot(event.target.value)}
                placeholder="/path/to/project" required disabled={busy} autoComplete="off" spellCheck={false} />
            </label>
            {initialize && (
              <>
                <label className="grid gap-1 text-xs font-medium text-[var(--muted)]">
                  Workspace name <span className="font-normal">(optional)</span>
                  <input className={input} value={name} onChange={event => setName(event.target.value)} disabled={busy} />
                </label>
                <p className="text-xs text-[var(--muted)]">
                  Pulse Lab creates a workspace profile in your folder and uses the scripts already there.
                </p>
              </>
            )}
            {error && error.starter === undefined && <p role="alert" className="break-words text-xs text-danger">{error.message}</p>}
            <button type="submit" disabled={busy || !root.trim()}
              className={`${primary} mb-4`}>
              {busy && opening.starter === undefined ? "Opening…" : initialize ? "Set up workspace" : "Open workspace"}
            </button>
          </form>
        </details>
          <LocalWorkspaceImport entries={entries} currentRoot={currentRoot} currentPage={currentPage} disabled={busy} />
        </div>
        {recent.length > 0 && (
          <Panel title="Recent local workspaces">
            <ul className="grid gap-1">
              {recent.map(project => {
                const current = project.root === currentRoot;
                const details = <>
                  <span className="flex flex-wrap items-center gap-2">
                    <span className="break-words text-sm font-semibold">{project.name}</span>
                    {project.starter && <span className={simulatedBadge}>Simulated</span>}
                  </span>
                  <span className="break-all text-xs text-[var(--muted)]">{project.root}</span>
                </>;
                const style = "grid gap-1 rounded-md px-3 py-2";
                return (
                  <li key={project.id}>
                    {current ? (
                      <div className={`${style} bg-[var(--bg)]`} aria-current="true">
                        {details}
                        <span className="text-xs text-[var(--accent)]">Open here</span>
                      </div>
                    ) : (
                      <a href={workspaceUrl(project, currentPage)} aria-disabled={busy || undefined}
                        onClick={event => { if (busy) event.preventDefault(); }}
                        className={`${style} hover:bg-[var(--bg)] focus-visible:outline focus-visible:outline-2 focus-visible:outline-[var(--accent)]`}>
                        {details}
                      </a>
                    )}
                    {current && <div className="px-3 pb-2">
                      <WorkspaceDownload project={project} className={action} disabled={busy} />
                    </div>}
                  </li>
                );
              })}
            </ul>
          </Panel>
        )}
      </div>}
    </div>
  );
}

interface WorkspaceDialogProps extends WorkspacePickerProps {
  onClose: () => void;
}

export function WorkspaceDialog({ entries, currentRoot, onChanged, onClose }: WorkspaceDialogProps) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const panel = dialog.current;
    if (!panel) return;
    const opener = document.activeElement;
    panel.showModal();
    return () => {
      panel.close();
      if (opener instanceof HTMLElement && opener.isConnected) opener.focus({ preventScroll: true });
    };
  }, []);

  return (
    <dialog ref={dialog} onCancel={event => { event.preventDefault(); onClose(); }} aria-labelledby="workspace-dialog-title"
      className="fixed m-auto max-h-[90vh] w-[calc(100%_-_2rem)] max-w-5xl overflow-y-auto rounded-lg border border-[var(--border)] bg-[var(--bg)] p-4 text-[var(--text)] shadow-2xl backdrop:bg-black/60 sm:p-6">
      <header className="mb-4 flex items-center justify-between gap-2">
        <h2 id="workspace-dialog-title" className="text-lg font-semibold">Switch workspace</h2>
        <button type="button" onClick={onClose} aria-label="Close workspace picker"
          className={action}>Close</button>
      </header>
      <WorkspacePicker entries={entries} currentRoot={currentRoot} onChanged={onChanged} />
    </dialog>
  );
}
